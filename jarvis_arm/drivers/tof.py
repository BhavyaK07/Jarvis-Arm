"""VL53L1X time-of-flight sensor in the gripper (final approach + grasp check).

Wiring (Pi 4 header; same pins on any 40-pin Pi): VIN -> 3.3 V (pin 1), GND -> pin 6, SDA -> GPIO2 (pin 3),
SCL -> GPIO3 (pin 5). XSHUT/GPIO1 can stay unconnected. Enable I2C
(`sudo raspi-config` -> Interface Options -> I2C), then `i2cdetect -y 1` must
show 29. If it doesn't, and the board has a second chip on it (e.g. "GY-53"),
it is a UART/PWM module, not a bare I2C breakout.

Install on the Pi:   pip install -e '.[hw]'   (adds adafruit-blinka + adafruit-circuitpython-vl53l1x)

The sensor ranges continuously in a background thread; read_mm() returns the
first reading that STARTED after the call, so a reading never describes where
the gripper was before the last move.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Protocol

log = logging.getLogger(__name__)


class ToF(Protocol):
    def read_mm(self) -> int | None:
        """Distance in mm, or None if no target in range / read failed."""
        ...


class VL53L1XToF:
    """I2C VL53L1X via Adafruit's driver.

    roi: side of the square of SPADs used (4..16). The full 16x16 sees a ~27 deg
    cone; the sim models a thin beam, and a wide cone would see the fingers and
    neighbouring objects. 4x4 narrows it to ~7 deg (less signal: fine at the few
    cm a gripper ToF works at).
    offset_mm: added to every reading (measure with tools/tof_test.py)."""

    MAX_RANGE_MM = 1300       # short distance mode

    def __init__(self, i2c_bus: int = 1, address: int = 0x29, roi: int = 4, timing_budget_ms: int = 33,
                 offset_mm: int = 0, sensor=None):
        self.i2c_bus, self.address = i2c_bus, address
        self.roi, self.timing_budget_ms, self.offset_mm = roi, timing_budget_ms, offset_mm
        self._sensor = sensor              # injected in tests; else opened on first use
        self._cond = threading.Condition()
        self._sample: tuple[float, int | None] | None = None   # (time the measurement started, mm)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._error: Exception | None = None

    # ------------------------------------------------------------ lifecycle
    def _open(self):
        try:
            import adafruit_vl53l1x  # type: ignore
            import board  # type: ignore  (Blinka: only imports on a supported board like the Pi)
            import busio  # type: ignore
        except (ImportError, NotImplementedError) as e:
            raise RuntimeError("VL53L1X needs adafruit-blinka + adafruit-circuitpython-vl53l1x "
                               "(on the Pi): pip install adafruit-blinka adafruit-circuitpython-vl53l1x") from e
        i2c = busio.I2C(board.SCL, board.SDA)
        try:
            return adafruit_vl53l1x.VL53L1X(i2c, address=self.address)
        except (ValueError, OSError) as e:      # ValueError: "No I2C device at address"
            raise RuntimeError(f"no VL53L1X at I2C 0x{self.address:02x}: check wiring, and `i2cdetect -y "
                               f"{self.i2c_bus}` shows {self.address:x}") from e

    def start(self) -> None:
        if self._thread is not None:
            return
        s = self._sensor or self._open()
        self._sensor = s
        s.distance_mode = 1                    # short: best ambient immunity, up to 1.3 m
        s.timing_budget = self.timing_budget_ms
        s.roi_xy = (self.roi, self.roi)
        s.start_ranging()
        self._thread = threading.Thread(target=self._run, name="tof", daemon=True)
        self._thread.start()
        log.info("VL53L1X ranging: roi %dx%d, %d ms budget", self.roi, self.roi, self.timing_budget_ms)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
            self._thread = None
        if self._sensor is not None:
            try:
                self._sensor.stop_ranging()
            except Exception:  # noqa: BLE001 - shutting down anyway
                pass

    def _run(self) -> None:
        started = time.monotonic()
        while not self._stop.is_set():
            try:
                if not self._sensor.data_ready:
                    time.sleep(0.002)
                    continue
                cm = self._sensor.distance          # None = invalid range status
                self._sensor.clear_interrupt()      # starts the next measurement
            except Exception as e:  # noqa: BLE001 - keep trying, report to the reader
                log.warning("VL53L1X read failed: %s", e)
                with self._cond:
                    self._error = e
                    self._cond.notify_all()
                time.sleep(0.05)
                continue
            mm = None if cm is None else int(round(cm * 10)) + self.offset_mm
            if mm is not None and not 0 <= mm <= self.MAX_RANGE_MM:
                mm = None
            with self._cond:
                self._sample, self._error = (started, mm), None
                self._cond.notify_all()
            started = time.monotonic()

    # ------------------------------------------------------------ reading
    def read_mm(self, timeout_s: float = 0.5) -> int | None:
        """The first reading whose measurement started after this call, or None
        (no target / invalid / sensor not answering)."""
        if self._thread is None:
            try:
                self.start()
            except RuntimeError as e:          # not wired / not on the Pi: "no reading", don't crash a skill
                if self._error is None:
                    log.error("%s", e)
                self._error = e
                return None
        t0 = time.monotonic()
        deadline = t0 + timeout_s
        with self._cond:
            while self._sample is None or self._sample[0] < t0:
                left = deadline - time.monotonic()
                if left <= 0:
                    log.warning("VL53L1X: no fresh reading in %.1f s%s", timeout_s,
                                f" ({self._error})" if self._error else "")
                    return None
                self._cond.wait(left)
            return self._sample[1]
