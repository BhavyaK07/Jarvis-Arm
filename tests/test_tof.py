"""VL53L1X driver against a fake sensor with the Adafruit driver's interface."""
import threading
import time

from jarvis_arm.drivers.tof import VL53L1XToF
from jarvis_arm.tools.tof_test import summarise


class FakeSensor:
    """Produces one measurement every `period_s`; `cm()` decides its value
    (called when the measurement STARTS, like the real chip)."""
    def __init__(self, cm=lambda: 12.3, period_s=0.01, ready=True):
        self.cm, self.period_s, self.ready = cm, period_s, ready
        self.distance_mode = self.timing_budget = self.roi_xy = None
        self.ranging = False
        self._lock = threading.Lock()
        self._next = self._value = None

    def start_ranging(self):
        self.ranging = True
        self._begin()

    def stop_ranging(self):
        self.ranging = False

    def _begin(self):
        with self._lock:
            self._value, self._next = self.cm(), time.monotonic() + self.period_s

    @property
    def data_ready(self):
        return self.ready and self.ranging and time.monotonic() >= self._next

    @property
    def distance(self):
        return self._value

    def clear_interrupt(self):
        self._begin()


def test_configures_the_sensor_and_reads_mm():
    s = FakeSensor(lambda: 12.3)
    tof = VL53L1XToF(roi=4, timing_budget_ms=33, sensor=s)
    assert tof.read_mm() == 123
    assert (s.distance_mode, s.timing_budget, s.roi_xy) == (1, 33, (4, 4))
    tof.stop()
    assert not s.ranging


def test_never_returns_a_reading_from_before_the_call():
    """A reading whose measurement started before read_mm() was called describes
    where the gripper WAS: never return it."""
    world = {"cm": 30.0}
    s = FakeSensor(lambda: world["cm"], period_s=0.05)
    tof = VL53L1XToF(sensor=s)
    assert tof.read_mm() == 300
    world["cm"] = 5.0            # the arm just moved closer
    assert tof.read_mm() == 50
    tof.stop()


def test_invalid_out_of_range_and_offset():
    vals = iter([None] * 1000)
    tof = VL53L1XToF(sensor=FakeSensor(lambda: next(vals)))
    assert tof.read_mm() is None                         # invalid range status
    tof.stop()
    tof = VL53L1XToF(sensor=FakeSensor(lambda: 200.0))
    assert tof.read_mm() is None                         # 2 m: beyond short mode
    tof.stop()
    tof = VL53L1XToF(offset_mm=-7, sensor=FakeSensor(lambda: 10.0))
    assert tof.read_mm() == 93
    tof.stop()


def test_a_silent_or_missing_sensor_gives_none_not_an_exception():
    tof = VL53L1XToF(sensor=FakeSensor(ready=False))
    t0 = time.monotonic()
    assert tof.read_mm(timeout_s=0.1) is None
    assert time.monotonic() - t0 < 0.5
    tof.stop()
    # off the Pi there is no Blinka/adafruit driver: a skill gets None, not a crash
    assert VL53L1XToF().read_mm() is None


def test_offset_summary():
    out = summarise([98, 99, 97, None, 98], target_mm=105)
    assert "4/5 valid" in out and "offset_mm: 7" in out
    assert "0/2 valid" in summarise([None, None], 100)
