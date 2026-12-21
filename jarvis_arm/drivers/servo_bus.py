"""Feetech STS3215 serial bus.

Everything here is in RAW servo units (ticks 0..4095, 1 tick = 360/4096 deg,
speed in ticks/s). Joint-angle conversion lives in arm/kinematics.JointMap.

Only ONE thread may touch a ServoBus: the bus-owner thread in arm/controller.py.

FeetechServoBus is written against the STS3215 control table and the
`feetech-servo-sdk` (scservo_sdk) package but is UNTESTED ON HARDWARE.
Bring it up with tools/ scripts one servo at a time before trusting it.
"""
from __future__ import annotations

import glob
import logging
import os
import time
from dataclasses import dataclass
from typing import Iterable, Protocol

TICKS_PER_REV = 4096
TICK_MAX = TICKS_PER_REV - 1

# STS3215 control table (SMS/STS series, protocol end 0)
ADDR_ID = 5
ADDR_HOMING_OFFSET = 31     # EEPROM, 2B sign-magnitude (bit 11): shifts the position readings
ADDR_TORQUE_ENABLE = 40
ADDR_ACCEL = 41
ADDR_GOAL_POSITION = 42      # 2B pos, 2B time, 2B speed  -> 6 bytes from 42
ADDR_LOCK = 55
ADDR_PRESENT_POSITION = 56   # 2B pos, 2B speed, 2B load, 1B volt, 1B temp -> 8 bytes from 56


@dataclass(frozen=True)
class ServoTelemetry:
    position: int        # ticks
    load_pct: float      # signed, % of max torque
    voltage_v: float
    temp_c: float


class ServoBusError(RuntimeError):
    pass


class ServoBus(Protocol):
    def open(self) -> None: ...
    def close(self) -> None: ...
    def ping(self, servo_id: int) -> bool: ...
    def set_torque(self, ids: Iterable[int], enable: bool) -> None: ...
    def sync_write_goals(self, goals: dict[int, int], speed: int) -> None: ...
    def read_positions(self, ids: Iterable[int]) -> dict[int, int]: ...
    def read_telemetry(self, ids: Iterable[int]) -> dict[int, ServoTelemetry]: ...


log = logging.getLogger(__name__)


def _decode_signed(raw: int, sign_bit: int) -> int:
    """Feetech uses sign-magnitude encoding for speed/load."""
    mag = raw & ((1 << sign_bit) - 1)
    return -mag if raw & (1 << sign_bit) else mag


TEMP_JUMP_C = 10            # between two telemetry reads (0.2 s apart): not a real temperature change
TEMP_CONFIRM_READS = 5      # a new temperature level must hold this many reads in a row
EEPROM_TRIES = 3
EEPROM_SETTLE_S = 0.1       # an EEPROM write keeps the servo busy; its late reply must not be
                            # read as the answer to the next command (seen on a real STS3215)
ADAPTER_GLOBS = ("/dev/cu.usbmodem*", "/dev/ttyACM*", "/dev/ttyUSB*")


def resolve_port(port: str) -> str:
    """`port` if it exists; otherwise the one USB serial adapter plugged in (the config default is
    the Pi's /dev/ttyACM0, which doesn't exist on a Mac). Several or none: `port` unchanged."""
    if os.path.exists(port):
        return port
    found = sorted({p for g in ADAPTER_GLOBS for p in glob.glob(g)})
    return found[0] if len(found) == 1 else port


class FeetechServoBus:
    """Real bus via Waveshare Bus Servo Adapter (A). UNTESTED ON HARDWARE."""

    def __init__(self, port: str, baudrate: int = 1_000_000):
        self.port_name = port
        self.baudrate = baudrate
        self._port = None
        self._pkt = None
        self._last_temp: dict[int, int] = {}
        self._temp_pending: dict[int, tuple[int, int]] = {}
        self.temp_glitches: dict[int, int] = {}      # per servo, for diagnostics

    def open(self) -> None:
        try:
            import scservo_sdk as scs  # type: ignore
        except ImportError as e:
            raise ServoBusError("feetech-servo-sdk not installed: pip install -e '.[hw]'") from e
        self._scs = scs
        port = resolve_port(self.port_name)
        if port != self.port_name:
            print(f"{self.port_name} not found; using the adapter at {port}")
            self.port_name = port
        self._port = scs.PortHandler(self.port_name)
        self._pkt = scs.PacketHandler(0)  # STS = protocol end 0
        try:  # the SDK raises pyserial's SerialException for a missing/busy port instead of returning False
            if not self._port.openPort():
                raise ServoBusError(f"cannot open {self.port_name}")
            if not self._port.setBaudRate(self.baudrate):
                raise ServoBusError(f"cannot set baudrate {self.baudrate}")
        except ServoBusError:
            raise
        except Exception as e:
            raise ServoBusError(f"cannot open {self.port_name}: {e}") from e

    def _flush(self, wait_s: float = 0.0) -> None:
        """Wait, then drop any bytes still in the input buffer (late or stray status packets)."""
        if wait_s:
            time.sleep(wait_s)
        ser = getattr(self._port, "ser", None)
        if ser is not None:
            ser.reset_input_buffer()

    def close(self) -> None:
        if self._port is not None:
            self._port.closePort()
            self._port = None

    def _check(self, comm: int, err: int, what: str) -> None:
        if comm != self._scs.COMM_SUCCESS:
            raise ServoBusError(f"{what}: {self._pkt.getTxRxResult(comm)}")
        if err:
            raise ServoBusError(f"{what}: servo error {self._pkt.getRxPacketError(err)}")

    def ping(self, servo_id: int) -> bool:
        _, comm, err = self._pkt.ping(self._port, servo_id)
        return comm == self._scs.COMM_SUCCESS and not err

    def set_torque(self, ids: Iterable[int], enable: bool) -> None:
        for i in ids:
            comm, err = self._pkt.write1ByteTxRx(self._port, i, ADDR_TORQUE_ENABLE, 1 if enable else 0)
            self._check(comm, err, f"torque id={i}")

    def sync_write_goals(self, goals: dict[int, int], speed: int) -> None:
        scs = self._scs
        gsw = scs.GroupSyncWrite(self._port, self._pkt, ADDR_GOAL_POSITION, 6)
        spd = max(0, min(int(speed), 0x7FFF))
        for i, pos in goals.items():
            pos = max(0, min(int(pos), TICK_MAX))
            data = [pos & 0xFF, pos >> 8, 0, 0, spd & 0xFF, spd >> 8]
            if not gsw.addParam(i, data):
                raise ServoBusError(f"sync write addParam failed id={i}")
        comm = gsw.txPacket()
        gsw.clearParam()
        if comm != scs.COMM_SUCCESS:
            raise ServoBusError(f"sync write: {self._pkt.getTxRxResult(comm)}")

    def _read_block(self, i: int) -> list[int]:
        """Position..temperature (8 bytes). A reply of the wrong length or with an impossible
        voltage is read again once. The temperature is filtered (see _filter_temp)."""
        data: list[int] = []
        why = ""
        for attempt in range(2):
            self._flush()                      # a late reply left in the buffer would be taken as this one
            try:
                data, comm, err = self._pkt.readTxRx(self._port, i, ADDR_PRESENT_POSITION, 8)
            except Exception as e:             # the SDK indexes a short reply without checking
                raise ServoBusError(f"read id={i}: garbled reply ({e!r})") from e
            self._check(comm, err, f"read id={i}")   # includes the servo's own overheat flag
            if len(data) != 8:
                why = f"{len(data)} bytes"
            elif not 40 <= data[6] <= 160:     # 4..16 V
                why = f"voltage {data[6] / 10:.1f} V"
            else:
                data = list(data)
                data[7] = self._filter_temp(i, data[7])
                return data
            log.warning("servo %d: implausible reply (%s) raw=%s, attempt %d", i, why, data, attempt + 1)
        raise ServoBusError(f"read id={i}: implausible reply twice ({why})")

    def _filter_temp(self, i: int, t: int) -> int:
        """The STS3215 sometimes REPORTS a wrong temperature in a valid packet (real arm 2026-12-17:
        32 -> 44 -> 105 -> 105 C within a second, at rest too; the servo's own 70 C cutoff did not
        trip). Real heating is slow, so a jump of more than TEMP_JUMP_C is ignored (the last good
        value is kept) unless the new level holds for TEMP_CONFIRM_READS reads in a row."""
        last = self._last_temp.get(i)
        if last is None or abs(t - last) <= TEMP_JUMP_C:
            self._last_temp[i] = t
            self._temp_pending.pop(i, None)
            return t
        level, n = self._temp_pending.get(i, (t, 0))
        n = n + 1 if abs(t - level) <= TEMP_JUMP_C else 1
        self._temp_pending[i] = (t, n)
        if n >= TEMP_CONFIRM_READS:
            self._last_temp[i] = t
            self._temp_pending.pop(i, None)
            log.warning("servo %d: temperature now %d C (was %d C), held for %d reads", i, t, last, n)
            return t
        self.temp_glitches[i] = self.temp_glitches.get(i, 0) + 1
        if self.temp_glitches[i] == 1:
            log.warning("servo %d reported %d C (was %d C): ignoring one-off temperature jumps", i, t, last)
        return last

    # ---- EEPROM: homing offset (used only by joint_calib --fix-wrap) ----
    def read_homing_offset(self, i: int) -> int:
        raw, comm, err = self._pkt.read2ByteTxRx(self._port, i, ADDR_HOMING_OFFSET)
        self._check(comm, err, f"read homing offset id={i}")
        return _decode_signed(raw, 11)

    def write_homing_offset(self, i: int, value: int) -> None:
        """Persistent (EEPROM). Unlocks, writes, locks again. Torque should be off."""
        if not -2047 <= value <= 2047:
            raise ValueError(f"homing offset {value} outside -2047..2047")
        raw = (1 << 11) | -value if value < 0 else value
        # A real STS3215 answers an EEPROM write late: its status packet then lands as the reply to the
        # NEXT command (lost / garbled replies, even an IndexError inside the SDK). So: send without
        # waiting for the reply, let the servo finish, drop whatever arrived, and judge by reading back.
        for addr, val, size in ((ADDR_LOCK, 0, 1), (ADDR_HOMING_OFFSET, raw, 2), (ADDR_LOCK, 1, 1)):
            last = ""
            for _ in range(EEPROM_TRIES):
                self._flush()
                if size == 1:
                    self._pkt.write1ByteTxOnly(self._port, i, addr, val)
                else:
                    self._pkt.write2ByteTxOnly(self._port, i, addr, val)
                self._flush(EEPROM_SETTLE_S)
                read = self._pkt.read1ByteTxRx if size == 1 else self._pkt.read2ByteTxRx
                try:
                    got, rcomm, rerr = read(self._port, i, addr)
                except Exception as e:          # the SDK indexes a short reply without checking
                    last = f"garbled reply ({e!r})"
                    continue
                if rcomm == self._scs.COMM_SUCCESS and not rerr and got == val:
                    break
                last = (self._pkt.getTxRxResult(rcomm) if rcomm != self._scs.COMM_SUCCESS
                        else f"read back {got}, wanted {val}")
            else:
                raise ServoBusError(f"write homing offset id={i} (addr {addr}): {last}")

    def read_positions(self, ids: Iterable[int]) -> dict[int, int]:
        out = {}
        for i in ids:
            self._flush()
            try:
                pos, comm, err = self._pkt.read2ByteTxRx(self._port, i, ADDR_PRESENT_POSITION)
            except Exception as e:             # the SDK indexes a short reply without checking
                raise ServoBusError(f"read pos id={i}: garbled reply ({e!r})") from e
            self._check(comm, err, f"read pos id={i}")
            out[i] = pos
        return out

    def read_telemetry(self, ids: Iterable[int]) -> dict[int, ServoTelemetry]:
        out = {}
        for i in ids:
            d = self._read_block(i)
            pos = d[0] | (d[1] << 8)
            load_raw = d[4] | (d[5] << 8)
            out[i] = ServoTelemetry(
                position=pos,
                load_pct=_decode_signed(load_raw, 10) / 10.0,
                voltage_v=d[6] / 10.0,
                temp_c=float(d[7]),
            )
        return out
