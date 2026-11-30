"""Tests for tools/servo_setup.py, against a fake servo bus (no hardware needed).

A test is SKIPPED while the function it needs still raises NotImplementedError,
so you can fill in tools/servo_setup.py one function at a time:

    .venv/bin/python -m pytest tests/test_servo_setup.py -v
"""
import functools

import pytest

from tools import servo_setup as ss


def needs_impl(fn):
    """Skip (instead of fail) while the student's code is still a TODO."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except NotImplementedError:
            pytest.skip("not written yet")
    return wrapper


# ------------------------------------------------------------------ the fake bus
class FakeServo:
    def __init__(self, servo_id=1, position=2048, volts=12.1, temp=26, broken=False):
        self.table = {ss.ADDR_ID: servo_id, ss.ADDR_LOCK: 1, ss.ADDR_TORQUE_ENABLE: 0,
                      ss.ADDR_PRESENT_POSITION: position, ss.ADDR_PRESENT_LOAD: 0,
                      ss.ADDR_PRESENT_VOLTAGE: int(volts * 10), ss.ADDR_PRESENT_TEMP: temp,
                      ss.ADDR_GOAL_SPEED: 0, ss.ADDR_GOAL_POSITION: position}
        self.eeprom_id = servo_id        # what survives a power cycle
        self.broken = broken             # a bad gearbox: never reaches its goal

    @property
    def id(self):
        return self.table[ss.ADDR_ID]


class FakeBus:
    """Behaves like a real STS3215 bus in the ways that matter for the tool:
    - two servos with the same id garble each other's replies (BusError);
    - an EEPROM write while locked works until power_cycle(), then reverts;
    - with torque on, a goal moves the servo (a broken one stalls with high load)."""

    def __init__(self, *servos):
        self.servos = list(servos)
        self.writes = []

    def _one(self, servo_id):
        found = [s for s in self.servos if s.id == servo_id]
        if len(found) > 1:
            raise ss.BusError(f"id {servo_id}: garbled reply")
        if not found:
            raise ss.BusError(f"id {servo_id}: no reply")
        return found[0]

    def ping(self, servo_id):
        try:
            self._one(servo_id)
            return True
        except ss.BusError as e:
            if "garbled" in str(e):
                raise
            return False

    def read(self, servo_id, addr, size):
        return self._one(servo_id).table[addr]

    def write(self, servo_id, addr, size, value):
        if addr == ss.ADDR_BAUD_RATE:
            raise AssertionError("never write the baud rate")
        s = self._one(servo_id)
        self.writes.append((servo_id, addr, value))
        s.table[addr] = value
        if addr == ss.ADDR_ID and s.table[ss.ADDR_LOCK] == 0:
            s.eeprom_id = value                       # unlocked: saved for good
        if addr == ss.ADDR_GOAL_POSITION and s.table[ss.ADDR_TORQUE_ENABLE]:
            if s.broken:
                s.table[ss.ADDR_PRESENT_LOAD] = (1 << 10) | 800        # -80 % straining
            else:
                s.table[ss.ADDR_PRESENT_POSITION] = value + 3          # small real error
                s.table[ss.ADDR_PRESENT_LOAD] = 40                     # 4 %

    def power_cycle(self):
        for s in self.servos:
            s.table[ss.ADDR_ID] = s.eeprom_id
            s.table[ss.ADDR_LOCK] = 1
            s.table[ss.ADDR_TORQUE_ENABLE] = 0


# ------------------------------------------------------------------ Part 1
@needs_impl
def test_ping_packet():
    assert ss.checksum(bytes([0x01, 0x02, 0x01])) == 0xFB
    assert ss.make_packet(1, ss.INST_PING) == bytes([0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB])


@needs_impl
def test_unlock_packet_matches_your_hand_calculation():
    # TODO (you): work out BY HAND the bytes that unlock servo 1's EEPROM
    # (WRITE, params [ADDR_LOCK, 0]) and type them in here, e.g. [0xFF, 0xFF, ...].
    by_hand = None
    if by_hand is None:
        pytest.skip("fill in by_hand first")
    assert ss.make_packet(1, ss.INST_WRITE, [ss.ADDR_LOCK, 0]) == bytes(by_hand)


@needs_impl
def test_make_packet_rejects_bad_input():
    with pytest.raises(ValueError):
        ss.make_packet(300, ss.INST_PING)
    with pytest.raises(ValueError):
        ss.make_packet(1, ss.INST_WRITE, [ss.ADDR_GOAL_POSITION, 2048])   # not split into bytes


@needs_impl
def test_split_word():
    assert ss.split_word(2048) == [0x00, 0x08]
    assert ss.split_word(4095) == [0xFF, 0x0F]
    assert ss.make_packet(1, ss.INST_WRITE, [ss.ADDR_GOAL_POSITION, *ss.split_word(2048)])[-1] \
        == ss.checksum(bytes([1, 5, ss.INST_WRITE, ss.ADDR_GOAL_POSITION, 0x00, 0x08]))


@needs_impl
def test_decode_sign_magnitude():
    assert ss.decode_sign_magnitude(5, 10) == 5
    assert ss.decode_sign_magnitude((1 << 10) | 5, 10) == -5
    assert ss.decode_sign_magnitude(0, 10) == 0


# ------------------------------------------------------------------ Part 3
@needs_impl
def test_scan_finds_every_servo():
    assert ss.scan(FakeBus(FakeServo(3), FakeServo(5))) == [3, 5]
    assert ss.scan(FakeBus()) == []


@needs_impl
def test_scan_reports_two_servos_with_the_same_id():
    with pytest.raises(ss.BusError, match="1"):
        ss.scan(FakeBus(FakeServo(1), FakeServo(1)))


@needs_impl
def test_set_id_survives_a_power_cycle():
    bus = FakeBus(FakeServo(1))
    assert ss.set_id(bus, 4) == 1
    bus.power_cycle()                     # did you unlock the EEPROM first?
    assert ss.scan(bus) == [4]


@needs_impl
def test_set_id_relocks_the_eeprom():
    bus = FakeBus(FakeServo(1))
    ss.set_id(bus, 4)
    assert bus.servos[0].table[ss.ADDR_LOCK] == 1


@needs_impl
def test_set_id_refuses_unless_exactly_one_servo():
    with pytest.raises(ss.BusError):
        ss.set_id(FakeBus(FakeServo(1), FakeServo(2)), 4)
    with pytest.raises(ss.BusError):
        ss.set_id(FakeBus(), 4)
    with pytest.raises(ValueError):
        ss.set_id(FakeBus(FakeServo(1)), 254)


@needs_impl
def test_health():
    h = ss.health(FakeBus(FakeServo(2, position=1000)), 2)
    assert h.ok and h.position == 1000 and h.volts == pytest.approx(12.1)
    h = ss.health(FakeBus(FakeServo(2, volts=7.4)), 2)
    assert not h.ok and any("7.4" in p for p in h.problems)
    assert not ss.health(FakeBus(FakeServo(2, temp=61)), 2).ok


@needs_impl
def test_sweep_passes_a_good_servo_and_leaves_it_limp():
    bus = FakeBus(FakeServo(1))
    r = ss.sweep(bus, 1, settle_s=0)
    assert r.ok and r.max_error_ticks == 3 and r.max_load_pct == pytest.approx(4.0)
    assert bus.servos[0].table[ss.ADDR_TORQUE_ENABLE] == 0


@needs_impl
def test_sweep_flags_a_broken_servo():
    bus = FakeBus(FakeServo(1, broken=True))
    r = ss.sweep(bus, 1, settle_s=0)
    assert not r.ok and r.max_load_pct == pytest.approx(80.0)
    assert bus.servos[0].table[ss.ADDR_TORQUE_ENABLE] == 0


@needs_impl
def test_sweep_keeps_goals_in_range():
    bus = FakeBus(FakeServo(1, position=4000))
    ss.sweep(bus, 1, settle_s=0)
    goals = [v for _, addr, v in bus.writes if addr == ss.ADDR_GOAL_POSITION]
    assert goals and all(0 <= g <= 4095 for g in goals)
