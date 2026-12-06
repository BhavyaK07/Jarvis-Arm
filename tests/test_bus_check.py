"""tools/bus_check against the mock bus (no hardware)."""
from jarvis_arm.drivers.mocks import MockServoBus
from jarvis_arm.tools import bus_check as bc


def quiet(*_):
    pass


def test_all_good_and_left_limp():
    bus = MockServoBus(range(1, 7))
    bus._pos[6] = 4050.0                    # near the top end: must not wrap past 4095
    assert bc.run_checks(bus, list(range(1, 7)), log=quiet) == []
    assert not any(bus._torque.values())


def test_offset_goal_mirrors_instead_of_wrapping():
    assert bc.offset_goal(4050, 150) == 3900
    assert bc.offset_goal(50, -150) == 200
    assert bc.offset_goal(2048, 150) == 2198


def test_stops_on_high_load_and_goes_limp():
    bus = MockServoBus([1, 2, 3])
    bus.load_override[2] = 80.0
    problems = bc.run_checks(bus, [1, 2, 3], log=quiet)
    assert len(problems) == 1 and "[2] load" in problems[0]
    assert not any(bus._torque.values())


def test_missing_servo_and_no_move():
    assert "no answer from [5]" in bc.run_checks(MockServoBus([1, 2]), [1, 2, 5], log=quiet)[0]
    bus = MockServoBus([1, 2])
    assert bc.run_checks(bus, [1, 2], move=False, log=quiet) == []
    assert bus._pos == {1: 2048.0, 2: 2048.0}
