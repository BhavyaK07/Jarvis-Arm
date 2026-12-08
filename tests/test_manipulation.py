"""Pick / place / handover on MuJoCo physics, through the real controller and
skill registry. Real-time physics, so these take about a minute: skip with
`pytest -m "not slow"`."""
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from jarvis_arm.config import load_config  # noqa: E402

if not Path(load_config().sim.model_path).exists():
    pytest.skip("SO-101 model not fetched", allow_module_level=True)

from jarvis_arm.arm.controller import ArmController  # noqa: E402
from jarvis_arm.drivers.sim import SimCamera, SimGrounder, SimServoBus, SimToF, SimWorld  # noqa: E402
from jarvis_arm.skills import SkillContext, build_registry  # noqa: E402
from jarvis_arm.world.scene import Scene  # noqa: E402

pytestmark = pytest.mark.slow


class Rig:
    def __init__(self, tmp_path, answers=("got it",), fingers=None):
        cfg = load_config()
        cfg.logging.dir = str(tmp_path)
        # whole suite with Fin-Ray fingers: JARVIS_FINGERS=finray pytest tests/test_manipulation.py
        cfg.gripper.fingers = fingers or os.getenv("JARVIS_FINGERS", cfg.gripper.fingers)
        self.cfg, self.answers, self.asked = cfg, list(answers), []
        self.world = SimWorld(cfg)
        bus = SimServoBus(self.world, cfg)
        self.cam = SimCamera(self.world)
        if os.getenv("JARVIS_VIEWER"):   # watch it: JARVIS_VIEWER=1 mjpython -m pytest tests/test_manipulation.py
            self.world.launch_viewer()
        self.world.start()
        self.ctl = ArmController(bus, cfg)
        self.ctl.start()
        self.cam.start()
        self.ctx = SkillContext(cfg=cfg, controller=self.ctl, camera=self.cam, tof=SimToF(self.world),
                                grounder=SimGrounder(self.world), scene=Scene(), say=lambda t: None,
                                ask_user=self.ask, pixel_to_table=self.world.pixel_to_table)
        self.reg = build_registry()
        self.on_ask = None

    def ask(self, question, poll=None, timeout_s=None, speak=True):
        self.asked.append(question)
        if self.on_ask:
            return self.on_ask(poll, timeout_s)
        return self.answers.pop(0) if self.answers else None

    def call(self, name, args=None):
        return self.reg.call(self.ctx, name, args or {})

    def truth(self, label):
        return next(o["pos"] for o in self.world.object_states() if o["label"] == label)

    def body(self, label):
        return next(o["body"] for o in self.world.object_states() if o["label"] == label)

    def ids(self):
        r = self.call("scan")
        assert r.ok, r.message
        return {o["label"]: o["id"] for o in r.data["objects"]}

    def close(self):
        if os.getenv("JARVIS_VIEWER"):
            time.sleep(2)                 # a moment to see the final state
        self.ctl.shutdown()
        self.cam.stop()
        self.world.stop()


@pytest.fixture
def rig(tmp_path):
    r = Rig(tmp_path)
    yield r
    r.close()


def test_pick_cup_and_place_it_on_the_bowl(rig):
    ids = rig.ids()
    r = rig.call("pick", {"object_id": ids["red cup"]})
    assert r.ok, r.message
    assert r.data["height_m"] == pytest.approx(0.08, abs=0.005)       # measured by the ToF
    assert rig.truth("red cup")[2] > 0.06                                # actually lifted
    r = rig.call("place", {"object_id": ids["blue bowl"]})
    assert r.ok, r.message
    time.sleep(0.5)
    cup, bowl = rig.truth("red cup"), rig.truth("blue bowl")
    assert math.hypot(cup[0] - bowl[0], cup[1] - bowl[1]) < 0.015       # centred on the bowl
    assert cup[2] == pytest.approx(0.04 + 0.04, abs=0.01)               # resting on its top
    assert not rig.ctl.halted


def test_pick_block_and_hand_it_over(rig):
    ids = rig.ids()
    r = rig.call("pick", {"object_id": ids["green block"]})
    assert r.ok, r.message
    r = rig.call("handover")
    assert r.ok, r.message
    assert "got it" in r.message and rig.asked
    assert rig.ctx.scene.get(ids["green block"]).status == "given"
    assert rig.ctl.joint_positions()["gripper"] > 60                     # let go


def test_handover_releases_when_the_object_is_pulled(rig):
    ids = rig.ids()
    assert rig.call("pick", {"object_id": ids["green block"]}).ok
    block = rig.body("green block")

    def tug(poll, timeout_s):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with rig.world.lock:
                rig.world.data.xfrc_applied[block] = [3.0, 0, 3.0, 0, 0, 0]   # someone pulls it
            if poll():
                with rig.world.lock:
                    rig.world.data.xfrc_applied[block] = 0
                return "<poll>"
            time.sleep(0.05)
        return None

    rig.on_ask = tug
    r = rig.call("handover")
    assert r.ok and "felt you take it" in r.message, r.message


def test_handover_keeps_holding_if_nobody_takes_it(rig):
    rig.cfg.handover.timeout_s = 2
    ids = rig.ids()
    assert rig.call("pick", {"object_id": ids["green block"]}).ok
    rig.answers = ["no wait", None]
    r = rig.call("handover")
    assert not r.ok and "still holding" in r.message
    assert rig.ctx.scene.held() is not None


def test_pick_finds_an_object_that_was_nudged(rig):
    ids = rig.ids()
    with rig.world.lock:                                  # someone moves the block 2.5 cm after the scan
        adr = rig.world.model.jnt_qposadr[rig.world.model.body_jntadr[rig.body("green block")]]
        rig.world.data.qpos[adr:adr + 2] += [0.0, -0.025]
    r = rig.call("pick", {"object_id": ids["green block"]})
    assert r.ok, r.message                                # the close-up re-look found it


def test_pick_fails_cleanly_when_the_object_is_gone(rig):
    ids = rig.ids()
    with rig.world.lock:                                  # someone takes the block away
        adr = rig.world.model.jnt_qposadr[rig.world.model.body_jntadr[rig.body("green block")]]
        rig.world.data.qpos[adr:adr + 3] = [0.6, 0.6, 0.015]
    r = rig.call("pick", {"object_id": ids["green block"]})
    assert not r.ok and "rescan" in r.message
    assert not rig.ctl.halted                             # a failed pick is not an emergency


def test_far_pick_never_halts_the_arm(rig):
    """At 33 cm the closing jaw squeezes the block into the table and the arm used
    to saturate until the overload watchdog halted it. The compliant close eases
    off instead. (Grasping this far out is still unreliable; see HANDOFF.)"""
    rig.cfg.workspace.max_pick_radius_m = 0.38            # lift the cap to exercise the far grasp
    with rig.world.lock:
        adr = rig.world.model.jnt_qposadr[rig.world.model.body_jntadr[rig.body("green block")]]
        rig.world.data.qpos[adr:adr + 2] = [0.33, 0.04]
        rig.world.data.qvel[:] = 0
    ids = rig.ids()
    rig.call("pick", {"object_id": ids["green block"]})
    assert not rig.ctl.halted, rig.ctl.halt_reason


def _move(rig, label, x, y):
    with rig.world.lock:
        adr = rig.world.model.jnt_qposadr[rig.world.model.body_jntadr[rig.body(label)]]
        rig.world.data.qpos[adr:adr + 2] = [x, y]
        rig.world.data.qvel[:] = 0


@pytest.fixture
def finray_rig(tmp_path):
    r = Rig(tmp_path, fingers="finray")
    r.cfg.workspace.max_pick_radius_m = 0.38
    yield r
    r.close()


def test_finray_picks_far_where_the_stock_jaw_fails(finray_rig):
    """28 cm out: the stock jaw closes on nothing here; the Fin-Ray fins hold it."""
    _move(finray_rig, "green block", 0.28, 0.04)
    ids = finray_rig.ids()
    r = finray_rig.call("pick", {"object_id": ids["green block"]})
    assert r.ok, r.message
    assert finray_rig.truth("green block")[2] > 0.05 and not finray_rig.ctl.halted


def test_finray_cup_into_bowl(finray_rig):
    """The 5 cm cup used to wedge into the table and overload the arm at 1.0 N*m."""
    ids = finray_rig.ids()
    r = finray_rig.call("pick", {"object_id": ids["red cup"]})
    assert r.ok, r.message
    r = finray_rig.call("place", {"object_id": ids["blue bowl"]})
    assert r.ok, r.message
    assert not finray_rig.ctl.halted


def test_place_reports_an_object_that_rolled_away(rig):
    """Letting go is not placing: if the object ends up somewhere else (bounced off
    a rim, rolled), place says so instead of claiming success."""
    ids = rig.ids()
    assert rig.call("pick", {"object_id": ids["green block"]}).ok
    block = rig.body("green block")
    m = rig.world.model
    adr = m.jnt_qposadr[m.body_jntadr[block]]
    set_gripper = rig.ctl.set_gripper

    def let_go_and_roll(deg, *a, **k):
        r = set_gripper(deg, *a, **k)
        time.sleep(0.3)
        with rig.world.lock:                      # it rolled 12 cm towards the base
            q = rig.world.data.qpos
            q[adr:adr + 3] = [q[adr] - 0.12, q[adr + 1], 0.0125]
            rig.world.data.qvel[m.body_dofadr[block]:m.body_dofadr[block] + 6] = 0
        return r

    rig.ctl.set_gripper = let_go_and_roll
    r = rig.call("place", {"object_id": ids["blue bowl"]})
    assert not r.ok and "ended up" in r.message, r.message
    assert rig.ctx.scene.get(ids["green block"]).status == "on_table"


def test_carrying_clears_an_unseen_cup_on_the_way(finray_rig):
    rig = finray_rig
    """A cup the scan never saw stands between a far pick and the drop spot. Far
    out the hover is only ~10 cm, so the carried block's bottom hung at ~7 cm and
    knocked the 8 cm cup over, shoving it into the spot until the elbow overloaded
    (Fin-Ray eval trial 7, 2026-12-03; same layout). Place now crosses high enough
    to clear anything up to DEFAULT_NEIGHBOUR_H_M."""
    _move(rig, "green block", 0.243, 0.036)
    _move(rig, "blue bowl", 0.12, 0.20)            # out of the way
    time.sleep(0.3)
    for _ in range(3):              # this far out the pick itself sometimes bumps the block: not under test
        ids = rig.ids()
        if (picked := rig.call("pick", {"object_id": ids["green block"]})).ok:
            break
    assert picked.ok, picked.message
    _move(rig, "red cup", 0.20, -0.053)            # after the scan: the scene doesn't know it's here
    time.sleep(0.3)
    r = rig.call("place", {"location": "right"})
    assert r.ok, r.message
    cup = rig.truth("red cup")
    assert math.hypot(cup[0] - 0.20, cup[1] + 0.053) < 0.01 and cup[2] > 0.03     # untouched, upright
    assert not rig.ctl.halted


def test_block_onto_the_tall_cup_far_out(finray_rig):
    """The user's case (2026-12-07): "put the green cube on the red cup" was refused
    as out of reach. The scan puts a tall object's middle where its line of sight
    meets the TABLE: the 8 cm cup at 29 cm read as ~34 cm. Placing also aimed the
    gripper's grasp point, not the block (it sits 1-2 cm off it, by the fixed
    finger), so the block landed on the rim and fell - and was reported "placed".
    A block on a 5 cm top still misses sometimes (~60% in the stack eval), so: it
    must never be refused, never claim a block that isn't on the cup, and get
    there within a few honest tries. Layout = stack eval trial 14."""
    rig = finray_rig
    _move(rig, "blue bowl", 0.167, 0.068)
    placed = None
    for _attempt in range(6):
        _move(rig, "red cup", 0.279, -0.078)
        _move(rig, "green block", 0.128, -0.082)
        with rig.world.lock:                       # upright again if a miss knocked the cup over
            adr = rig.world.model.jnt_qposadr[rig.world.model.body_jntadr[rig.body("red cup")]]
            rig.world.data.qpos[adr + 2:adr + 7] = [0.04, 1, 0, 0, 0]
        rig.call("home")
        time.sleep(0.5)
        rig.ctx.scene = type(rig.ctx.scene)()      # fresh scene: a new attempt starts from a scan
        ids = rig.ids()
        if not (picked := rig.call("pick", {"object_id": ids["green block"]})).ok:
            continue                               # the pick is not under test
        assert rig.ctx.scene.get(ids["green block"]).grasp["offset"][0] < -0.005    # it sits off the grasp point
        r = rig.call("place", {"object_id": ids["red cup"]})
        assert "refused" not in r.message and "no reachable" not in r.message, r.message
        assert rig.ctx.scene.get(ids["red cup"]).est_height == pytest.approx(0.08, abs=0.01)
        time.sleep(0.5)
        block, cup = rig.truth("green block"), rig.truth("red cup")
        on_cup = math.hypot(block[0] - cup[0], block[1] - cup[1]) < 0.025 and block[2] > 0.08
        assert on_cup or not r.ok, f"claimed {r.message!r} but the block is at {block}"     # never a false "done"
        if r.ok:
            placed = r
            break
    assert placed is not None, "no successful stack in 6 tries"
    rig.call("home")
    time.sleep(0.5)
    assert rig.truth("green block")[2] > 0.08                                  # going home didn't sweep it off
    assert not rig.ctl.halted
