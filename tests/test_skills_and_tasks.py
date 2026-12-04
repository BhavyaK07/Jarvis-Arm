import json
from types import SimpleNamespace

from jarvis_arm.brain.agent import ScriptedAgent, TaskResult
from jarvis_arm.brain.chat import GroqChat
from jarvis_arm.config import ChatCfg
from jarvis_arm.executive.task_runner import TaskRunner


def test_registry_validates(mock_ctx, registry):
    assert not registry.call(mock_ctx, "teleport", {}).ok
    r = registry.call(mock_ctx, "pick", {"object_id": "DROP TABLE"})
    assert not r.ok and "invalid args" in r.message
    r = registry.call(mock_ctx, "place", {"object_id": "obj1", "location": "left"})
    assert not r.ok and "exactly one" in r.message
    names = {s["name"] for s in registry.schemas()}
    assert {"scan", "find", "pick", "place", "move_to", "open_gripper", "close_gripper",
            "home", "say", "ask_user"} <= names


def test_scan_find_pick_place(mock_ctx, registry):
    r = registry.call(mock_ctx, "scan", {})
    assert r.ok and len(r.data["objects"]) == 3
    cup = registry.call(mock_ctx, "find", {"description": "red cup"}).data["objects"][0]
    bowl = registry.call(mock_ctx, "find", {"description": "bowl"}).data["objects"][0]
    assert registry.call(mock_ctx, "pick", {"object_id": cup["id"]}).ok
    assert not registry.call(mock_ctx, "pick", {"object_id": bowl["id"]}).ok  # hands full
    assert registry.call(mock_ctx, "place", {"object_id": bowl["id"]}).ok
    assert mock_ctx.scene.get(cup["id"]).status == "placed"
    assert mock_ctx.sim_world.held is None


def test_pick_detects_moved_object_with_tof(mock_ctx, registry):
    cup = registry.call(mock_ctx, "find", {"description": "red cup"}).data["objects"][0]
    obj = next(o for o in mock_ctx.sim_world.objects if o.label == "red cup")
    obj.x += 0.1                                 # someone moved it after the scan
    r = registry.call(mock_ctx, "pick", {"object_id": cup["id"]})
    assert not r.ok and "ToF" in r.message


def test_task_runner_end_to_end(mock_ctx, registry, cfg):
    runner = TaskRunner(ScriptedAgent(list(cfg.locations)), registry, mock_ctx, cfg.agent, cfg.logging.dir)
    res = runner.run_sync("put the red cup in the bowl")
    assert res.ok, res.summary
    assert [s.skill for s in res.steps] == ["find", "pick", "find", "place", "home"]
    line = json.loads(open(f"{cfg.logging.dir}/tasks.jsonl").readline())
    assert line["ok"] and line["instruction"] == "put the red cup in the bowl"


def test_task_runner_budget_and_halt(mock_ctx, registry, cfg):
    class Looper:
        def run(self, instruction, call, tools):
            while True:
                call("scan", {})

    cfg.agent.max_calls = 3
    runner = TaskRunner(Looper(), registry, mock_ctx, cfg.agent, cfg.logging.dir)
    res = runner.run_sync("loop forever")
    assert not res.ok and "budget" in res.summary and len(res.steps) == 3

    mock_ctx.controller.halt("test")
    res = runner.run_sync("loop forever")
    assert not res.ok and "halted" in res.summary


def test_retry_limit_per_step(mock_ctx, registry, cfg):
    class Stubborn:
        def run(self, instruction, call, tools):
            for _ in range(5):
                call("pick", {"object_id": "obj99"})
            return TaskResult(False, "gave up")

    runner = TaskRunner(Stubborn(), registry, mock_ctx, cfg.agent, cfg.logging.dir)
    msgs = [s.result["message"] for s in runner.run_sync("x").steps]
    attempts = cfg.agent.max_retries_per_step + 1
    assert sum("retry limit" in m for m in msgs) == 5 - attempts


# ---------------------------------------------------------------- chat
def _msg(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class FakeGroq:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        return self.replies.pop(0)


def test_chat_do_task_tool_call():
    call = SimpleNamespace(id="c1", function=SimpleNamespace(
        name="do_task", arguments=json.dumps({"instruction": "put the red cup in the bowl"})))
    fake = FakeGroq([_msg(None, [call]), _msg("Cup is in the bowl. Applause optional.")])
    chat = GroqChat(ChatCfg(), "k", client=fake)
    turn = chat.respond("put the red cup in the bowl please")
    assert turn.task == "put the red cup in the bowl" and turn.reply
    roles = [m["role"] for m in chat.history]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert "bowl" in chat.report(turn.task, TaskResult(True, "done"))


def test_chat_history_capped_and_starts_with_user():
    fake = FakeGroq([_msg(f"r{i}") for i in range(50)])
    chat = GroqChat(ChatCfg(history_turns=3), "k", client=fake)
    for i in range(20):
        chat.respond(f"q{i}")
    assert len(chat.history) <= 6 and chat.history[0]["role"] == "user"
    assert fake.requests[-1]["messages"][0]["role"] == "system"


def test_halt_during_step_aborts_task(mock_ctx, registry, cfg):
    class HaltMidway:
        def run(self, instruction, call, tools):
            mock_ctx.controller.halt("voice stop")
            call("find", {"description": "red cup"})
            return TaskResult(False, "should not get here")

    runner = TaskRunner(HaltMidway(), registry, mock_ctx, cfg.agent, cfg.logging.dir)
    res = runner.run_sync("x")
    assert "aborted" in res.summary and "voice stop" in res.summary


def test_handover_reply_needs_a_clear_yes():
    from jarvis_arm.skills.manipulation import handover_reply
    for take in ("got it", "Thanks!", "ok", "yes I have it", "you can let go"):
        assert handover_reply(take) == "take", take
    for wait in ("no", "not yet", "wait a second", "no, I don't have it"):
        assert handover_reply(wait) == "wait", wait
    for other in ("put everything in the bowl", "what is that", "give me the cup instead"):
        assert handover_reply(other) == "other", other


def test_handover_keeps_holding_on_an_unrelated_reply(mock_ctx, registry):
    cup = registry.call(mock_ctx, "find", {"description": "red cup"}).data["objects"][0]
    assert registry.call(mock_ctx, "pick", {"object_id": cup["id"]}).ok
    mock_ctx.ask_user = lambda q, **kw: "put everything in the bowl"
    r = registry.call(mock_ctx, "handover", {})
    assert not r.ok and r.data["user_said"] == "put everything in the bowl"
    assert mock_ctx.scene.held() is not None and mock_ctx.sim_world.held is not None


def test_chat_does_not_narrate_a_plan_with_a_task():
    call = SimpleNamespace(id="c1", function=SimpleNamespace(
        name="do_task", arguments=json.dumps({"instruction": "clear the table"})))
    plan = ("I'll assume clear means move stuff off the surface and into a neat pile. "
            "If you had a bin in mind, let me know.")
    fake = FakeGroq([_msg(plan, [call]), _msg("On it.", [call])])
    chat = GroqChat(ChatCfg(), "k", client=fake)
    turn = chat.respond("clear the table")
    assert turn.task == "clear the table" and "assume" not in turn.reply
    assert all("assume" not in (m.get("content") or "") for m in chat.history)
    assert chat.respond("clear the table").reply == "On it."    # short acks pass through


def test_pick_refuses_beyond_pick_reach(mock_ctx, registry):
    cup = registry.call(mock_ctx, "find", {"description": "red cup"}).data["objects"][0]
    obj = mock_ctx.scene.get(cup["id"])
    obj.x, obj.y = 0.30, 0.05                       # 30 cm out: placeable, not pickable
    r = registry.call(mock_ctx, "pick", {"object_id": cup["id"]})
    assert not r.ok and "closer" in r.message and r.data["distance_m"] == 0.304
    assert mock_ctx.scene.held() is None


def test_hold_check_trusts_the_tof_for_finray_once_lifted():
    """Soft fins make the jaw angle wrong both ways; once lifted the palm ToF decides.
    The stock jaw keeps jaw-first (its ToF beam misses narrow objects)."""
    from jarvis_arm.config import load_config
    from jarvis_arm.skills.manipulation import _holding

    def ctx(fingers, jaw, tof_mm):
        cfg = load_config()
        cfg.gripper.fingers = fingers
        return SimpleNamespace(cfg=cfg, controller=SimpleNamespace(joint_positions=lambda: {"gripper": jaw}),
                               tof=SimpleNamespace(read_mm=lambda: tof_mm))
    # Fin-Ray: jaw says empty (-8), ToF sees the object 45 mm away -> holding
    assert _holding(ctx("finray", -8, 45), lifted=True)
    # Fin-Ray: jaw says holding (-3.9: a fin pressed on something), ToF sees the table -> NOT holding
    assert not _holding(ctx("finray", -3.9, 111), lifted=True)
    # Fin-Ray, no ToF reading: fall back to the jaw
    assert _holding(ctx("finray", 5, None), lifted=True)
    # on the table only the jaw counts (the ToF sees the object we're about to pick)
    assert not _holding(ctx("finray", -9, 30), lifted=False)
    # stock: jaw first, ToF backs it up
    assert _holding(ctx("stock", 10, 300), lifted=True)
    assert _holding(ctx("stock", 1, 40), lifted=True)
    assert not _holding(ctx("stock", 1, 300), lifted=True)


def test_jaw_opens_only_as_wide_as_the_object_needs():
    """A narrow object gets a narrow opening (short, gentle swing); anything too
    wide for the table falls back to the full pre-grasp opening."""
    from jarvis_arm.config import load_config
    from jarvis_arm.skills.manipulation import FINGERS, JAW_OPEN_MARGIN_M, _opening_for

    for fingers in ("stock", "finray"):
        cfg = load_config()
        cfg.gripper.fingers = fingers
        ctx = SimpleNamespace(cfg=cfg)
        table = dict(FINGERS[fingers].inner_x_by_deg)
        narrow, wide = _opening_for(ctx, 0.015), _opening_for(ctx, 0.03)
        assert narrow < wide <= cfg.gripper.pregrasp_deg
        assert table[narrow] >= 0.015 + JAW_OPEN_MARGIN_M           # the moving finger clears it
        assert _opening_for(ctx, 0.2) == cfg.gripper.pregrasp_deg     # too wide: open fully


def test_approach_replans_when_a_closer_look_moves_the_target_out_of_reach():
    """Eval 2026-11-30: near the base a re-aim of 1-2 cm left the hover a few mm
    out of reach at the planned pitch/roll and the pick failed; another
    roll/hover reaches it."""
    from jarvis_arm.arm.kinematics import Kinematics
    from jarvis_arm.config import load_config
    from jarvis_arm.skills.manipulation import Approach

    cfg = load_config()
    cfg.gripper.fingers = "finray"
    ctx = SimpleNamespace(cfg=cfg, controller=SimpleNamespace(kin=Kinematics(cfg.joints, "finray")))
    t = cfg.workspace.table_z_m
    ap = Approach.plan(ctx, 0.146, -0.058, t + 0.02)
    ap.retarget(0.126, -0.050)
    assert not ap.reachable(ap.hover())
    assert ap.adapt()
    assert ap.reachable(ap.target) and ap.reachable(ap.hover())
    assert ap.hover_z >= t + 0.07 - 1e-9                       # still within the planned limits
    # nothing reaches a point 60 cm out: report it, and leave the approach as it was
    ap.retarget(0.60, 0.0)
    before = (ap.pitch, ap.roll, ap.hover_z, *ap.target)
    assert not ap.adapt()
    assert (ap.pitch, ap.roll, ap.hover_z, *ap.target) == before


def test_place_tries_off_centre_only_on_wide_targets():
    from jarvis_arm.skills.manipulation import PLACE_NUDGE_MAX_M, _place_nudges
    from jarvis_arm.world.scene import SceneObject

    assert list(_place_nudges(0.15, 0.0, None)) == [(0.0, 0.0)]              # table spot: exact
    block = SceneObject("o1", "green block", 0.15, 0.0, 1.0, width=0.02)
    assert list(_place_nudges(0.15, 0.0, block)) == [(0.0, 0.0)]              # too small to miss
    bowl = SceneObject("o2", "blue bowl", 0.0, 0.15, 1.0, width=0.13)
    nudges = list(_place_nudges(0.0, 0.15, bowl))
    assert nudges[0] == (0.0, 0.0) and nudges[1][1] > 0                       # centre, then outward
    assert all(abs(dx) < 1e-9 and abs(dy) <= PLACE_NUDGE_MAX_M + 1e-9 for dx, dy in nudges)
