"""Task agents: turn one instruction into a sequence of validated skill calls.

The agent never touches hardware: it only gets `call(name, args)`, which the
TaskRunner wraps with budget, retry limits, cancellation and logging.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol

from ..skills.registry import SkillResult

if TYPE_CHECKING:
    from ..config import AgentCfg

log = logging.getLogger(__name__)

SkillCaller = Callable[[str, dict[str, Any]], SkillResult]


@dataclass
class StepRecord:
    skill: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass
class TaskResult:
    ok: bool
    summary: str
    steps: list[StepRecord] = field(default_factory=list)


class TaskAgent(Protocol):
    def run(self, instruction: str, call: SkillCaller, tools: list[dict[str, Any]]) -> TaskResult: ...


# ---------------------------------------------------------------------------
class ScriptedAgent:
    """Offline rule-based planner. Good enough to drive the mock stack and the
    tests; the real planner is GeminiAgent."""

    _PLACE = re.compile(r"\b(?:put|place|move|drop)\s+(?:the\s+)?(.+?)\s+(?:in|into|on|onto|to|at|inside)\s+(?:the\s+)?(.+)", re.I)
    _GIVE = re.compile(r"\b(?:give|hand|bring|pass|fetch)\s+(?:me\s+)?(?:the\s+|this\s+|that\s+)?(.+?)(?:\s+to me)?$", re.I)
    _PICK = re.compile(r"\b(?:pick\s+up|pick|grab|get|take)\s+(?:the\s+)?(.+)", re.I)

    def __init__(self, locations: list[str] | None = None):
        self.locations = set(locations or [])

    def run(self, instruction: str, call: SkillCaller, tools: list[dict[str, Any]]) -> TaskResult:
        text = instruction.strip().rstrip(".!?")
        low = text.lower()
        if m := self._GIVE.search(text):
            return self._give(call, m.group(1))
        if m := self._PLACE.search(text):
            return self._pick_and_place(call, m.group(1), m.group(2))
        if m := self._PICK.search(text):
            ok, msg, _ = self._pick(call, m.group(1))
            return TaskResult(ok, msg)
        if re.search(r"\b(scan|look|see|what'?s on)\b", low):
            r = call("scan", {})
            labels = [o["label"] for o in r.data.get("objects", [])]
            return TaskResult(r.ok, f"I see: {', '.join(labels) or 'nothing'}" if r.ok else r.message)
        if "home" in low:
            r = call("home", {})
            return TaskResult(r.ok, r.message)
        if re.search(r"\bopen\b", low):
            r = call("open_gripper", {})
            return TaskResult(r.ok, r.message)
        if re.search(r"\bclose\b", low):
            r = call("close_gripper", {})
            return TaskResult(r.ok, r.message)
        return TaskResult(False, f"offline planner can't handle '{instruction}'")

    @staticmethod
    def _best(r: SkillResult) -> dict | None:
        objs = r.data.get("objects", []) if r.ok else []
        return max(objs, key=lambda o: o["confidence"]) if objs else None

    def _pick(self, call: SkillCaller, what: str) -> tuple[bool, str, dict | None]:
        for _attempt in range(2):           # verify -> rescan -> retry once
            obj = self._best(call("find", {"description": what}))
            if obj is None:
                return False, f"couldn't find the {what}", None
            r = call("pick", {"object_id": obj["id"]})
            if r.ok:
                return True, f"picked up the {obj['label']}", obj
        return False, f"pick of the {what} failed: {r.message}", None

    def _give(self, call: SkillCaller, what: str) -> TaskResult:
        ok, msg, obj = self._pick(call, what)
        if not ok:
            return TaskResult(False, msg)
        r = call("handover", {})
        return TaskResult(r.ok, f"gave you the {obj['label']}" if r.ok else r.message)

    def _pick_and_place(self, call: SkillCaller, what: str, where: str) -> TaskResult:
        ok, msg, obj = self._pick(call, what)
        if not ok:
            return TaskResult(False, msg)
        if where.lower() in self.locations:
            r = call("place", {"location": where.lower()})
        else:
            tgt = self._best(call("find", {"description": where}))
            if tgt is None:
                call("home", {})
                return TaskResult(False, f"I'm holding the {obj['label']} but can't find the {where}")
            r = call("place", {"object_id": tgt["id"]})
        call("home", {})
        return TaskResult(r.ok, f"put the {obj['label']} in the {where}" if r.ok else r.message)


# ---------------------------------------------------------------------------
# GeminiAgent: open-ended planning with Gemini Robotics-ER 2.
#
# The loop (one skill per model turn, so every decision sees the last result):
#
#   turn 0 input : instruction + known scene + named locations
#   model        : function_call(skill, args)          <- validated by the registry
#   us           : function_result(SkillResult [+ camera frame after scan/find])
#   ...repeat... : until the model calls finish(success, summary)
#
# The model never sees angles or coordinates it could send back: skills take
# object ids and location names only. TaskRunner's `call` enforces the skill
# budget, retry cap, cancel and halt by raising TaskAborted, which we let
# propagate.

SYSTEM_PROMPT = """\
You plan tasks for a small desktop robot arm (SO-101, one parallel gripper, a camera on the wrist).
You act ONLY by calling the provided functions, one per turn. After each call you get its result; \
decide the next call from that result.

How the world works:
- Objects are known by ids like 'obj3'. Get ids from scan (everything) or find (a description). \
Never invent an id. Positions are metres in the arm's base frame: x forward, y to the arm's left.
- pick needs the gripper empty; place and handover need something held.
- "give me X" / "hand me X" = pick X, then handover. "put X in/on Y" = pick X, then place onto Y's id. \
Named table spots (place with location=...): {locations}.
- Objects marked status 'placed' or 'given' are done; 'missing' means a pick found nothing there.

Recovering from failures:
- If pick fails, scan or find again before retrying: the object may have moved. Don't repeat an identical \
failed call more than once.
- If something you need is not visible, say so and finish(success=false). If the request is ambiguous \
(e.g. two matching objects and it matters), ask_user once. If the user gives no answer, don't guess \
at something that needs them (like handover): finish(success=false) and say what you need to know.
- If an object can't be reached or a skill keeps refusing, give up on that object and move on or finish.

Finishing:
- After a task that moved two or more objects, scan once more and check that each one ended up where \
it should. An object that fell or bounced away shows up as 'missing', with a new 'on_table' id where it \
really is. Fix anything that isn't right, or report it.
- A failed pick, place or handover is NOT done, even if a later scan looks fine: redo it (pick the \
object up again and place it again) until it succeeds, or finish(success=false).
- When the task is done, or cannot be done, call finish(success, summary). The summary is one short \
sentence for the user, saying what you actually did (and what failed, if anything).
- Keep it short: don't call say for routine progress; finish reports the result.
"""

FINISH_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "finish",
    "description": "End the task. Call this exactly once, when the task is complete or cannot be completed.",
    "parameters": {
        "type": "object",
        "properties": {
            "success": {"type": "boolean", "description": "true if the whole request was done"},
            "summary": {"type": "string", "description": "one short sentence for the user"},
        },
        "required": ["success", "summary"],
    },
}

FrameProvider = Callable[[], "bytes | None"]          # current camera frame as JPEG
SceneProvider = Callable[[], "list[dict[str, Any]]"]  # Scene.summary()


def clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic JSON schema -> the subset Gemini function declarations accept:
    inline $refs, turn Optional (anyOf [T, null]) into T, drop titles/null defaults."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(defs[node["$ref"].split("/")[-1]])
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            if len(options) == 1:
                rest = {k: v for k, v in node.items() if k != "anyOf"}
                return walk({**options[0], **rest})
        out = {}
        for k, v in node.items():
            if k in ("title", "$defs") or (k == "default" and v is None):
                continue
            out[k] = walk(v) if k in ("properties", "items", "anyOf") or isinstance(v, dict) else v
        if out.get("type") == "object":
            out.setdefault("properties", {})
        return out

    return walk(schema)


def function_tools(declarations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools = [{"type": "function", "name": d["name"], "description": d["description"],
              "parameters": clean_schema(d["parameters"])} for d in declarations]
    return tools + [FINISH_TOOL]


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def new_function_calls(steps: list[Any] | None) -> list[Any]:
    """Function calls the model made in its latest output (after our last input)."""
    calls: list[Any] = []
    for step in reversed(steps or []):
        t = _get(step, "type")
        if t in ("user_input", "function_result"):
            break
        if t == "function_call":
            calls.append(step)
    return calls[::-1]


def encode_jpeg(image: Any, max_side: int, quality: int = 80) -> bytes | None:
    import cv2

    h, w = image.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        image = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


class GeminiAgent:
    """Tool-calling loop on Gemini Robotics-ER 2 via the Interactions API.

    Turns are chained with previous_interaction_id, so the server keeps the
    history (including the model's thought signatures) and we only send what
    is new each turn. That needs store=True: the conversation, including the
    frames attached to scan/find results, is kept server-side (unlike
    grounding, which uses store=False).
    """

    LOOK_SKILLS = ("scan", "find")
    ACTION_SKILLS = ("pick", "place", "handover")   # a failure here blocks finish(success=true)

    def __init__(self, cfg: "AgentCfg", api_key: str | None, *, client: Any | None = None,
                 scene: SceneProvider | None = None, frame: FrameProvider | None = None,
                 locations: list[str] | None = None, log_dir: str | Path | None = None):
        if client is None:
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY not set")
            from google import genai  # vision extra
            from ..perception.grounding import http_options
            client = genai.Client(api_key=api_key, http_options=http_options(cfg.api_version))
        self.client, self.cfg = client, cfg
        self.scene, self.frame = scene, frame
        self.locations = list(locations or [])
        self.log_path = Path(log_dir) / "agent.jsonl" if log_dir else None

    # ------------------------------------------------------------ loop
    def run(self, instruction: str, call: SkillCaller, tools: list[dict[str, Any]]) -> TaskResult:
        fn_tools = function_tools(tools)
        system = SYSTEM_PROMPT.format(locations=", ".join(self.locations) or "none")
        pending: Any = [{"type": "text", "text": self._opening(instruction)}]
        prev_id: str | None = None
        last: SkillResult | None = None
        failed_action: tuple[str, str] | None = None   # latest action skill, if it failed
        pushed_back = False
        run_id = time.strftime("%Y%m%d-%H%M%S")

        for turn in range(self.cfg.max_turns):
            t0 = time.monotonic()
            try:
                resp = self._create(system, fn_tools, pending, prev_id)
            except Exception as e:  # noqa: BLE001
                from ..perception.grounding import _status
                if _status(e) != 429:
                    raise
                log.error("agent rate-limited: %s", e)
                return TaskResult(False, "I've hit the Gemini request limit, so I can't plan right now")
            prev_id = _get(resp, "id")
            calls = new_function_calls(_get(resp, "steps"))
            text = _get(resp, "output_text", "") or ""
            self._log(run_id, turn, instruction, resp, calls, text, time.monotonic() - t0)

            if not calls:   # plain text instead of finish(): accept it as the summary
                ok = (last.ok if last is not None else False) and failed_action is None
                return TaskResult(ok, text.strip() or ("done" if ok else "I couldn't work out how to do that"))

            results = []
            for i, c in enumerate(calls):
                name, args, cid = _get(c, "name"), _get(c, "arguments") or {}, _get(c, "id")
                if i > 0:   # one action per turn: the next decision must see this result
                    results.append(self._result(cid, name, SkillResult(
                        False, "not run: only the first call of a turn runs; call it again if still needed")))
                    continue
                if name == "finish":
                    summary = str(args.get("summary") or "").strip()
                    success = bool(args.get("success"))
                    if success and failed_action is not None:
                        # The robot said its last action failed; don't let a rescan talk over it.
                        if not pushed_back:
                            pushed_back = True
                            results.append(self._result(cid, name, SkillResult(False, (
                                f"not finished: your last {failed_action[0]} failed ({failed_action[1]}). "
                                "Redo it until it succeeds, or finish(success=false)."))))
                            continue
                        log.warning("agent claimed success after a failed %s; reporting failure",
                                    failed_action[0])
                        return TaskResult(False, f"I'm not sure it worked: {failed_action[1]}")
                    return TaskResult(success, summary or "done")
                last = call(name, dict(args))   # TaskAborted propagates to the TaskRunner
                if name in self.ACTION_SKILLS:
                    failed_action = None if last.ok else (name, last.message)
                results.append(self._result(cid, name, last, with_frame=name in self.LOOK_SKILLS and last.ok))
            pending = results

        return TaskResult(False, f"gave up after {self.cfg.max_turns} planning turns")

    # ------------------------------------------------------------ pieces
    def _opening(self, instruction: str) -> str:
        known = [o for o in (self.scene() if self.scene else []) if o.get("status") != "given"]
        scene = json.dumps(known) if known else "nothing yet (call scan or find)"
        return f"Task from the user: {instruction}\n\nObjects already known from earlier looks: {scene}"

    def _result(self, call_id: str, name: str, res: SkillResult, with_frame: bool = False) -> dict[str, Any]:
        payload: Any = json.dumps(res.to_dict(), default=str)
        if with_frame and self.cfg.send_frames and self.frame is not None:
            jpeg = self.frame()
            if jpeg:
                payload = [{"type": "text", "text": payload},
                           {"type": "image", "mime_type": "image/jpeg",
                            "data": base64.b64encode(jpeg).decode()}]
        step = {"type": "function_result", "call_id": call_id, "name": name, "result": payload}
        if not res.ok:
            step["is_error"] = True
        return step

    def _create(self, system: str, tools: list[dict[str, Any]], pending: Any, prev_id: str | None) -> Any:
        from ..perception.grounding import _retryable

        payload: dict[str, Any] = dict(
            model=self.cfg.model, input=pending, tools=tools, system_instruction=system, store=True,
            generation_config={"thinking_level": self.cfg.thinking_level,
                               "temperature": self.cfg.temperature, "tool_choice": "any"},
            timeout=self.cfg.timeout_s,
        )
        if prev_id:
            payload["previous_interaction_id"] = prev_id
        for attempt in range(self.cfg.retries + 1):
            try:
                return self.client.interactions.create(**payload)
            except Exception as e:  # noqa: BLE001
                daily = "per day" in str(e)   # waiting seconds won't fix a daily quota
                if attempt < self.cfg.retries and _retryable(e) and not daily:
                    log.warning("agent turn attempt %d failed (%s); retrying", attempt + 1, e)
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        raise AssertionError("unreachable")

    def _log(self, run_id: str, turn: int, instruction: str, resp: Any, calls: list[Any],
             text: str, latency: float) -> None:
        log.info("agent turn %d: %s%s (%.1fs)", turn,
                 ", ".join(f"{_get(c, 'name')}({_get(c, 'arguments')})" for c in calls) or "-",
                 f" text={text[:80]!r}" if text else "", latency)
        if self.log_path is None:
            return
        try:
            from ..perception.grounding import _usage
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps({
                    "run": run_id, "turn": turn, "instruction": instruction if turn == 0 else None,
                    "interaction_id": _get(resp, "id"), "latency_s": round(latency, 2),
                    "calls": [{"name": _get(c, "name"), "args": _get(c, "arguments")} for c in calls],
                    "text": text, "usage": _usage(resp),
                }, default=str) + "\n")
        except OSError:
            log.exception("could not write agent log")
