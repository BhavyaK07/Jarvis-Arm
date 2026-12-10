"""GeminiAgent loop against a scripted fake of the Interactions API.

The fake plays the model: each turn it reads the function results we sent and
returns the next function call, so these tests check the plumbing (chaining,
one call per turn, finish, frames, budget) without the network. Live behaviour
is checked by hand in the sim (see notes/agent_guide.md).
"""
import json
from types import SimpleNamespace

import numpy as np

from jarvis_arm.brain.agent import (GeminiAgent, clean_schema, encode_jpeg, function_tools,
                                    new_function_calls)
from jarvis_arm.brain.tools import skill_declarations
from jarvis_arm.executive.task_runner import TaskRunner


def fc(name, cid="c1", **args):
    return {"type": "function_call", "id": cid, "name": name, "arguments": args}


class FakeModel:
    """`policy(turn, request) -> list of steps` plays the model."""

    def __init__(self, policy):
        self.policy, self.requests = policy, []
        self.interactions = self

    def create(self, **req):
        self.requests.append(req)
        steps = self.policy(len(self.requests) - 1, req)
        text = "".join(c["text"] for s in steps if s["type"] == "model_output" for c in s["content"])
        return SimpleNamespace(id=f"int_{len(self.requests)}", steps=steps, output_text=text, usage=None)


def result_of(req):
    """The JSON SkillResult inside the first function_result we sent."""
    r = req["input"][0]["result"]
    return json.loads(r[0]["text"] if isinstance(r, list) else r)


def make(cfg, mock_ctx, registry, policy, frame=None):
    model = FakeModel(policy)
    agent = GeminiAgent(cfg.agent, None, client=model, scene=mock_ctx.scene.summary,
                        frame=frame, locations=list(cfg.locations), log_dir=cfg.logging.dir)
    return model, TaskRunner(agent, registry, mock_ctx, cfg.agent, cfg.logging.dir)


def test_schemas_are_gemini_friendly(registry):
    tools = function_tools(skill_declarations(registry))
    names = [t["name"] for t in tools]
    assert names[-1] == "finish" and {"scan", "pick", "place", "handover"} <= set(names)
    text = json.dumps(tools)
    assert "$ref" not in text and "$defs" not in text and '"title"' not in text
    place = next(t for t in tools if t["name"] == "place")["parameters"]
    assert place["properties"]["object_id"]["type"] == "string"     # Optional[str] -> string


def test_clean_schema_inlines_refs():
    s = {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}},
         "$defs": {"A": {"type": "string", "title": "A"}}}
    assert clean_schema(s) == {"type": "object", "properties": {"a": {"type": "string"}}}


def test_put_cup_in_bowl(mock_ctx, registry, cfg):
    ids = {}

    def policy(turn, req):
        if turn == 0:
            assert "red cup" in req["input"][0]["text"] and "previous_interaction_id" not in req
            assert req["store"] is True and req["generation_config"]["tool_choice"] == "any"
            return [{"type": "thought", "signature": "x"}, fc("scan")]
        assert req["previous_interaction_id"] == f"int_{turn}"
        res = result_of(req)
        assert res["ok"], res
        if turn == 1:
            ids.update({o["label"]: o["id"] for o in res["data"]["objects"]})
            return [fc("pick", object_id=ids["red cup"])]
        if turn == 2:
            return [fc("place", object_id=ids["blue bowl"])]
        return [fc("finish", success=True, summary="The red cup is in the blue bowl.")]

    model, runner = make(cfg, mock_ctx, registry, policy)
    res = runner.run_sync("put the red cup in the blue bowl")
    assert res.ok and res.summary == "The red cup is in the blue bowl."
    assert [s.skill for s in res.steps] == ["scan", "pick", "place"]
    assert len(model.requests) == 4
    log = [json.loads(line) for line in open(f"{cfg.logging.dir}/agent.jsonl")]
    assert [e["turn"] for e in log] == [0, 1, 2, 3]


def test_only_first_call_per_turn_runs(mock_ctx, registry, cfg):
    def policy(turn, req):
        if turn == 0:
            return [fc("scan", "a"), fc("home", "b")]
        if turn == 1:
            first, second = req["input"]
            assert first["call_id"] == "a" and "is_error" not in first
            assert second["call_id"] == "b" and second["is_error"] and "not run" in second["result"]
        return [fc("finish", success=True, summary="ok")]

    _, runner = make(cfg, mock_ctx, registry, policy)
    res = runner.run_sync("look")
    assert res.ok and [s.skill for s in res.steps] == ["scan"]


def test_failures_reach_the_model(mock_ctx, registry, cfg):
    def policy(turn, req):
        if turn == 0:
            return [fc("pick", object_id="obj99")]
        r = req["input"][0]
        assert r["is_error"] and "no object obj99" in result_of(req)["message"]
        return [fc("finish", success=False, summary="I couldn't find it.")]

    _, runner = make(cfg, mock_ctx, registry, policy)
    res = runner.run_sync("pick up the thing")
    assert not res.ok and res.summary == "I couldn't find it."


def test_scan_result_carries_frame(mock_ctx, registry, cfg):
    jpeg = encode_jpeg(np.zeros((480, 640, 3), np.uint8), 320)

    def policy(turn, req):
        if turn == 0:
            return [fc("scan")]
        parts = req["input"][0]["result"]
        assert parts[0]["type"] == "text" and parts[1]["type"] == "image"
        assert parts[1]["mime_type"] == "image/jpeg"
        return [fc("finish", success=True, summary="seen")]

    _, runner = make(cfg, mock_ctx, registry, policy, frame=lambda: jpeg)
    assert runner.run_sync("what's on the table").ok


def test_plain_text_ends_task(mock_ctx, registry, cfg):
    def policy(turn, req):
        if turn == 0:
            return [fc("home")]
        return [{"type": "model_output", "content": [{"type": "text", "text": "Went home."}]}]

    _, runner = make(cfg, mock_ctx, registry, policy)
    res = runner.run_sync("go home")
    assert res.ok and res.summary == "Went home."


def test_budget_aborts_a_looping_model(mock_ctx, registry, cfg):
    cfg.agent.max_calls = 4
    _, runner = make(cfg, mock_ctx, registry, lambda turn, req: [fc("scan", f"c{turn}")])
    res = runner.run_sync("stare forever")
    assert not res.ok and "budget" in res.summary and len(res.steps) == 4


def test_new_function_calls_ignores_history():
    steps = [fc("scan", "old"), {"type": "function_result", "call_id": "old", "result": "{}"},
             {"type": "thought"}, fc("pick", "new", object_id="obj1")]
    assert [c["id"] for c in new_function_calls(steps)] == ["new"]


def test_rate_limit_is_a_task_failure_not_a_crash(mock_ctx, registry, cfg):
    class RateLimited(Exception):
        status_code = 429

    def policy(turn, req):
        raise RateLimited("Rate limit exceeded (limit: 20 requests per day on Free Tier)")

    model, runner = make(cfg, mock_ctx, registry, policy)
    res = runner.run_sync("put the red cup in the bowl")
    assert not res.ok and "request limit" in res.summary
    assert len(model.requests) == 1          # a daily quota is not retried


def test_cannot_claim_success_over_a_failed_action(mock_ctx, registry, cfg):
    # Eval trials 17/29 (2026-12-09): place said it failed, the model rescanned and claimed success.
    def policy(turn, req):
        if turn == 0:
            return [fc("pick", object_id="obj99")]
        if turn == 1:
            return [fc("scan")]
        if turn == 2:
            return [fc("finish", success=True, summary="Done!")]
        assert turn == 3
        pushback = result_of(req)
        assert not pushback["ok"] and "last pick failed" in pushback["message"]
        return [fc("finish", success=True, summary="Done, really.")]

    _, runner = make(cfg, mock_ctx, registry, policy)
    res = runner.run_sync("pick up the thing")
    assert not res.ok and "not sure it worked" in res.summary


def test_a_retried_action_clears_the_failure(mock_ctx, registry, cfg):
    ids = {}

    def policy(turn, req):
        if turn == 0:
            return [fc("pick", object_id="obj99")]
        if turn == 1:
            return [fc("scan")]
        if turn == 2:
            ids.update({o["label"]: o["id"] for o in result_of(req)["data"]["objects"]})
            return [fc("pick", object_id=ids["red cup"])]
        assert result_of(req)["ok"]
        return [fc("finish", success=True, summary="Holding the red cup.")]

    _, runner = make(cfg, mock_ctx, registry, policy)
    res = runner.run_sync("pick up the red cup")
    assert res.ok and res.summary == "Holding the red cup."
