"""Evaluation harness: scenes, tasks, the ground-truth judge and the report.
The judge is what every success rate rests on, so it gets the most checks."""
import math

import numpy as np
import pytest

from jarvis_arm.config import load_config
from jarvis_arm.eval.report import normalize, summarise, wilson
from jarvis_arm.eval.scenes import EVAL_OBJECTS, JAW_ROOM_M, TARGET, footprint_r, in_view, sample_scene
from jarvis_arm.eval.tasks import BOWL_TOP, HALF_H, Task, judge, sample_task

UP = np.eye(3).tolist()
ON_SIDE = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_scenes_are_reproducible_and_valid(cfg):
    labels = ["red cup", "green block", "purple can", TARGET]
    assert sample_scene(cfg, 7, labels).to_dict() == sample_scene(cfg, 7, labels).to_dict()
    for seed in range(30):
        s = sample_scene(cfg, seed, labels, keep_clear=["center"])
        objs = s.objects
        for i, a in enumerate(objs):
            r = math.hypot(*a.pos)
            limit = 0.30 if a.label == TARGET else cfg.workspace.max_pick_radius_m
            assert r <= limit + 1e-9, (seed, a.label, r)
            assert in_view(cfg, [(*a.pos, 0.0), (*a.pos, 2 * a.half_height)])
            assert math.dist(a.pos, cfg.locations["center"]) > footprint_r(a)
            for b in objs[i + 1:]:
                assert math.dist(a.pos, b.pos) >= footprint_r(a) + footprint_r(b) + JAW_ROOM_M - 1e-9


def test_tasks_are_reproducible_and_mixed():
    assert sample_task(3).to_dict() == sample_task(3).to_dict()
    kinds = [sample_task(s).kind for s in range(200)]
    assert set(kinds) == {"place_in", "place_at", "give", "pick"}
    assert 0.3 < kinds.count("place_in") / 200 < 0.5
    t = sample_task(5, kinds=("place_in",))
    assert t.kind == "place_in" and TARGET in t.labels and t.obj != TARGET


def _state(**objs):
    return {k: {"pos": v[0], "R": v[1] if len(v) > 1 else UP} for k, v in objs.items()}


def test_judge_place_in_bowl(cfg):
    t = Task("place_in", "green block", "put the green block in the blue bowl", distractors=["red cup"])
    before = _state(**{"green block": [(0.18, 0.0, 0.015)], TARGET: [(0.25, -0.1, 0.02)], "red cup": [(0.2, 0.1, 0.04)]})
    in_bowl = (0.255, -0.095, BOWL_TOP + HALF_H["green block"])
    after = _state(**{"green block": [in_bowl], TARGET: [(0.25, -0.1, 0.02)], "red cup": [(0.2, 0.1, 0.04)]})
    j = judge(t, cfg, before, after, (0, 0, 0.3), 70, None)
    assert j.ok and j.disturbed == []
    beside = _state(**{"green block": [(0.25, -0.1 + 0.06, 0.015)], TARGET: [(0.25, -0.1, 0.02)],
                       "red cup": [(0.2, 0.1, 0.04)]})
    assert not judge(t, cfg, before, beside, (0, 0, 0.3), 70, None).ok
    knocked = _state(**{"green block": [in_bowl], TARGET: [(0.25, -0.1, 0.02)], "red cup": [(0.2, 0.1, 0.025), ON_SIDE]})
    j = judge(t, cfg, before, knocked, (0, 0, 0.3), 70, None)
    assert j.ok and j.disturbed == ["red cup"]            # success, but it knocked the cup over


def test_judge_tipped_cup_is_a_failure(cfg):
    t = Task("place_at", "red cup", "put the red cup on the center", location="center")
    loc = cfg.locations["center"]
    before = _state(**{"red cup": [(0.15, 0.05, 0.04)]})
    assert judge(t, cfg, before, _state(**{"red cup": [(*loc, 0.04)]}), (0, 0, 0.3), 70, None).ok
    tipped = _state(**{"red cup": [(*loc, 0.025), ON_SIDE]})
    assert "tipped" in judge(t, cfg, before, tipped, (0, 0, 0.3), 70, None).reason


def test_judge_give_and_pick(cfg):
    give = Task("give", "green block", "give me the green block")
    s = _state(**{"green block": [(0.2, 0.0, 0.015)]})
    assert not judge(give, cfg, s, s, (0, 0, 0.3), 70, None).ok                     # never offered
    assert not judge(give, cfg, s, s, (0, 0, 0.3), 70, {"held": False}).ok          # offered nothing
    assert not judge(give, cfg, s, s, (0, 0, 0.3), 5, {"held": True}).ok            # kept holding
    assert judge(give, cfg, s, s, (0, 0, 0.3), 70, {"held": True}).ok
    pick = Task("pick", "green block", "pick up the green block")
    lifted = _state(**{"green block": [(0.2, 0.0, 0.10)]})
    assert judge(pick, cfg, s, lifted, (0.2, 0.0, 0.10), 5, None).ok
    assert not judge(pick, cfg, s, s, (0.2, 0.0, 0.10), 5, None).ok


def test_wilson_interval():
    lo, hi = wilson(45, 50)
    assert 0.78 < lo < 0.80 and 0.95 < hi < 0.97
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0


def test_report_counts_false_successes():
    recs = [{"trial": 0, "ok": True, "claimed_ok": True, "task": {"kind": "pick", "obj": "red cup"}, "scene": {"objects": []}},
            {"trial": 1, "ok": False, "claimed_ok": True, "truth": "not in the bowl (10.3 cm from its centre)",
             "task": {"kind": "place_in", "obj": "red cup"}, "scene": {"objects": []}, "first_fail": None},
            {"trial": 2, "ok": False, "claimed_ok": False, "task": {"kind": "pick", "obj": "red cup"}, "scene": {"objects": []},
             "first_fail": {"skill": "pick", "msg": "pick failed: no reachable approach to the red cup at (0.15, -0.03)"}}]
    s = summarise(recs)
    assert s["passed"] == 1 and s["false_success"] == 1 and s["false_success_trials"] == [1]
    assert s["groups"]["task"]["pick"] == [1, 2]
    assert normalize("holding obj3 at (0.15, -0.03) 27 cm") == "holding objN at (x, y) # cm"


def test_every_eval_object_has_a_unique_colour_word():
    words = [o.label.split()[0] for o in EVAL_OBJECTS]
    assert len(words) == len(set(words))


@pytest.mark.slow
def test_one_trial_runs_end_to_end(tmp_path):
    pytest.importorskip("mujoco")
    from jarvis_arm.eval.harness import run_trial
    rec = run_trial(0, base_seed=0, fingers="finray", out_dir=str(tmp_path))
    assert "error" not in rec, rec.get("error")
    assert {"ok", "claimed_ok", "truth", "steps", "scene", "task"} <= rec.keys()
    assert rec["skill_calls"] > 0


def test_triangulate_two_views():
    from jarvis_arm.perception.triangulate import triangulate
    centre = np.array([0.2, 0.05, 0.045])
    cam1, cam2 = np.array([0.0, 0.0, 0.25]), np.array([0.25, -0.1, 0.15])
    ray = lambda cam: (tuple(cam), tuple(centre + 0.5 * (centre - cam)))     # noqa: E731
    c = triangulate(ray(cam1), ray(cam2))
    assert np.allclose(c.point, centre, atol=1e-6) and c.gap_m < 1e-6
    assert triangulate(ray(cam1), ray(cam1)) is None                     # same view: no depth
    moved = (tuple(cam2), tuple(centre + [0.03, 0, 0] + 0.5 * (centre + [0.03, 0, 0] - cam2)))
    assert triangulate(ray(cam1), moved) is None                         # object moved between looks
