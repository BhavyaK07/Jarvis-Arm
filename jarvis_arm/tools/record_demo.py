"""Record sim runs for the portfolio's interactive replay.

Runs each command through the REAL stack in MuJoCo (agent -> skills -> controller
-> physics, exactly like the eval harness) and saves what a web player needs to
replay it faithfully:

    scene.json + scene.bin   every visible geom of the MuJoCo model (meshes simplified
                             by vertex clustering), in MuJoCo's own frames (z up)
    <slug>.json              the command, the skill calls with their sim times and
                             results, what the robot said, the judged outcome
    <slug>.bin               every body's pose at --fps (int16: 0.1 mm, quaternion/32767)
    <slug>-view-<n>.jpg      the wrist-camera frames the perception used, with the
                             detections listed in the json
    <slug>-still.jpg         a render from the overview camera mid-task (for a thumbnail)

    .venv/bin/python -m jarvis_arm.tools.record_demo --out ../bhavya-website/public/sim/jarvis-arm
    .venv/bin/python -m jarvis_arm.tools.record_demo --agent gemini --only green-in-bowl --takes 3

Each command keeps the first take the simulator's ground truth judges a success
(--takes attempts). The replay is a recording of what the system did, not a new
simulation; the site says so.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

from ..config import SimObjectCfg, load_config

log = logging.getLogger(__name__)

# One fixed showcase scene: the blocks and the cup sit where the eval says the arm is reliable.
SCENE = [
    SimObjectCfg(label="blue bowl", shape="cylinder", size=[0.055, 0.02], pos=(0.27, -0.10),
                 rgba=(0.10, 0.30, 0.85, 1), mass=0.08),
    SimObjectCfg(label="green block", shape="box", size=[0.015, 0.015, 0.015], pos=(0.18, 0.08),
                 yaw_deg=5, rgba=(0.15, 0.70, 0.20, 1), mass=0.02),
    SimObjectCfg(label="yellow block", shape="box", size=[0.015, 0.015, 0.015], pos=(0.17, -0.12),
                 yaw_deg=-35, rgba=(0.95, 0.80, 0.10, 1), mass=0.02),
    SimObjectCfg(label="red cup", shape="cylinder", size=[0.025, 0.04], pos=(0.22, 0.0),
                 rgba=(0.85, 0.12, 0.10, 1), mass=0.04),
]

# slug, button label, instruction, Task fields for the judge
COMMANDS = [
    ("green-in-bowl", "Put the green block in the bowl", "put the green block in the blue bowl",
     dict(kind="place_in", obj="green block")),
    ("yellow-left", "Move the yellow block to the left", "put the yellow block on the left",
     dict(kind="place_at", obj="yellow block", location="left")),
    ("stack", "Stack the green block on the yellow one", "put the green block on the yellow block",
     dict(kind="stack", obj="green block", onto="yellow block")),
    ("give-cup", "Hand me the red cup", "give me the red cup",
     dict(kind="give", obj="red cup")),
]

POS_SCALE = 10000.0            # int16 positions in units of 0.1 mm (+-3.2 m)
QUAT_SCALE = 32767.0
VISIBLE_GROUPS = (0, 1, 2)     # MuJoCo's viewer shows these by default; group 3 = collision meshes
TAIL_S = 1.5                   # keep recording this long after the task ends
MAX_FACES_PER_MESH = 6000


# ------------------------------------------------------------------ scene export
def simplify(verts: np.ndarray, faces: np.ndarray, max_faces: int = MAX_FACES_PER_MESH):
    """Vertex-clustering decimation: snap vertices to a grid, merge, drop collapsed
    triangles. Coarse but dependency-free; plenty for a small web view."""
    if len(faces) <= max_faces:
        return verts, faces
    diag = float(np.linalg.norm(verts.max(0) - verts.min(0))) or 1.0
    cell = diag / 400
    while True:
        keys = np.floor((verts - verts.min(0)) / cell).astype(np.int64)
        _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        nv = np.zeros((counts.size, 3))
        np.add.at(nv, inv, verts)
        nv /= counts[:, None]
        nf = inv[faces]
        nf = nf[(nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])]
        if len(nf) <= max_faces:
            used, remap = np.unique(nf, return_inverse=True)
            return nv[used], remap.reshape(-1, 3)
        cell *= 1.25


def wrist_camera(model) -> dict:
    """The wrist camera as MuJoCo defines it (looks along its -z, image-up = +y, like three.js),
    so the web player can draw a live robot's-eye view from the same spot."""
    from ..drivers.sim import WRIST_CAM
    c = model.cam(WRIST_CAM)
    return {"body": int(c.bodyid[0]), "pos": np.round(c.pos, 5).tolist(), "quat": np.round(c.quat, 5).tolist(),
            "fovy": float(c.fovy[0]), "aspect": 4 / 3}


def export_scene(model, out: Path) -> dict:
    import mujoco
    geoms, mesh_index, chunks, offset = [], {}, [], 0
    type_names = {mujoco.mjtGeom.mjGEOM_PLANE: "plane", mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
                  mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule", mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
                  mujoco.mjtGeom.mjGEOM_BOX: "box", mujoco.mjtGeom.mjGEOM_MESH: "mesh"}
    meshes = []
    for g in range(model.ngeom):
        t = int(model.geom_type[g])
        if model.geom_group[g] not in VISIBLE_GROUPS or t not in type_names:
            continue
        mat = int(model.geom_matid[g])
        rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g]
        if rgba[3] <= 0:
            continue
        entry = {"body": int(model.geom_bodyid[g]), "type": type_names[t],
                 "size": np.round(model.geom_size[g], 5).tolist(),
                 "pos": np.round(model.geom_pos[g], 5).tolist(),
                 "quat": np.round(model.geom_quat[g], 5).tolist(),
                 "rgba": np.round(rgba, 3).tolist()}
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[g])
            if mid not in mesh_index:
                va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
                fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
                v, f = simplify(model.mesh_vert[va:va + vn].astype(float), model.mesh_face[fa:fa + fn])
                v32, f32 = v.astype("<f4").tobytes(), f.astype("<u4").tobytes()
                mesh_index[mid] = len(meshes)
                meshes.append({"name": model.mesh(mid).name, "vertOffset": offset, "vertCount": len(v),
                               "faceOffset": offset + len(v32), "faceCount": len(f)})
                chunks += [v32, f32]
                offset += len(v32) + len(f32)
            entry["mesh"] = mesh_index[mid]
        geoms.append(entry)
    (out / "scene.bin").write_bytes(b"".join(chunks))
    scene = {"bodies": [model.body(i).name for i in range(model.nbody)], "geoms": geoms, "meshes": meshes,
             "up": "z", "units": "m", "camera": wrist_camera(model)}
    (out / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    return scene


# ------------------------------------------------------------------ one recorded run
def record(slug: str, label: str, instruction: str, task_fields: dict, cfg, out: Path, *,
           agent: str, gemini_vision: bool, fps: float) -> dict:
    import cv2
    import mujoco
    from ..arm.controller import ArmController
    from ..drivers.sim import OVERVIEW_CAM, SimCamera, SimGrounder, SimServoBus, SimToF, SimWorld
    from ..eval.harness import _agent, _states
    from ..eval.tasks import Task, held_now, judge
    from ..executive.task_runner import TaskRunner
    from ..skills import SkillContext, build_registry
    from ..world.scene import Scene as SceneMemory

    for old in out.glob(f"{slug}-view-*.jpg"):      # frames from an earlier take
        old.unlink()
    world = SimWorld(cfg)
    model, data = world.model, world.data
    frames: list[bytes] = []
    qpos_log: list[np.ndarray] = []
    period = 1.0 / fps
    next_t = [0.0]

    def snapshot(_dt: float) -> None:          # runs under world.lock, every physics step
        if data.time + 1e-9 < next_t[0]:
            return
        next_t[0] += period
        pose = np.concatenate([data.xpos, data.xquat], axis=1)        # (nbody, 7)
        q = np.empty_like(pose)
        q[:, :3] = np.clip(np.round(pose[:, :3] * POS_SCALE), -32767, 32767)
        q[:, 3:] = np.round(pose[:, 3:] * QUAT_SCALE)
        frames.append(q.astype("<i2").tobytes())
        qpos_log.append(data.qpos.copy())
    world.add_prestep(snapshot)

    events: list[dict] = []
    views: list[dict] = []
    now = lambda: round(float(data.time), 3)  # noqa: E731

    bus = SimServoBus(world, cfg)
    cam = SimCamera(world)
    world.start()
    ctl = ArmController(bus, cfg)
    ctl.start()
    cam.start()
    grounder = SimGrounder(world)
    if gemini_vision:
        from ..perception.grounding import GeminiGrounder
        grounder = GeminiGrounder(cfg.grounding, os.getenv("GEMINI_API_KEY"), log_dir=Path(cfg.logging.dir) / "grounding")
    real_ground = grounder.ground

    def ground(image, query, boxes=False):
        dets = real_ground(image, query, boxes)
        n = len(views)
        name = f"{slug}-view-{n}.jpg"
        cv2.imwrite(str(out / name), np.asarray(image), [cv2.IMWRITE_JPEG_QUALITY, 82])   # frames are BGR already
        h, w = np.asarray(image).shape[:2]
        views.append({"t": now(), "image": name, "query": query, "width": w, "height": h,
                      "detections": [{"label": d.label, "u": round(d.point_px[0], 1), "v": round(d.point_px[1], 1)}
                                     for d in dets]})
        events.append({"t": now(), "kind": "view", "view": n, "query": query, "found": len(dets)})
        return dets
    grounder.ground = ground

    memory = SceneMemory()
    ctx = SkillContext(cfg=cfg, controller=ctl, camera=cam, tof=SimToF(world), grounder=grounder, scene=memory,
                       say=lambda text: events.append({"t": now(), "kind": "say", "text": text}),
                       ask_user=lambda *a, **k: None, pixel_to_table=world.pixel_to_table)
    registry = build_registry()
    real_call = registry.call

    active = {"skill": None}

    def call(c, name, args):
        start = now()
        active["skill"] = name
        try:
            res = real_call(c, name, args)
        finally:
            active["skill"] = None
        events.append({"t": start, "end": now(), "kind": "skill", "skill": name,
                       "args": {k: v for k, v in (args or {}).items() if v is not None},
                       "ok": res.ok, "message": res.message})
        return res
    registry.call = call
    runner = TaskRunner(_agent(cfg, agent, memory, cam), registry, ctx, cfg.agent, cfg.logging.dir,
                        answer_timeout_s=5.0)

    task = Task(instruction=instruction, **task_fields)
    time.sleep(0.5)
    before = _states(world)
    handover = None
    done = threading.Event()

    def user():
        nonlocal handover
        while not done.is_set():
            if runner.awaiting_answer and active["skill"] == "handover":
                grasp, _ = ctl.tool_pose("grasp")
                snap = _states(world)
                handover = {"held": held_now(task, cfg, snap, grasp)}
                events.append({"t": now(), "kind": "user", "text": "got it"})
                time.sleep(0.5)
                runner.provide_answer("got it")
                while runner.awaiting_answer and not done.is_set():
                    time.sleep(0.05)
            time.sleep(0.05)
    threading.Thread(target=user, daemon=True).start()

    events.append({"t": now(), "kind": "command", "text": instruction})
    res = runner.run_sync(instruction)
    done.set()
    end_t = now()
    time.sleep(TAIL_S)
    after = _states(world)
    grasp, _ = ctl.tool_pose("grasp")
    truth = judge(task, cfg, before, after, grasp, ctl.joint_positions()["gripper"], handover)
    events.append({"t": end_t, "kind": "result", "ok": res.ok, "text": res.summary})
    for stop in (ctl.shutdown, cam.stop, world.stop):
        try:
            stop()
        except Exception:  # noqa: BLE001
            pass

    # thumbnail: overview camera at the moment the arm first holds something
    pick_end = next((e["end"] for e in events if e.get("skill") == "pick" and e["ok"]), end_t / 2)
    k = min(len(qpos_log) - 1, int((pick_end + 0.8) * fps))
    still = f"{slug}-still.jpg"
    try:
        data.qpos[:] = qpos_log[k]
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, 800, 1280) as r:
            r.update_scene(data, camera=OVERVIEW_CAM)
            cv2.imwrite(str(out / still), cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    except Exception as e:  # noqa: BLE001 - a missing thumbnail is not worth failing the take
        log.warning("no still: %s", e)
        still = None

    (out / f"{slug}.bin").write_bytes(b"".join(frames))
    meta = {"slug": slug, "label": label, "command": instruction, "agent": agent,
            "perception": "gemini-robotics-er" if gemini_vision else "sim-ground-truth",
            "fingers": cfg.gripper.fingers, "fps": fps, "frames": len(frames), "bodies": model.nbody,
            "posScale": POS_SCALE, "quatScale": QUAT_SCALE, "duration": round(len(frames) / fps, 2),
            "claimed_ok": res.ok, "ok": truth.ok, "truth": truth.reason, "summary": res.summary,
            "events": sorted(events, key=lambda e: e["t"]), "views": views, "still": still}
    (out / f"{slug}.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("logs/demo"))
    ap.add_argument("--agent", choices=("scripted", "gemini"), default="scripted")
    ap.add_argument("--gemini-vision", action="store_true", help="real Gemini Robotics-ER detections on the sim camera")
    ap.add_argument("--fingers", choices=("stock", "finray"), default="stock",
                    help="stock by default: the sim draws the Fin-Ray fins as bare spring chains")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--takes", type=int, default=3, help="attempts per command until one succeeds")
    ap.add_argument("--only", nargs="+", help="command slugs to record")
    ap.add_argument("--clean", action="store_true",
                    help="only keep takes where every skill call succeeded (no retries)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if a.agent == "gemini" or a.gemini_vision:
        from dotenv import load_dotenv
        load_dotenv(".env")

    import mujoco  # noqa: F401
    from ..drivers.sim import build_model
    base = load_config()
    base.mode = "sim"
    base.gripper.fingers = a.fingers
    base.sim.objects = SCENE
    base.logging.dir = str(a.out / "logs")
    a.out.mkdir(parents=True, exist_ok=True)
    scene = export_scene(build_model(base), a.out)
    size = (a.out / "scene.bin").stat().st_size
    print(f"scene: {len(scene['geoms'])} geoms, {len(scene['meshes'])} meshes, {size / 1e6:.2f} MB")

    index = []
    for slug, label, instruction, fields in COMMANDS:
        if a.only and slug not in a.only:
            continue
        meta = None
        for take in range(1, a.takes + 1):
            meta = record(slug, label, instruction, fields, base.model_copy(deep=True), a.out,
                          agent=a.agent, gemini_vision=a.gemini_vision, fps=a.fps)
            print(f"{slug} take {take}: {'OK ' if meta['ok'] else 'FAIL'} {meta['truth']}; robot said "
                  f"{'done' if meta['claimed_ok'] else 'failed'}, "
                  f"{sum(e['kind'] == 'skill' and not e['ok'] for e in meta['events'])} failed steps "
                  f"({meta['duration']} s, {sum(e['kind'] == 'skill' for e in meta['events'])} skill calls)")
            failed = sum(e["kind"] == "skill" and not e["ok"] for e in meta["events"])
            if meta["ok"] and meta["claimed_ok"] and not (a.clean and failed):
                break
        index.append({"slug": slug, "label": label, "command": instruction,
                      "ok": bool(meta["ok"] and meta["claimed_ok"])})
    old = json.loads((a.out / "index.json").read_text()) if (a.out / "index.json").exists() else {"runs": []}
    keep = {r["slug"]: r for r in old.get("runs", [])}
    keep.update({r["slug"]: r for r in index})
    order = [c[0] for c in COMMANDS]
    (a.out / "index.json").write_text(json.dumps(
        {"scene": "scene.json", "runs": sorted(keep.values(), key=lambda r: order.index(r["slug"]))}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
