"""Entry point.

    python -m jarvis_arm --text --offline     # no mic, no keys, mock arm
    python -m jarvis_arm --text               # type, but real Groq chat/TTS + Gemini agent
    python -m jarvis_arm --sim --text         # MuJoCo arm; --agent scripted for the offline planner
    python -m jarvis_arm                      # full voice (mock arm by default)
    python -m jarvis_arm --hardware           # real servo bus (after bring-up!)
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

from .arm.controller import ArmController
from .arm.safety import is_stop_command
from .brain.agent import GeminiAgent, ScriptedAgent, TaskAgent, TaskResult, encode_jpeg
from .brain.chat import GroqChat, OfflineChat
from .brain.tts import Speaker
from .brain.voice import MicInput, TextInput, VoiceInput
from .config import Config, load_config
from .drivers.mocks import LinearProjection, MockCamera, MockServoBus, MockToF, MockWorld
from .executive.task_runner import TaskRunner
from .perception.grounding import MockGrounder
from .skills import SkillContext, build_registry
from .world.scene import Scene

log = logging.getLogger("jarvis_arm")

_RESUME_RE = re.compile(r"^\s*(resume|unfreeze|carry on|you can move)\b", re.I)
_QUIT_RE = re.compile(r"^\s*(quit|exit|shut ?down)\s*$", re.I)


@dataclass
class App:
    cfg: Config
    controller: ArmController
    camera: object
    speaker: Speaker
    chat: GroqChat | OfflineChat
    runner: TaskRunner
    scene: Scene
    voice: VoiceInput | None = None
    sim: object | None = None          # SimWorld when cfg.mode == "sim"


def setup_logging(cfg: Config, verbose: bool) -> None:
    Path(cfg.logging.dir).mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(Path(cfg.logging.dir) / "jarvis.log", maxBytes=2_000_000, backupCount=3)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s"))
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    ch.setLevel(logging.DEBUG if verbose else logging.WARNING)
    root = logging.getLogger()
    root.setLevel(getattr(logging, cfg.logging.level.upper(), logging.INFO))
    root.handlers[:] = [fh, ch]


def build_agent(cfg: Config, choice: str, *, offline: bool, api_key: str | None,
                scene: Scene, camera) -> TaskAgent:
    """auto = Gemini when online with a key, else the offline scripted planner."""
    if choice == "scripted" or (choice == "auto" and (offline or not api_key)):
        if choice == "auto" and not offline:
            log.warning("GEMINI_API_KEY missing: using the offline scripted agent")
        return ScriptedAgent(list(cfg.locations))
    if offline:
        raise SystemExit("--agent gemini needs the network; drop --offline")

    def frame() -> bytes | None:
        f = camera.latest()
        return encode_jpeg(f.image, cfg.agent.frame_max_side_px) if f is not None else None

    return GeminiAgent(cfg.agent, api_key, scene=scene.summary, frame=frame,
                       locations=list(cfg.locations), log_dir=cfg.logging.dir)


def build_app(cfg: Config, *, text: bool, offline: bool, tts: bool = True,
              gemini_vision: bool = False, viewer: bool = False, agent_choice: str = "auto") -> App:
    """Construct and start everything. cfg.mode picks mock / sim / hardware drivers."""
    keys = {k: os.getenv(k) for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "ELEVENLABS_API_KEY")}
    keys["ELEVENLABS_API_KEY"] = keys["ELEVENLABS_API_KEY"] or os.getenv("ELEVENLAB_API_KEY")  # legacy name

    # ---- drivers
    sim_world = proj = world = None
    pixel_to_table = None
    if cfg.mode == "mock":
        sim_world = MockWorld()
        proj = LinearProjection(cfg.camera.width, cfg.camera.height)
        bus = MockServoBus([j.id for j in cfg.joints])
        camera = MockCamera(cfg.camera.width, cfg.camera.height)
        tof = MockToF(sim_world)
        grounder = MockGrounder(sim_world, proj)
        pixel_to_table = proj.to_table
    elif cfg.mode == "sim":
        from .drivers.sim import SimCamera, SimGrounder, SimServoBus, SimToF, SimWorld
        world = SimWorld(cfg)
        bus = SimServoBus(world, cfg)
        camera = SimCamera(world)
        tof = SimToF(world)
        grounder = SimGrounder(world)
        pixel_to_table = world.pixel_to_table      # exact camera pose from the sim
        if viewer:
            world.launch_viewer()
        world.start()
    else:
        from .drivers.camera import open_camera
        from .drivers.servo_bus import FeetechServoBus
        from .perception import camera_calib
        from .drivers.tof import VL53L1XToF
        from .perception.grounding import GeminiGrounder
        from .tools.joint_calib import CALIB_PATH, CalibrationError, apply_calibration
        # Uncalibrated, joint angle 0 is wherever the horn happened to sit: the arm
        # would drive to the wrong poses. Never move the real arm without it.
        try:
            have_cal = apply_calibration(cfg)
        except CalibrationError as e:
            raise SystemExit(f"Joint calibration not safe to drive with: {e}")
        if not have_cal:
            raise SystemExit(f"No joint calibration ({CALIB_PATH}). Run: "
                             f"python -m jarvis_arm.tools.joint_calib --port {cfg.servo_bus.port}")
        bus = FeetechServoBus(cfg.servo_bus.port, cfg.servo_bus.baudrate)
        camera = open_camera(cfg)
        t = cfg.tof
        tof = VL53L1XToF(t.i2c_bus, t.address, t.roi, t.timing_budget_ms, t.offset_mm)
        try:
            tof.start()
        except RuntimeError as e:
            # Picks then refuse ("ToF sees only the table"); everything else works.
            log.error("ToF unavailable, picking disabled: %s", e)
        cam_cal = camera_calib.load()
        if cam_cal is None or cam_cal.T_gripper_cam is None:
            # Without it every detection lands in the wrong place on the table.
            log.warning("camera not calibrated (%s): picks are disabled until "
                        "python -m jarvis_arm.tools.camera_calib is run", camera_calib.CALIB_PATH)
        else:
            from .arm.kinematics import ARM_JOINTS
            pixel_to_table = camera_calib.make_pixel_to_table(
                cam_cal, lambda: [controller.joint_positions()[n] for n in ARM_JOINTS],
                cfg.workspace.table_z_m, cfg.camera.width, cfg.camera.height)

    if gemini_vision or cfg.mode == "hardware":
        from .perception.grounding import GeminiGrounder
        grounder = GeminiGrounder(cfg.grounding, keys["GEMINI_API_KEY"],
                                  log_dir=Path(cfg.logging.dir) / "grounding")

    controller = ArmController(bus, cfg)
    controller.start()
    camera.start()

    # ---- brain
    speaker = Speaker(cfg.tts, keys["ELEVENLABS_API_KEY"], enabled=tts and not offline)
    if offline or not keys["GROQ_API_KEY"]:
        if not offline:
            log.warning("GROQ_API_KEY missing: using offline chat")
        chat: GroqChat | OfflineChat = OfflineChat()
    else:
        chat = GroqChat(cfg.chat, keys["GROQ_API_KEY"])

    scene = Scene()
    ctx = SkillContext(
        cfg=cfg, controller=controller, camera=camera, tof=tof, grounder=grounder,
        scene=scene, say=speaker.say, ask_user=lambda q: None,
        pixel_to_table=pixel_to_table,
        sim_world=sim_world,
    )
    agent = build_agent(cfg, agent_choice, offline=offline, api_key=keys["GEMINI_API_KEY"],
                        scene=scene, camera=camera)
    runner = TaskRunner(agent, build_registry(), ctx, cfg.agent, cfg.logging.dir)

    if text or cfg.voice.input == "text":
        voice: VoiceInput = TextInput()
    else:
        voice = MicInput(cfg.voice, keys["GROQ_API_KEY"] or "")
    return App(cfg, controller, camera, speaker, chat, runner, scene, voice, sim=world)


def handle_utterance(app: App, text: str) -> None:
    """One user utterance -> safety check -> chat -> maybe start a task."""
    # 1. Safety first, no LLM involved.
    if is_stop_command(text):
        app.runner.cancel("user said stop")
        app.controller.halt("voice stop")
        app.speaker.say("Stopped. Say resume when it's safe.")
        return
    if _RESUME_RE.match(text):
        app.controller.resume()
        app.speaker.say("Resuming. Motors are live.")
        return
    # 2. A running task asked a question: this utterance is the answer.
    if app.runner.awaiting_answer:
        app.runner.provide_answer(text)
        return
    # 3. Conversation.
    try:
        turn = app.chat.respond(text)
    except Exception as e:  # noqa: BLE001
        log.exception("chat failed")
        app.speaker.say("Give me a moment." if "429" in str(e) else "Something went wrong with my brain.")
        return
    if turn.reply:
        app.speaker.say(turn.reply)
    if turn.task:
        instruction = turn.task

        def done(res: TaskResult) -> None:
            app.speaker.say(app.chat.report(instruction, res))

        if not app.runner.start(instruction, done):
            app.speaker.say("I'm still busy with the last task. Say stop to cancel it.")


def run(app: App) -> None:
    timeout = app.cfg.voice.convo_timeout_s
    app.speaker.say("Jarvis online." + (" Say 'Hey Jarvis'." if app.voice.needs_wake_ack else ""))
    while True:
        app.voice.wait_for_wake()
        if app.voice.needs_wake_ack:
            app.speaker.say("Yeah?")
        last = time.monotonic()
        while True:
            # Stay awake while a task runs so "stop" doesn't need the wake word.
            if app.voice.needs_wake_ack and not app.runner.busy and time.monotonic() - last > timeout:
                app.speaker.say("Going to sleep.")
                break
            text = app.voice.listen()
            if not text:
                continue
            if _QUIT_RE.match(text):
                raise KeyboardInterrupt
            if app.voice.needs_wake_ack:
                print(f"you said: {text}", flush=True)
            handle_utterance(app, text)
            last = time.monotonic()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="jarvis", description="Voice-controlled SO-101 arm")
    p.add_argument("--config", help="path to config.yaml (default: packaged one)")
    p.add_argument("--text", action="store_true", help="type instead of using the microphone")
    p.add_argument("--offline", action="store_true", help="no cloud APIs: offline chat + scripted agent")
    p.add_argument("--hardware", action="store_true", help="use the real servo bus (overrides mode)")
    p.add_argument("--sim", action="store_true", help="MuJoCo SO-101 simulator (overrides mode)")
    p.add_argument("--viewer", action="store_true",
                   help="with --sim: live 3D window (macOS: start with `mjpython -m jarvis_arm ...`)")
    p.add_argument("--gemini-vision", action="store_true",
                   help="use Gemini Robotics-ER for grounding (default in hardware mode; sim/mock use ground truth)")
    p.add_argument("--agent", choices=["auto", "gemini", "scripted"], default="auto",
                   help="task planner: gemini (ER 2), scripted (offline rules); auto = gemini if a key is set")
    p.add_argument("--fingers", choices=["stock", "finray"], help="gripper fingers (default: config)")
    p.add_argument("--scene", type=int, metavar="N",
                   help="with --sim: lay the table out like eval trial N (python -m jarvis_arm.eval)")
    p.add_argument("--no-tts", action="store_true", help="print replies only")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    load_dotenv()
    cfg = load_config(a.config) if a.config else load_config()
    if a.hardware and a.sim:
        p.error("--hardware and --sim are mutually exclusive")
    if a.hardware:
        cfg.mode = "hardware"
    elif a.sim:
        cfg.mode = "sim"
    if a.fingers:
        cfg.gripper.fingers = a.fingers
    if a.scene is not None:
        if cfg.mode != "sim":
            p.error("--scene needs --sim")
        from .eval.harness import build_trial
        task, _scene, trial_cfg = build_trial(cfg, a.scene, 0, cfg.gripper.fingers)
        cfg.sim.objects = trial_cfg.sim.objects
        print(f"eval scene {a.scene}: {', '.join(o.label for o in cfg.sim.objects)}. "
              f"The eval asked: \"{task.instruction}\"")
    setup_logging(cfg, a.verbose)

    app = build_app(cfg, text=a.text, offline=a.offline, tts=not a.no_tts,
                    gemini_vision=a.gemini_vision, viewer=a.viewer, agent_choice=a.agent)
    try:
        run(app)
    except KeyboardInterrupt:
        print()
    finally:
        app.runner.cancel("shutdown")
        app.controller.shutdown()
        app.camera.stop()
        if app.sim is not None:
            app.sim.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
