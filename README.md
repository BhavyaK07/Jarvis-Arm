# Jarvis-Arm

A voice-controlled robotic arm that understands plain-English tasks. Say *"Hey Jarvis, give me
the red cup"* and the arm finds the cup with its wrist camera, plans a safe grasp, picks it up,
and hands it to you. It checks every step and retries or replans when one fails.

It runs on a 6-DoF **SO-101** arm (Feetech STS3215 servos) driven by a Raspberry Pi 4, with a
USB wrist camera, a VL53L1X time-of-flight sensor in the gripper palm, a microphone and a
speaker. The same code also runs on a **MuJoCo** simulation of the arm. That is where most of
the manipulation logic was developed and is still evaluated.

<p align="center">
  <img src="docs/images/sim_handover.gif" width="560" alt="MuJoCo simulation: the arm picks up the red cup and holds it out to hand it over">
  <br><em>"Give me the red cup" in the MuJoCo simulation, running the same agent, skills and controller as the real arm.</em>
</p>

<p align="center">
  <img src="docs/images/real/wave.jpg" height="360" alt="The real Jarvis arm raised with its Fin-Ray gripper open, mid-wave">
  <img src="docs/images/real/arm.jpg" height="360" alt="The assembled Jarvis arm reaching forward with its Fin-Ray gripper">
  <br><em>The real arm. Left: waving hello (<code>python -m jarvis_arm.tools.wave</code>). Right: reaching forward.</em>
</p>

## How it works

<p align="center">
  <img src="docs/images/sim_handover_steps.png" width="100%" alt="Four stages of a handover: scan, close-up look, grasp and lift, hand over">
</p>

1. **Listen.** A wake word ("Hey Jarvis") starts recording. Voice activity detection finds the
   end of the sentence, and Whisper (via Groq) turns it into text. Any sentence containing
   "stop" halts the arm immediately, without going through a language model.
2. **Understand.** A chat model with a "Jarvis" personality answers small talk. For anything
   physical it calls a single `do_task(instruction)` tool.
3. **Plan.** A task agent (Gemini Robotics-ER, or an offline rule-based planner) breaks the task
   into skills, **one step at a time**: `scan`, `find`, `pick`, `place`, `handover`, `move_to`,
   `home`, `open/close_gripper`, `say`, `ask_user`. Every call is checked against a schema.
   Every skill returns a structured result (e.g. `pick failed: ToF shows no object in gripper`)
   that the agent reads before choosing the next step.
4. **See.** Open-vocabulary grounding: the wrist camera frame goes to Gemini Robotics-ER with
   a query like "red cup", and the points it returns are projected onto the table plane through
   the calibrated camera. A scene memory keeps track of every object's position, size and status.
5. **Act.** Kinematics, grasp planning and safety checks turn the skill into joint motions,
   which a single controller thread sends to the servos.

<p align="center">
  <img src="docs/images/sim_wrist_camera.png" width="480" alt="Wrist camera view with labelled object detections">
  <br><em>What the robot sees during a scan: the wrist camera frame with each object located by name.</em>
</p>

The language models **never output joint angles or coordinates**. They choose from validated
skills, and the skills are responsible for doing the motion safely.

## Features

**Perception**
- Open-vocabulary object grounding with Gemini Robotics-ER. Works for any object you can name;
  there is no fixed class list.
- Pixel-to-table projection using camera intrinsics and hand-eye calibration, plus
  multi-view triangulation to estimate object height.
- Scene memory with object ids, aliases, positions, sizes, last-seen times and status.
- The palm ToF sensor measures object height before a grasp and confirms the object is
  still held after it.

**Manipulation**
- Forward kinematics for the SO-101, checked against MuJoCo, and a numerical inverse
  kinematics solver that **refuses** unreachable targets instead of quietly moving somewhere
  else.
- Grasp planning:
  - a safe first look from above, then a close-up re-look before committing;
  - tilted approaches when straight-down ones can't reach;
  - a wrist roll chosen so the moving jaw's sweep doesn't hit neighbouring objects;
  - guarded approaches that stop on contact.
- Hold checks after lifting, from the jaw angle and the ToF reading. Placement re-aims
  iteratively, stacking is supported, and handovers release only when you say "got it" or tug.
- Supports both the stock SO-101 jaw and a soft **Fin-Ray** gripper. The Fin-Ray has a custom
  camera + ToF bracket designed in CadQuery (`cad/`).

**Safety**
- A single bus-owner thread talks to the servos. Every other part of the code submits
  commands to it, so there are no serial-port races and `halt()` works from any thread.
- Halting holds the current position with torque on, so the arm doesn't go limp and drop.
- Watchdogs for sustained overload, overheating and stalls, with filtering for the corrupted
  telemetry packets that real STS3215 buses produce.
- Joint limits are enforced: commands outside a limit are rejected, never clamped.

**Agent and voice**
- Gemini Robotics-ER task agent with a `finish` tool. It cannot declare success right after a
  failed step.
- An offline rule-based agent for testing without API keys.
- The text-to-speech chain falls back through ElevenLabs → Piper → espeak → macOS `say` → print.

**Simulation and evaluation**
- A MuJoCo backend with a physics servo bus, a rendered wrist camera and a ToF ray sensor. It
  runs the *exact* controller and skill code used on the real arm.
- Three interchangeable backends (`mock`, `sim`, `hardware`) behind the same interfaces.
- An evaluation harness:
  - seeded random scenes with blocks, cups, cans and a bowl;
  - task types: put X in the bowl, put X at a spot, stack, hand over, pick up;
  - success judged from the simulator's ground truth, never from what the robot claims;
  - Wilson confidence intervals and grouped failure reasons.

  On the standard 50-task benchmark (Fin-Ray gripper), the rule-based agent completes 36/50
  tasks and the Gemini agent 35/50, both with no false success reports.
- A recorder that exports runs for a browser replay of the simulation.

**Hardware bring-up tools** (`python -m jarvis_arm.tools.<name>`)
- `joint_calib`: records each joint's zero, direction and range, and can recalibrate a single
  joint (`--only wrist_roll`).
- `arm_test`: the first powered moves, step by step, with FK-predicted motion to confirm
  against.
- `bus_check`, `camera_calib`, `tof_test`, `ground_demo`, `ik_demo`, `sim_view`,
  `record_demo`.
- `tools/servo_setup.cpp`: a small C++ utility for scanning the bus and setting servo IDs.

## Architecture

```
mic ─► brain/voice (wake word, VAD, Whisper) ─► "stop"? ──yes──► controller.halt()  (no LLM)
                                                   │no
                                                   ▼
                     brain/chat (Groq, Jarvis persona) ── do_task(instruction) ──►
executive/task_runner (background thread; call budget, per-step retry cap, cancel, logs/tasks.jsonl)
          │  call(skill, args)  (schema-validated)
          ▼
skills/  scan · find · pick · place · handover · move_to · home · open/close_gripper · say · ask_user
          │
          ├─ perception/  grounding (Gemini Robotics-ER), calibration (pixel → table), triangulation
          ├─ world/scene  objects: id, label, x, y, size, confidence, last_seen, status
          └─ arm/controller  ← single bus-owner thread, torque-hold halt, load/temp/stall watchdogs
                 ├─ arm/kinematics  FK + IK for the SO-101
                 └─ drivers/  servo_bus (Feetech STS3215) · camera · tof (VL53L1X) · sim (MuJoCo) · mocks
```

| Folder | What's in it |
|---|---|
| `jarvis_arm/brain/` | voice front end, chat model, task agents, text-to-speech |
| `jarvis_arm/executive/` | task runner: budgets, retries, cancellation, logging |
| `jarvis_arm/skills/` | the validated skills the agent can call |
| `jarvis_arm/perception/` | grounding, camera calibration, projection, triangulation |
| `jarvis_arm/arm/` | controller, kinematics, safety, gripper models |
| `jarvis_arm/drivers/` | real hardware, MuJoCo and mock backends |
| `jarvis_arm/eval/` | simulation evaluation harness and reports |
| `jarvis_arm/tools/` | calibration, bring-up and demo scripts |
| `cad/` | CadQuery source for the camera/ToF bracket and electronics tray |
| `notes/` | design notes: kinematics, manipulation, simulation, agent |
| `tests/` | pytest suite (mocks and MuJoCo physics) |

## Hardware

<p align="center">
  <img src="docs/images/real/side.jpg" width="560" alt="Side view of the SO-101 arm with servo wiring and black TPU Fin-Ray fingers">
  <br><em>Side view: SO-101 follower arm, STS3215 servos on a daisy-chained bus, TPU Fin-Ray fingers.</em>
</p>

| Part | Notes |
|---|---|
| SO-101 arm | 6 × Feetech STS3215 (12 V) servos, 3D-printed follower-arm parts |
| Controller | Raspberry Pi 4 (4 GB) + Waveshare serial bus servo adapter |
| Gripper | stock SO-101 jaw, or Fin-Ray soft fingers (TPU) |
| Wrist camera | 32 × 32 mm USB camera on a custom bracket |
| Distance sensor | VL53L1X time-of-flight in the gripper palm (I2C) |
| Audio | INMP441 I2S microphone, MAX98357A amplifier, 3 W speaker |
| Power | 12 V supply with an inline switch as the hardware e-stop |

## Quick start (no hardware or API keys needed)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
python -m jarvis_arm --text --offline        # mock arm, typed input, rule-based planner
pytest
```

Try: `what do you see`, `put the red cup in the bowl`, `pick up the green block`,
`stop`, `resume`, `go home`, `quit`.

## Simulator

```bash
pip install -e '.[sim]' && python -m jarvis_arm.tools.fetch_so101_model
python -m jarvis_arm --sim --text --offline         # whole robot on MuJoCo physics
python -m jarvis_arm --sim --text                   # + Gemini task agent ("clear the table")
python -m jarvis_arm.tools.sim_view                 # interactive 3D viewer with joint sliders
python -m jarvis_arm.eval run --trials 50 --workers 4   # simulation evaluation
```

## With cloud APIs and voice

```bash
pip install -e '.[voice,vision]'
cp .env.example .env                          # fill in GROQ / GEMINI / ELEVENLABS keys
brew install mpv                              # ElevenLabs playback (Pi: sudo apt install mpv)
python -m jarvis_arm --text                   # chat persona, typed input
python -m jarvis_arm                          # "Hey Jarvis" wake word + mic
```

Grounding on your own photos (needs `.[vision]` and `GEMINI_API_KEY`):

```bash
python -m jarvis_arm.tools.ground_demo photos/ -q "red cup" -q "bowl"   # annotated copies -> logs/grounding_demo/
```

## On the real arm

```bash
pip install -e '.[hw]'
python -m jarvis_arm.tools.joint_calib          # record each joint's zero, direction and range
python -m jarvis_arm.tools.arm_test             # first powered moves, one step at a time
python -m jarvis_arm                            # full system
```

## Config

`jarvis_arm/config.yaml` holds the joint map (IDs, offsets, directions, limits), named poses,
table locations, workspace limits, model names and servo watchdog thresholds. Per-arm
calibration is stored in `calib/`. API keys live only in `.env`.

## Credits

- SO-101 arm and MuJoCo model: [TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
- Fin-Ray finger and jaw bases: XLeRobot
- Object grounding and the task agent: Gemini Robotics-ER

The original Arduino/YOLO version of this project is archived in `legacy/` and under the git
tag `v0-arduino`.
