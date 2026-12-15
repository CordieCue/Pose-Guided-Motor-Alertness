# Pose-Guided Motor Alertness

A standalone version of the **motor alertness** branch of an upstream Gate-3 research pipeline. It processes a live camera or recorded video of one casualty, follows the rover's posture, verbal command, and motion decision path, and writes an auditable result: `NORMAL`, `ABNORMAL`, `ABSENT`, or `NOT_TESTABLE`.

This is a research pipeline, not a clinically validated diagnostic device. A label is meaningful only with the recorded decision path and capture conditions.

| Sitting, raises a hand: **NORMAL** | Lying, moves but no raise: **ABNORMAL** | Lying still: **ABSENT** |
| :---: | :---: | :---: |
| ![Sitting casualty raises a hand after the prompt; the box and skeleton follow the arm up](examples/01_NORMAL_sitting_raises_hand/preview.gif) | ![Lying casualty does not raise a hand but moves, so the movement check returns ABNORMAL](examples/04_ABNORMAL_lying_moves_without_raising/preview.gif) | ![Lying casualty stays still through the prompt; the movement check finds no motion](examples/06_ABSENT_lying_still/preview.gif) |

*Real rover footage replayed with the current rule; faces are blurred. All six examples are in [Examples](#examples).*

## What it does

```text
camera or video
  -> YOLO11m-pose + ByteTrack -> lock onto nearest person
  -> posture vote (standing / sitting / lying)
       standing -------------------------------> NORMAL
       sitting -> support check
         unsupported --------------------------> NORMAL
         supported or unknown -> prompt
       lying -------------------> prompt
  -> ask the person to raise their hands (one attempt by default)
       a hand moved up to shoulder height, held -> NORMAL
       no response -> camera-compensated motion check
         movement -----------------------------> ABNORMAL
         no movement --------------------------> ABSENT
  -> insufficient usable evidence -------------> NOT_TESTABLE
```

The pose and decision code follows the upstream Gate-3 repository `time-optimised` commit `b8d37f5`, under `triage/motor/`. Posture and motion rules come from `triage/pose_eval/` in that same commit. The defaults in [config.yaml](config.yaml) follow that source: one prompt attempt, a 5.3-second response window, and parallel optical-flow baselines. The motor session also exposes `flow_begin`, `flow_posture`, `flow_round`, `flow_movement`, and `flow_decide` for coordination by the full rover pipeline. GPU precision, priority, and pose-worker options remain available as overrides. The prompted test is the `hand_move` rule (`ma/handmove.py`), added upstream on 2026-11-10 in commit `f98ae8c` of the same branch; the older arm-angle rule stays selectable as `prompt.test: raise_arm`. Local test recordings were used only as test input and checkpoint reference; no dataset or model weights are published here.

## Data flow

[![Data flow of one motor-alertness assessment: inputs, tracking, the five-step decision tree, the four verdicts and the saved evidence](docs/motor-flow.svg)](docs/motor-flow.svg)

### The hand_move rule

The prompt asks the casualty to raise their hands. `ma/handmove.py` then compares each wrist with the casualty's own shoulder, so small camera or body shifts cancel out:

- **Baseline:** the median wrist-to-shoulder position over the 2 s before the prompt, and a body scale = max(shoulder width, torso length).
- **Obeyed:** a wrist moves **up at least 0.45 x body** from its baseline **and** ends **no more than 0.30 x body below its shoulder** (at, near or above the shoulder), held for **1.0 s**. One hand is enough.
- **Not counted:** a hand that moves earlier than 2.5 s before the prompt audio ends, because the person has not heard the instruction yet.
- **Not judged:** frames where the torso has moved more than 0.25 x body from the baseline (sat up, rolled over, camera moved). The movement check then decides.

Upstream laptop test runs measured real raises above +0.48 x body relative to the shoulder, while fidgeting, reaching forward or touching the face stayed at or below +0.16. The thresholds are in [config.yaml](config.yaml) under `hand_move`, and [tests/test_handmove.py](tests/test_handmove.py) checks raises, chest-height lifts, sideways moves, body shifts and raises during the prompt.

## Examples

Six casualties recorded by the rover's camera during field runs, replayed with `replay.py` and the current `hand_move` rule on their saved tracks, then rendered with `ma/render.py`. Faces are blurred. In every case the replayed verdict matched the verdict the rover gave live.

| | Example | Verdict | Decision path |
| --- | --- | --- | --- |
| 01 | [Sitting, raises a hand](examples/01_NORMAL_sitting_raises_hand/) | **NORMAL** | sitting > supported > hand_move OBEYED (hold complete 4.9 s after the prompt) |
| 02 | [Standing](examples/02_NORMAL_standing/) | **NORMAL** | standing: no prompt needed |
| 03 | [Standing, arms folded](examples/03_NORMAL_standing_arms_folded/) | **NORMAL** | standing: no prompt needed |
| 04 | [Lying, moves without raising](examples/04_ABNORMAL_lying_moves_without_raising/) | **ABNORMAL** | lying > hand_move NOT_OBEYED > movement seen |
| 05 | [Arms not judgeable, motion decides](examples/05_ABNORMAL_arms_not_judgeable_motion_decides/) | **ABNORMAL** | lying > hand_move NOT_ASSESSABLE > movement seen |
| 06 | [Lying still](examples/06_ABSENT_lying_still/) | **ABSENT** | lying > hand_move NOT_OBEYED > no movement |

| 02 · Standing | 03 · Standing, arms folded | 05 · Motion decides |
| :---: | :---: | :---: |
| ![Standing casualty: the posture vote gives standing, so NORMAL without a prompt](examples/02_NORMAL_standing/preview.gif) | ![Standing casualty with folded arms: NORMAL without a prompt](examples/03_NORMAL_standing_arms_folded/preview.gif) | ![Casualty whose arms are not visible enough for the hand rule; movement decides ABNORMAL](examples/05_ABNORMAL_arms_not_judgeable_motion_decides/preview.gif) |

Each example folder has:

| File | Contents |
| --- | --- |
| `annotated_session.mp4` | All steps in order: green box and skeleton of the locked casualty, the hand state and motion score per frame (top), the verdict and path (bottom) |
| `input_posture.mp4`, `input_response.mp4` | The raw camera frames of each step (faces blurred) |
| `decision.json` | Final verdict, decision path, flags and timings |
| `result_<step>.json` | Each step's own result, such as the posture vote, the hand_move numbers or the motion peak |
| `preview.gif` | The first 14 s of the annotated session, as shown above |

**What to look out for.** These are honest outputs, including their weak points:

- **05:** the posture vote says *lying*, but the casualty is sitting on the ground with legs out. The arms were too often out of view for the hand rule (`NOT_ASSESSABLE`), so the movement check decided. The verdict is still ABNORMAL, but through the fallback path.
- **04:** the movement that made it ABNORMAL is small (peak 2.23 at the left hip). It is above the measured noise threshold, but close to the ABSENT boundary.
- **06:** the skeleton on the lying casualty is loose around the head and shoulders. The movement check uses the tracked joints with camera motion removed, so it still finds no motion.
- **04, 05, 06:** the flag `video ended during the response window` means the saved recording stopped 0.2–0.3 s before the response deadline. The verdict was already clear.

To reproduce a replay on your own saved run:

```bash
python replay.py runs/<casualty-folder> --render     # prints old -> new verdict; annotated videos in runs/replays/
```

## Technology stack

| Part | Implementation |
| --- | --- |
| Language | Python 3.10 or 3.11 |
| Person detection and tracking | Ultralytics YOLO11m-pose, ByteTrack, PyTorch |
| Posture and arm response | NumPy keypoint rules with a time-based hold |
| Movement | OpenCV DIS optical flow and camera compensation |
| Configuration and outputs | PyYAML, JSON, CSV, saved step video and track arrays |
| Optional inputs | ROS 2 LiDAR for sitting support; RTMW/ONNX Runtime for the `cross_arms` prompt |

Dependency versions used for the core pipeline are in [requirements.txt](requirements.txt). ROS 2 and RTMW are optional and are not required by the default `raise_arm` workflow.

## Setup

1. Install a PyTorch build compatible with your CPU, CUDA, or Jetson environment. On a PC, follow the [official PyTorch installer](https://pytorch.org/get-started/locally/). Jetson users should use the NVIDIA JetPack-compatible build.
2. Create an environment and install the core dependencies:

   ```bash
   python3 -m venv .venv
   . .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Obtain the `yolo11m-pose.pt` checkpoint from the model provider and put it at `pose_eval/weights/yolo11m-pose.pt`. The default in [config.yaml](config.yaml) points there. You can instead provide an absolute checkpoint path with `--set pose.weights=/path/to/model.pt`. Checkpoints are excluded from Git.

The default prompt WAV is included in [assets](assets). File-mode runs log the prompt timing but do not play audio. A live camera run plays it through an available system player; check your speaker before field use.

## Run

```bash
# Assess one recorded video. Results go to runs/.
python run.py /path/to/casualty.mp4

# Use a known command time or external sitting-support answer.
python run.py /path/to/casualty.mp4 --prompt-at 6.5 --support supported

# Run once with a live camera; --repeat keeps the models loaded for more casualties.
python run.py --camera 0 --id C07
python run.py --camera 0 --repeat

# Change one setting without editing the YAML.
python run.py /path/to/casualty.mp4 --set prompt.attempts=2 --out runs/experiment
```

Use `python run.py --help` for camera, render, and configuration options. When enabled, `pose.half` and `pose.high_priority` apply only on CUDA. The default `support.method: always_supported` sends sitting casualties to the prompt test; configure `external`, `geometry`, or `lidar` if you have the corresponding support input. `cross_arms` requires the additional RTMW ONNX checkpoint and compatible `rtmlib` / ONNX Runtime installation.

## Results and review

Each assessment creates `runs/<casualty>__<timestamp>/` with `decision.json`, `config_used.yaml`, a log, and the relevant step folders (`01_posture`, `02_support`, `03_prompt`, `04_response`, `05_motion`). `runs/summary.csv` has one row per casualty. The saved paths, flags, and step outputs help explain how the final label was reached. `--render` adds annotated videos for inspection; `python render.py runs/<casualty-folder>` renders a saved run later. `python replay.py runs/<casualty-folder>` re-evaluates saved evidence with changed settings.

Video length must cover the posture window, prompt audio, response window, and a possible second attempt. An early-ended video can produce `NOT_TESTABLE`. Frame rate and camera movement also affect the motion test; inspect the flags before interpreting the label.

## Project layout

| Path | Purpose |
| --- | --- |
| [run.py](run.py) | CLI for live camera and recorded video assessment |
| [config.yaml](config.yaml) | Time-optimised source defaults and rule thresholds |
| [ma/pipeline.py](ma/pipeline.py) | Sequential decision engine and evidence capture |
| [ma/pose.py](ma/pose.py) | YOLO pose, ByteTrack, nearest-person lock, optional worker |
| [ma/handmove.py](ma/handmove.py) | Default `hand_move` response rule (hand up to shoulder height, held) |
| [ma/raisearm.py](ma/raisearm.py) | Older arm-angle rule (`prompt.test: raise_arm`) and self-check |
| [pose_eval/pose_eval/posture.py](pose_eval/pose_eval/posture.py) | Posture rule |
| [pose_eval/pose_eval/motion2.py](pose_eval/pose_eval/motion2.py) | Movement detector |
| [tests/test_smoke.py](tests/test_smoke.py) | Fast standalone and rover-default checks |
| [tests/test_handmove.py](tests/test_handmove.py) | The hand_move rule on synthetic keypoints, including false-positive cases |
| [examples/](examples/) | Six replayed casualties with annotated videos and decisions |
| [docs/motor-flow.svg](docs/motor-flow.svg) | The data-flow diagram above |

## Development and testing

Run the fast checks after a change:

```bash
python -m unittest discover -s tests -v
python ma/raisearm.py
python run.py --help
```

For an integration check, run a recorded clip with the real pose checkpoint and inspect `decision.json`, the step files, and `runs/summary.csv`. A model-free check cannot establish detection quality or clinical accuracy. Keep private clips, checkpoints, and generated runs out of Git; the [.gitignore](.gitignore) covers the default paths.

Changes to a threshold should include a clip or fixture that demonstrates the intended decision and a check for false positives. Keep rule changes in the appropriate module and document changed defaults in `config.yaml`.

## Origin and license

Extracted from an upstream Gate-3 research pipeline, using its main motor decision path and related pose evaluation rules. The upstream repository does not include a license file; no license is claimed for this extracted code. Obtain permission from the rights holders before redistributing or reusing it beyond applicable rights.
