# Pose-Guided Motor Alertness

A standalone version of the **motor alertness** branch of an upstream Gate-3 research pipeline. It processes a live camera or recorded video of one casualty, follows the rover's posture, verbal command, and motion decision path, and writes an auditable result: `NORMAL`, `ABNORMAL`, `ABSENT`, or `NOT_TESTABLE`.

This is a research pipeline, not a clinically validated diagnostic device. A label is meaningful only with the recorded decision path and capture conditions.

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
  -> ask the person to raise an arm (one attempt by default)
       arm raised and held ---------------------> NORMAL
       no response -> camera-compensated motion check
         movement -----------------------------> ABNORMAL
         no movement --------------------------> ABSENT
  -> insufficient usable evidence -------------> NOT_TESTABLE
```

The pose and decision code follows the upstream Gate-3 repository `time-optimised` commit `b8d37f5`, under `triage/motor/`. Posture and motion rules come from `triage/pose_eval/` in that same commit. The defaults in [config.yaml](config.yaml) follow that source: one prompt attempt, a 5.3-second response window, and parallel optical-flow baselines. The motor session also exposes `flow_begin`, `flow_posture`, `flow_round`, `flow_movement`, and `flow_decide` for coordination by the full rover pipeline. GPU precision, priority, and pose-worker options remain available as overrides. The local `dtc_g3_data` material was used only as test input and checkpoint reference; no dataset or model weights are published here.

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
| [ma/raisearm.py](ma/raisearm.py) | Default arm-raise response rule and self-check |
| [pose_eval/pose_eval/posture.py](pose_eval/pose_eval/posture.py) | Posture rule |
| [pose_eval/pose_eval/motion2.py](pose_eval/pose_eval/motion2.py) | Movement detector |
| [tests/test_smoke.py](tests/test_smoke.py) | Fast standalone and rover-default checks |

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
