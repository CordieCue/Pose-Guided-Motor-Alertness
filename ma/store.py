"""Per-casualty output folder.  Every step that runs gets its own sub-folder:

runs/<casualty>__<YYYYmmdd_HHMMSS>/
  decision.json          final result, the path through the decision tree, flags, timings, speeds
  config_used.yaml       the exact configuration of this run (replay.py can re-run with a changed copy)
  log.txt
  01_posture/            frames.avi (processed frames), track.npz, result.json, annotated.mp4
  02_support/            result.json, support.jpg                          (sitting only)
  03_prompt/             result.json (audio, play times, attempts)  [+ frames/track while waiting, --prompt-at]
  04_response/           frames.avi, track.npz, result.json, annotated.mp4  (prompt start -> response deadline)
  05_motion/             frames.avi, track.npz, result.json, annotated.mp4  (after the response window)
  session.mp4            all annotated steps one after the other

track.npz keys (T = frames of that step): t, frame_no, keypoints (T,17,2), confidences (T,17), boxes (T,4),
raw_boxes, track_ids, n_people, pose_ms; when RTMW ran: rtmw_kps, rtmw_conf, hands (T,2,21,2), hand_conf,
hands_ms; cross-arms state per source: state_<source>; motion: motion_moving, motion_score, motion_judged,
motion_joint, motion_k."""
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path, obj):
    Path(path).write_text(json.dumps(_clean(obj), indent=2) + "\n")


class StepRecorder:
    def __init__(self, folder, fps, raw_video=True):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.raw_video = raw_video
        self.writer = None
        self.rec = None                                       # teleops: its .mp4 in the run folder (run_store.py)
        self.wq = None                                        # frames.avi is written by a thread (teleops 2026-10-18:
        self.rows = []                                        #   ~40 ms / frame on the NX, off the inference loop)

    def _write(self):
        while True:
            frame = self.wq.get()
            if frame is None:
                return
            self.writer.write(frame)

    def add(self, t, frame_no, frame, pose, hands=None, states=None, motion=None):
        if self.raw_video:
            if self.writer is None:
                import cv2
                import queue
                import threading
                h, w = frame.shape[:2]
                self.writer = cv2.VideoWriter(str(self.folder / "frames.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                              self.fps, (w, h))
                self.wq = queue.Queue()
                self.wth = threading.Thread(target=self._write, name="frames-avi", daemon=True)
                self.wth.start()
                try:                                          # the number is taken at the step's start
                    import run_store
                    cas = next((q.name for q in self.folder.parents if q.name.startswith("casualty_")),
                               self.folder.parent.parent.name)    # (<casualty>/raw/motor/<step> since 2026-10-21)
                    self.rec = run_store.reserve("mp4", f"motor_{self.folder.name}", "motor (YOLO11m-pose)", cas)
                except ImportError:                           # the motor package on its own
                    self.rec = None
            self.wq.put(frame)
        self.rows.append(dict(t=t, frame_no=frame_no, pose=pose, hands=hands, states=states or {}, motion=motion))

    def __len__(self):
        return len(self.rows)

    def track(self, a=0, b=None):
        """The recorded frames as a track dict (posture / support / cross-arms read keypoints, confidences, boxes)."""
        rows = self.rows[a:b]
        nan4 = np.full(4, np.nan)
        return dict(keypoints=np.array([r["pose"]["kps"] for r in rows]).reshape(-1, 17, 2),
                    confidences=np.array([r["pose"]["conf"] for r in rows]).reshape(-1, 17),
                    boxes=np.array([r["pose"]["box"] if r["pose"]["box"] is not None else nan4
                                    for r in rows]).reshape(-1, 4))

    def close(self):
        if self.writer is not None:
            self.wq.put(None)
            self.wth.join()
            self.writer.release()
            self.writer = None
            if self.rec:                                      # frames.avi -> <run>/NN_..._motor_<step>.mp4 (thread)
                import run_store
                run_store.convert(self.folder / "frames.avi", self.rec)
        if getattr(self, "closed", False) or not self.rows:
            return
        self.closed = True
        R = self.rows
        for r in R:                                           # threaded motion: rows are Futures until done
            if r["motion"] is not None and hasattr(r["motion"], "result"):
                r["motion"] = None if r["motion"].cancelled() else r["motion"].result()
        nan4 = np.full(4, np.nan)
        d = dict(self.track())
        d.update(t=np.array([r["t"] for r in R]), frame_no=np.array([r["frame_no"] for r in R]),
                 raw_boxes=np.array([r["pose"]["raw_box"] if r["pose"]["raw_box"] is not None else nan4 for r in R]),
                 track_ids=np.array([r["pose"]["track_id"] for r in R]),
                 n_people=np.array([r["pose"]["n_people"] for r in R]),
                 pose_ms=np.array([r["pose"]["ms"] for r in R]), fps=self.fps)
        if any(r["hands"] is not None for r in R):
            H = [r["hands"] for r in R]
            d.update(rtmw_kps=np.array([h["kps"] if h else np.full((17, 2), np.nan) for h in H]),
                     rtmw_conf=np.array([h["conf"] if h else np.zeros(17) for h in H]),
                     hands=np.array([h["hands"] if h else np.full((2, 21, 2), np.nan) for h in H]),
                     hand_conf=np.array([h["hand_conf"] if h else np.zeros((2, 21)) for h in H]),
                     hands_ms=np.array([h["ms"] if h else np.nan for h in H]))
        names = sorted({n for r in R for n in r["states"]})
        for n in names:
            d[f"state_{n}"] = np.array([r["states"].get(n) or "" for r in R])
        if any(r["motion"] is not None for r in R):
            M = [r["motion"] or (False, 0.0, False, "", 0) for r in R]
            d.update(motion_moving=np.array([m[0] for m in M]), motion_score=np.array([m[1] for m in M]),
                     motion_judged=np.array([m[2] for m in M]), motion_joint=np.array([m[3] for m in M]),
                     motion_k=np.array([m[4] for m in M]))
        np.savez_compressed(self.folder / "track.npz", **d)

    def result(self, obj):
        write_json(self.folder / "result.json", obj)


class Casualty:
    def __init__(self, root, casualty_id, exact_dir=None):
        cid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(casualty_id)) or "casualty"
        self.id = cid
        if exact_dir is not None:
            self.dir = Path(exact_dir)
            self.dir.mkdir(parents=True, exist_ok=True)
        else:
            self.dir = Path(root) / f"{cid}__{datetime.now():%Y%m%d_%H%M%S}"
            n = 2
            while self.dir.exists():
                self.dir = Path(root) / f"{cid}__{datetime.now():%Y%m%d_%H%M%S}_{n}"
                n += 1
            self.dir.mkdir(parents=True)
        self._log = open(self.dir / "log.txt", "a")
        self.t0 = time.time()

    def log(self, msg, echo=True):
        line = f"[{time.time() - self.t0:7.2f}s] {msg}"
        self._log.write(line + "\n")
        self._log.flush()
        if echo:
            print(f"  {self.id}: {msg}", flush=True)

    def step(self, name, fps, raw_video=True):
        return StepRecorder(self.dir / name, fps, raw_video)

    def close(self):
        self._log.close()
