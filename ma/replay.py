"""Replay a saved casualty folder through the decision tree with another configuration.

The saved frames (frames.avi of every step) are fed again in time order; YOLO / RTMW are NOT re-run - the saved
keypoints are handed back for each frame (unless rerun_models=True).  So posture / support / cross-arms / motion
thresholds, step times and the tree options can be changed and tested in seconds.  Limits: only frames that were
recorded exist (a session that stopped early at NORMAL has nothing after that), and the processing rate can only be
kept or lowered (every n-th recorded frame)."""
import json
from pathlib import Path

import cv2
import numpy as np

STEP_DIRS = ("01_posture", "03_prompt", "04_response", "05_motion")


def load_recording(cas_dir):
    """All recorded frames of a casualty folder in time order: list of (t, step, i, track dict, video path)."""
    cas_dir = Path(cas_dir)
    items = []
    for s in STEP_DIRS:
        f = cas_dir / s / "track.npz"
        if not f.exists():
            continue
        d = np.load(f)
        tr = {k: d[k] for k in d.files}
        for i in range(len(tr["t"])):
            items.append((float(tr["t"][i]), s, i, tr, cas_dir / s / "frames.avi"))
    items.sort(key=lambda x: x[0])
    return items


class ReplaySource:
    live = False

    def __init__(self, cas_dir, fps):
        self.path = str(cas_dir)
        self.items = load_recording(cas_dir)
        if not self.items:
            raise FileNotFoundError(f"no track.npz in {cas_dir}")
        rec_fps = float(self.items[0][3]["fps"])
        self.step = max(1, int(round(rec_fps / fps)))
        self.fps = rec_fps / self.step
        self.native_fps = rec_fps
        self.items = self.items[::self.step]
        self.k = 0
        self.ended = False
        self.caps = {}
        self.pos = {}
        self.no_video = set()
        self.current = None
        self.duration = None

    def _frame(self, step, i, video):
        if not video.exists():
            self.no_video.add(step)
            return None
        cap = self.caps.get(step)
        if cap is None:
            cap = self.caps[step] = cv2.VideoCapture(str(video))
            self.pos[step] = 0
        if self.pos[step] != i:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self.pos[step] = i
        ok, img = cap.read()
        self.pos[step] += 1
        return img if ok else None

    def read(self):
        while self.k < len(self.items):
            t, step, i, tr, video = self.items[self.k]
            self.k += 1
            img = self._frame(step, i, video)
            if img is None:                               # no raw video: blank frame (motion not replayable)
                h = 720
                img = np.zeros((h, 1280, 3), np.uint8)
            self.current = (step, i, tr)
            return t, img
        self.ended = True
        return None

    def set_fps(self, fps):
        return self.fps

    def now(self, t_last):
        return t_last

    def close(self):
        for c in self.caps.values():
            c.release()


class ReplayPose:
    """Stands in for PoseTracker: returns the saved target of the frame the source just handed out."""

    def __init__(self, src):
        self.src = src
        self.weights = "replay (saved keypoints)"
        self.device = "-"
        self.lock = type("L", (), {"lost_frames": 0, "hold_frames": 0})()

    def reset(self, fps):
        pass

    def __call__(self, frame):
        step, i, tr = self.src.current
        box = tr["boxes"][i]
        ok = np.isfinite(box[0])
        rb = tr["raw_boxes"][i] if "raw_boxes" in tr else box
        return dict(box=box.astype(float) if ok else None, raw_box=rb.astype(float) if ok else None,
                    kps=tr["keypoints"][i].astype(float), conf=tr["confidences"][i].astype(float),
                    track_id=int(tr["track_ids"][i]), n_people=int(tr["n_people"][i]), ms=0.0)


class ReplayHands:
    def __init__(self, src):
        self.src = src
        self.missing = 0

    def __call__(self, frame, box):
        step, i, tr = self.src.current
        if "hands" not in tr or not np.isfinite(tr["hands"][i]).any() and not (tr["rtmw_conf"][i] > 0).any():
            self.missing += 1
            return dict(kps=np.full((17, 2), np.nan), conf=np.zeros(17), hands=np.full((2, 21, 2), np.nan),
                        hand_conf=np.zeros((2, 21)), ms=0.0)
        return dict(kps=tr["rtmw_kps"][i], conf=tr["rtmw_conf"][i], hands=tr["hands"][i],
                    hand_conf=tr["hand_conf"][i], ms=0.0)


class ReplayModels:
    def __init__(self, src, with_hands=True):
        self.pose = ReplayPose(src)
        self.hands = ReplayHands(src) if with_hands else None


def original_decision(cas_dir):
    f = Path(cas_dir) / "decision.json"
    return json.loads(f.read_text()) if f.exists() else None


def prompt_time(cas_dir):
    """t of the first prompt in the original run (the replay gives the prompt at the same moment)."""
    f = Path(cas_dir) / "03_prompt" / "result.json"
    if not f.exists():
        return None
    a = json.loads(f.read_text()).get("attempts") or []
    return a[0]["t_cmd"] if a else None


def support_override(cas_dir):
    """The --support answer the original run was given (None if the support rule decided)."""
    f = Path(cas_dir) / "02_support" / "result.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return r.get("support") if r.get("method") == "override" else None
