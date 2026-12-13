"""Slight-motion detector for the target person (streaming, one frame at a time).

Why not keypoint positions: pose keypoints jitter by several pixels on a still body.  Instead we measure
how the *pixels* under each keypoint move, with dense optical flow, and only trust motion that is

  1. relative to the scene: camera motion between the two frames is estimated from background corners
     (outside the person box) and removed by warping both frames into one stabilised crop;
  2. above the background: the median residual flow of the ring around the person is subtracted;
  3. measured at several time baselines k (1, 10, 30 frames): a twitch shows up between neighbouring
     frames, a slow limb drift only accumulates into something measurable over ~0.3-1 s;
  4. consistent: for k > 1 the displacement is min(|flow t-k -> t|, |sum of the k one-frame flows|), which
     removes one-off optical-flow mismatches (seen on still mannequins) but keeps real slow motion;
  5. at least 2 frames out of 3 above the threshold.

Thresholds are in pixels (flow noise is a pixel quantity), set from still mannequin clips, see
research/README.md.  Small/far people are therefore less sensitive in body-length terms - physically
unavoidable.

    det = SlightMotionDetector(fps)
    for frame, box, kps, kconf in ...:
        r = det.update(frame, box, kps, kconf)   # r.moving, r.score (>1 = moving), r.joint, r.k
    det.summary()                                # per-clip: moving, score, moving_time_s, peak joint/time
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]

# px thresholds per baseline = 1.2 x the worst of 14 still mannequin clips (DIS-medium, frames at 1280 px,
# rule 'kpc:1' in research/score_lab.py).  strides: compute baseline k only every n-th frame - (1, 3, 5)
# halves the cost with the same verdicts on the 4 clips checked; (1, 1, 1) is what the lab evaluated.
# cam_gate: frames are not judged while the camera moves more than this many px/frame (None = off).
DEFAULTS = dict(ks=(1, 10, 30), strides=(1, 3, 5), thr_px={1: 0.17, 10: 0.95, 30: 1.3},
                kp_conf=0.3, margin=0.3, max_side=1280, settle=3, cam_gate=1.0, need=2, window=3, flow="dis_medium")


@dataclass
class FrameResult:
    moving: bool = False
    score: float = 0.0          # max over k of displacement / threshold   (> 1 = moving)
    joint: str = ""
    k: int = 0
    judged: bool = False        # False = not assessed (target missing/just re-acquired, or camera moving)


class _Flow:
    def __init__(self, name):
        self.name = name
        if name.startswith("raft"):
            import torch
            from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.net = raft_small(weights=Raft_Small_Weights.DEFAULT).eval().to(self.dev)
        else:
            self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def __call__(self, a, b):
        if self.name.startswith("raft"):
            t = self.torch
            with t.inference_mode():
                x = t.from_numpy(np.stack([a, b])).to(self.dev).float().div(127.5).sub(1)[:, None].expand(-1, 3, -1, -1)
                return self.net(x[:1], x[1:], num_flow_updates=12)[-1][0].permute(1, 2, 0).cpu().numpy()
        return self.dis.calc(a, b, None)


def camera_affine(g0, g1, box):
    """2x3 similarity g0 -> g1 from background corners; identity if it fails."""
    h, w = g0.shape
    mask = np.full((h, w), 255, np.uint8)
    if box is not None:
        x1, y1, x2, y2 = box
        mx, my = 0.2 * (x2 - x1), 0.2 * (y2 - y1)
        mask[max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)] = 0
    pts = cv2.goodFeaturesToTrack(g0, 600, 0.01, 7, mask=mask)
    if pts is None or len(pts) < 15:
        return np.eye(2, 3)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, winSize=(21, 21), maxLevel=3)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, nxt, None, winSize=(21, 21), maxLevel=3)
    good = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((back - pts)[:, 0], axis=1) < 0.5)
    if good.sum() < 15:
        return np.eye(2, 3)
    m, inl = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    return m if m is not None and inl.sum() >= 12 else np.eye(2, 3)


def keypoint_flow(g0, g1, box, kp, kc, flow, body_len, margin=0.3, kp_conf=0.3, cam=None):
    """((17, 2) residual px motion at each keypoint between g0 (earlier) and g1 (current), NaN = unseen;
    90th percentile of the background ring's residual |flow| in px)."""
    x1, y1, x2, y2 = box
    cw, ch = (x2 - x1) * (1 + 2 * margin), (y2 - y1) * (1 + 2 * margin)
    W, H = max(64, int(round(cw / 8)) * 8), max(64, int(round(ch / 8)) * 8)
    ox, oy = (x1 + x2) / 2 - W / 2, (y1 + y2) / 2 - H / 2
    a1 = np.array([[1.0, 0, -ox], [0, 1.0, -oy]])
    m = camera_affine(g0, g1, box) if cam is None else cam
    a0 = np.hstack([m[:, :2], (m[:, 2] - [ox, oy])[:, None]])
    c1 = cv2.warpAffine(g1, a1, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c0 = cv2.warpAffine(g0, a0, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    one = np.ones_like(g1)
    valid = (cv2.warpAffine(one, a1, (W, H)) > 0) & (cv2.warpAffine(one, a0, (W, H)) > 0)
    f = flow(c0, c1)
    bx1, by1, bx2, by2 = x1 - ox, y1 - oy, x2 - ox, y2 - oy
    ex, ey = 0.15 * (bx2 - bx1), 0.15 * (by2 - by1)
    ring = valid.copy()
    ring[max(0, int(by1 - ey)):int(by2 + ey), max(0, int(bx1 - ex)):int(bx2 + ex)] = False
    out = np.full((17, 2), np.nan)
    if ring.sum() < 50:
        return out, np.nan
    bg = np.median(f[ring], 0)
    ring_q90 = float(np.percentile(np.linalg.norm(f[ring], axis=1), 90))
    r = max(2, int(round(0.02 * body_len)))
    k = kp - [ox, oy]
    for j in np.where((kc >= kp_conf) & np.all(np.isfinite(kp), 1))[0]:
        x, y = int(k[j, 0]), int(k[j, 1])
        if r <= x < W - r and r <= y < H - r and valid[y, x]:
            out[j] = np.median(f[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 2), 0) - bg
    return out, ring_q90


class SlightMotionDetector:
    def __init__(self, fps, params=None):
        self.p = p = {**DEFAULTS, **(params or {})}
        self.fps = fps
        self.flow = _Flow(p["flow"])
        self.kmax = max(p["ks"])
        self.frames = deque(maxlen=self.kmax + 1)       # (gray, box) at working scale
        self.d1 = deque(maxlen=self.kmax)               # one-frame residual flow per keypoint (17, 2)
        self.run = 0                                    # consecutive frames with the target
        self.hist = {k: deque(maxlen=p["window"]) for k in p["ks"]}
        self.t = 0
        self.body = deque(maxlen=int(5 * fps))
        self.cam = deque(maxlen=self.kmax)              # camera motion px/frame (corner displacement)
        self.log = []                                   # per frame: (moving, score, joint, k, judged)

    def update(self, frame, box, kps, kconf):
        p = self.p
        s = min(1.0, p["max_side"] / max(frame.shape[:2])) if p["max_side"] else 1.0
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if s < 1:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ok = box is not None and np.all(np.isfinite(box))
        res = FrameResult()
        m1 = None
        if self.frames:
            m1 = camera_affine(self.frames[-1][0], g, np.asarray(box, float) * s if ok else None)
            h, w = g.shape
            c = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
            self.cam.append(float(np.linalg.norm(c @ m1[:, :2].T + m1[:, 2] - c, axis=1).max() / s))
        if not ok:
            self.run = 0
            self.frames.append((g, None))
            self.d1.append(np.full((17, 2), np.nan))
            self._finish(res)
            return res
        box = np.asarray(box, float) * s
        kps = np.asarray(kps, float) * s
        self.body.append(max(box[2] - box[0], box[3] - box[1]))
        bl = float(np.median(self.body))
        self.run += 1
        self.frames.append((g, box))
        best = (0.0, "", 0)
        judged = False
        for k, stride in zip(p["ks"], p["strides"]):
            cam_moving = p["cam_gate"] is not None and len(self.cam) >= k and max(list(self.cam)[-k:]) > p["cam_gate"]
            if self.run <= k + p["settle"] or len(self.frames) <= k or self.t % stride or cam_moving:
                if k == 1:
                    self.d1.append(np.full((17, 2), np.nan))
                continue
            judged = True
            g0 = self.frames[-1 - k][0]
            d, rq = keypoint_flow(g0, g, box, kps, kconf, self.flow, bl, p["margin"], p["kp_conf"],
                                  cam=m1 if k == 1 else None)
            d, rq = d / s, rq / s
            if k == 1:
                self.d1.append(d)
                mag = np.linalg.norm(d, axis=1)
            else:
                acc = np.nansum(np.stack(list(self.d1)[-k:]), 0) if len(self.d1) >= k else np.full((17, 2), np.nan)
                mag = np.fmin(np.linalg.norm(d, axis=1), np.linalg.norm(acc, axis=1))
            mag = np.where(np.isfinite(mag), mag - (rq if np.isfinite(rq) else 0.0), -np.inf)
            j = int(np.argmax(mag))
            self.hist[k].append(mag[j] / p["thr_px"][k])
            h = sorted(self.hist[k], reverse=True)
            sc = h[p["need"] - 1] if len(h) >= p["need"] else 0.0
            if sc > best[0]:
                best = (float(sc), JOINTS[j], k)
        res.score, res.joint, res.k = best
        res.moving = res.score > 1.0
        res.judged = judged
        self._finish(res)
        return res

    def _finish(self, res):
        self.log.append((res.moving, res.score, res.joint, res.k, getattr(res, "judged", False)))
        self.t += 1

    def summary(self):
        if not self.log:
            return dict(moving=None, score=0.0, moving_time_s=0.0, judged_frac=0.0)
        sc = np.array([x[1] for x in self.log])
        i = int(sc.argmax())
        mov = np.array([x[0] for x in self.log])
        judged = np.array([x[4] for x in self.log])
        return dict(moving=bool(mov.any()) if judged.any() else None, score=round(float(sc[i]), 2),
                    judged_frac=round(float(judged.mean()), 2),
                    moving_time_s=round(float(mov.sum() / self.fps), 2),
                    peak_t=round(i / self.fps, 2), peak_joint=self.log[i][2], peak_k=self.log[i][3])
