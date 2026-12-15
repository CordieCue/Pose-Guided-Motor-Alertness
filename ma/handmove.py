"""Prompted hand test: did a hand go UP, above its shoulder, from where it was just before the prompt?

Replaces the arm-angle rule (ma/raisearm.py, still selectable with prompt.test raise_arm).
  baseline  median of (wrist - shoulder) per arm over the last baseline_s seconds before the prompt
  scale     max(shoulder width, torso length) before the prompt
  mode raise (default, 2026-11-10):  a hand counts as moved only when BOTH
              up     the wrist went up (image up) >= move x scale from its baseline, and
              above  the wrist is at least above_shoulder x scale above its own shoulder (image up); -0.30 = a little
                     BELOW the shoulder, at it or above: ONE hand or both hands there = obeyed (the user 2026-11-10,
                     after test runs R1 R4 R5 R7: hands up with bent elbows / out to the sides / forward reach -0.22..+0.17;
                     chest height (-0.4) and lower is not obeyed)
            (both_above_shoulder: the same for BOTH hands together; only matters if above_shoulder is set higher)
            (laptop C920 test runs 2026-11-10: real raises above +0.48, fidgeting / arm forward / hand in front of the
            face / sitting up at most +0.16 above the shoulder, while their movement in any direction reached 0.54-0.81)
  mode any  (the 2026-11-09 rule): |(wrist - shoulder) - baseline| / scale >= move, any direction
  held      hold_s (config hand_move.hold_s), so one wrong keypoint cannot pass
  counted   only from obey_before_end_s seconds before the prompt audio ends: a hand moving earlier in the prompt
            is before the person has heard the instruction.  (The motion check still counts from the prompt start.)
"Up" is up in the picture: the camera must be upright (level).  Measuring the hand against its own shoulder cancels small
camera and body shifts.  A frame whose torso (shoulders, hips) has moved more than torso_tol x scale from the baseline
(camera cut or zoom, person rolled over or sat up) is UNKNOWN: the hand cannot be judged there and the motion check
decides.  An arm with no baseline cannot be judged.
States use the cross-arms names so the same hold / verdict code applies: BOTH, LEFT, RIGHT, NONE, UNKNOWN.
distance (pose_movement.csv hand_dist_*) = the upward movement in mode raise, the movement in any direction in mode any."""
from collections import deque

import numpy as np

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 9, 10, 11, 12
ARMS = (("left", L_SH, L_WR), ("right", R_SH, R_WR))
TORSO = (L_SH, R_SH, L_HIP, R_HIP)
DEFAULTS = dict(mode="raise", above_shoulder=-0.30, both_above_shoulder=-0.30, move=0.45, kp_conf=0.3, min_scale=30.0, baseline_s=2.0, min_baseline=3, torso_tol=0.25, obey_before_end_s=2.5, hold=1.0, gap=0.2,
                require="either", min_visible=0.3)


def measure(kp, conf, p):
    """Body scale and each arm's wrist-from-shoulder vector for one frame (None where not seen)."""
    ok = (conf >= p["kp_conf"]) & np.all(np.isfinite(kp), axis=1)
    sh = [kp[j] for j in (L_SH, R_SH) if ok[j]]
    hp = [kp[j] for j in (L_HIP, R_HIP) if ok[j]]
    sw = float(np.linalg.norm(kp[L_SH] - kp[R_SH])) if ok[L_SH] and ok[R_SH] else 0.0
    torso = float(np.linalg.norm(np.mean(sh, 0) - np.mean(hp, 0))) if sh and hp else 0.0
    arms = {n: (kp[w] - kp[s]) if ok[s] and ok[w] else None for n, s, w in ARMS}
    return max(sw, torso), arms, {j: kp[j].copy() for j in TORSO if ok[j]}


class HandMove:
    """feed() every frame; freeze() when the prompt starts; states before the freeze are never counted as moved."""

    def __init__(self, p):
        self.p = p
        self.buf = deque()
        self.base = None
        self.peak = {"left": 0.0, "right": 0.0}
        self.not_counted = []                            # (t_start, t_end) spans where a moved hand does not count

    def freeze(self):
        p = self.p
        scales = [f[1] for f in self.buf if f[1] >= p["min_scale"]]
        self.base = dict(scale=float(np.median(scales)) if len(scales) >= p["min_baseline"] else None)
        for n, _, _ in ARMS:
            v = [f[2][n] for f in self.buf if f[2][n] is not None]
            self.base[n] = np.median(v, axis=0) if len(v) >= p["min_baseline"] else None
        self.base["torso"] = {}
        for j in TORSO:
            v = [f[3][j] for f in self.buf if j in f[3]]
            if len(v) >= p["min_baseline"]:
                self.base["torso"][j] = np.median(v, axis=0)

    def not_counted_between(self, t0, t1):
        self.not_counted.append((float(t0), float(t1)))

    def feed(self, t, kp, conf):
        p = self.p
        s, arms, torso = measure(kp, conf, p)
        if self.base is None:
            self.buf.append((t, s, arms, torso))
            while self.buf and t - self.buf[0][0] > p["baseline_s"]:
                self.buf.popleft()
            return dict(state="NONE" if s >= p["min_scale"] else "UNKNOWN")
        b = self.base["scale"]
        if b is None or s < p["min_scale"]:
            return dict(state="UNKNOWN")
        shift = [float(np.linalg.norm(torso[j] - self.base["torso"][j])) / b for j in torso if j in self.base["torso"]]
        if not shift or float(np.median(shift)) > p["torso_tol"]:
            return dict(state="UNKNOWN")
        moved, seen, dist, above, half = {}, False, {}, {}, {}
        for n, _, _ in ARMS:
            if arms[n] is None or self.base[n] is None:
                moved[n] = False
                continue
            seen = True
            if p.get("mode", "raise") == "any":
                d = float(np.linalg.norm(arms[n] - self.base[n]) / b)
                moved[n] = d >= p["move"]
            else:                                        # raise: up from the baseline AND above the own shoulder
                d = float(self.base[n][1] - arms[n][1]) / b   # image y grows downward: up = baseline y - y
                above[n] = round(float(-arms[n][1]) / b, 3)
                moved[n] = d >= p["move"] and above[n] >= p["above_shoulder"]
                half[n] = d >= p["move"] and above[n] >= p["both_above_shoulder"]
            dist[n] = d
            self.peak[n] = max(self.peak[n], d)
        if not seen:
            return dict(state="UNKNOWN")
        if half.get("left") and half.get("right"):        # both hands up, at least at shoulder height
            moved["left"] = moved["right"] = True
        if any(a <= t < b for a, b in self.not_counted):
            return dict(state="NONE", distance=dist, above=above)
        return dict(state="BOTH" if moved["left"] and moved["right"] else "LEFT" if moved["left"] else
                    "RIGHT" if moved["right"] else "NONE", distance=dist, above=above)

    def summary(self):
        b = self.base or {}
        return dict(mode=self.p.get("mode", "raise"), above_shoulder=self.p.get("above_shoulder"),
                    both_above_shoulder=self.p.get("both_above_shoulder"),
                    peak_distance={k: round(v, 3) for k, v in self.peak.items()}, move_threshold=self.p["move"],
                    not_counted=[[round(a, 3), round(b, 3)] for a, b in self.not_counted],
                    baseline_arms=[n for n, _, _ in ARMS if b.get(n) is not None])
