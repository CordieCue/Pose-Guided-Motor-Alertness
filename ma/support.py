"""Sitting SUPPORTED / UNSUPPORTED.

geometry (default)  keypoint rule from sitting_support/approaches/geometry (features.py + run.py), copied here
                    because that research code pulls in MOVEMENT.  tools/selftest.py checks both give the same
                    scores on the labelled clips.  11/12 labelled clips right (only miss: no pose at all);
                    it CANNOT see a wall/tree behind an upright person (calls that UNSUPPORTED) - use the
                    LiDAR result (method external) when it is available.
    lean_back  = horizontal shoulder offset from the hips, toward the side opposite the legs, in torso lengths
    wrist_back = mean wrist offset behind the hips (same sign), torso lengths (hands planted = own support)
    frame score = sigmoid((lean_back - lean_t)/lean_s) * (1 - sigmoid((wrist_back - wrist_t)/wrist_s))
    window score = median frame score; SUPPORTED if > score_t
external            JSON file {"support": "supported"|"unsupported", ...} written by another node (LiDAR).
lidar               the 3D LiDAR rule run here on the live point clouds (ma/lidar_support.py; triage.py --lidar).
                    Undecided (person moving, unknown gap, no sitting person, no LiDAR data) -> lidar.fallback.
always_supported    always run the prompt test for sitting casualties."""
import json
import os
import time

import numpy as np

from .config import resolve

L_SH, R_SH, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN, L_WR, R_WR = 5, 6, 11, 12, 13, 14, 15, 16, 9, 10


def _mid(kp, ok, i, j):
    pts = [kp[k] for k in (i, j) if ok[k]]
    return np.mean(pts, axis=0) if pts else None


def features(kp, conf, box, kp_conf=0.3):
    """lean_back, wrist_back (NaN when not computable) - same maths as geometry/features.py."""
    f = dict(lean_back=np.nan, wrist_back=np.nan)
    if box is None or not np.all(np.isfinite(box)):
        return f
    ok = (conf >= kp_conf) & np.all(np.isfinite(kp), axis=1)
    sh, hip = _mid(kp, ok, L_SH, R_SH), _mid(kp, ok, L_HIP, R_HIP)
    if sh is None or hip is None:
        return f
    t = sh - hip
    L = np.linalg.norm(t)
    if L < 1:
        return f
    kn, an = _mid(kp, ok, L_KN, R_KN), _mid(kp, ok, L_AN, R_AN)
    if (kn if kn is not None else an) is None:
        return f
    far = an if an is not None else kn
    sx = np.sign((far - hip)[0])
    if sx != 0:
        f["lean_back"] = float(-sx * t[0] / L)
        wr = [kp[k] for k in (L_WR, R_WR) if ok[k]]
        if wr:
            f["wrist_back"] = float(-sx * (np.mean(wr, axis=0) - hip)[0] / L)
    return f


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def frame_score(f, c):
    if not np.isfinite(f["lean_back"]):
        return np.nan
    s = _sig((f["lean_back"] - c["lean_t"]) / c["lean_s"])
    if np.isfinite(f["wrist_back"]):
        s *= 1.0 - _sig((f["wrist_back"] - c["wrist_t"]) / c["wrist_s"])
    return float(s)


def geometry(track, c, kp_conf=0.3):
    feats = [features(track["keypoints"][t], track["confidences"][t], track["boxes"][t], kp_conf)
             for t in range(len(track["boxes"]))]
    sc = np.array([frame_score(f, c) for f in feats])
    ok = np.isfinite(sc)
    if not ok.any():
        return dict(support="unknown", score=None, frames_used=0, frame_scores=sc.tolist())
    s = float(np.median(sc[ok]))
    lb = [f["lean_back"] for f in feats if np.isfinite(f["lean_back"])]
    wb = [f["wrist_back"] for f in feats if np.isfinite(f["wrist_back"])]
    return dict(support="supported" if s > c["score_t"] else "unsupported", score=round(s, 3),
                frames_used=int(ok.sum()), median_lean_back=round(float(np.median(lb)), 3) if lb else None,
                median_wrist_back=round(float(np.median(wb)), 3) if wb else None, frame_scores=sc.tolist())


def decide(track, c, kp_conf=0.3, lidar=None):
    """-> result dict with 'support' in supported / unsupported and 'decided_by'.
    lidar: the running LidarFeed (method lidar)."""
    res = dict(method=c["method"])
    if c["method"] == "always_supported":
        return dict(res, support="supported", decided_by="always_supported")
    if c["method"] == "lidar":
        lc = c["lidar"]
        if lidar is None:
            res["lidar"] = dict(decision="NO_DATA", reason="no LiDAR feed (start triage.py with --lidar)")
        else:
            res["lidar"] = lidar.check()
            d = res["lidar"]["decision"]
            if d in ("SUPPORTED", "UNSUPPORTED"):
                w = res["lidar"]["windows"][-1]
                gap = "no structure behind" if w.get("contact_median_m") is None else \
                    f"contact median {w['contact_median_m']} m"
                return dict(res, support=d.lower(), decided_by=f"lidar (window {w['window']}, {gap}, "
                                                               f"coverage {w.get('coverage')})")
        why = res["lidar"].get("reason") or "; ".join(f"{w['decision']}" + (f" ({w['reason']})" if w.get("reason") else "")
                                                      for w in res["lidar"].get("windows", [])) or "undecided"
        if lc["fallback"] != "geometry":
            return dict(res, support=lc["fallback"], decided_by=f"lidar undecided -> {lc['fallback']}: {why}")
        res["lidar_error"] = why
    if c["method"] == "external":
        f = resolve(c.get("external_file"))
        if f is not None and f.exists() and time.time() - os.path.getmtime(f) <= c["external_max_age_s"]:
            try:
                ext = json.loads(f.read_text())
                if ext.get("support") in ("supported", "unsupported"):
                    return dict(res, support=ext["support"], decided_by=f"external:{f}", external=ext)
                res["external_error"] = f"no valid 'support' in {f}"
            except Exception as e:                       # unreadable -> geometry
                res["external_error"] = f"{f}: {e}"
        else:
            res["external_error"] = f"{f} missing or older than {c['external_max_age_s']} s"
    g = geometry(track, c, kp_conf)
    res.update(g)
    if g["support"] == "unknown":
        res.update(support=c["unknown_as"], decided_by=f"geometry unknown -> {c['unknown_as']}")
    else:
        res["decided_by"] = "geometry"
    return res
