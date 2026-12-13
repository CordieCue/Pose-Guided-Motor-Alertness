"""Lying / sitting / standing from COCO-17 keypoints with geometric rules.

Per frame (image coordinates, y down):
  phi    torso angle from vertical, degrees: mid-hip -> mid-shoulder.  0 upright, 90 horizontal,
         >90 shoulders below hips (head toward the camera).
  S      (ankle_y - hip_y) / box height.  ~0.40-0.45 standing (head-to-feet box), small when sitting.
  theta  knee angle hip-knee-ankle, degrees.  ~180 straight leg, ~90 seated.
  aspect box width / height.
  knee_rise  (shoulder_y - knee_y) / box height: > 0 when the knees are HIGHER in the image than the shoulders.

Rules, in order: lying    phi > lying_phi; aspect > lying_aspect only when the torso is not visible.
                          A long-sit (upright torso, legs out) has a wide box but phi ~0-30, so the
                          torso angle decides whenever it is known.
                 standing S > stand_s, max knee angle > stand_knee and aspect < stand_aspect
                 sitting  S < sit_s and min knee angle < sit_knee ('S+knee'),
                          S < long_sit_s with straight legs ('long_sit'),
                          anything else with legs visible ('fallback': kneeling, reclined...),
                          which sends the casualty down the safer speech-prompt branch.
                 any 'sitting' with knee_rise > knees_above_margin -> lying ('knees_above_shoulders').
                          Lying on the back with knees up, seen from the feet end: the torso is
                          foreshortened so phi looks upright (26-36 deg) and the bent knees pass the sitting
                          rule.  Sitting people always have the shoulders well above the knees (0.28-0.50 of
                          box height); tested on 43 hard clips: fixed REC 184317/184330/184346, changed
                          nothing else (pose_eval/research/head_knee_rule_test.py --cue shoulders).
Measured on the test clips (yolo11m-pose): sitting phi 1-31, lying phi 62-111.
Frame labels are smoothed with a sliding majority vote; the clip label is the majority."""

from collections import Counter

import numpy as np

L_SH, R_SH, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 5, 6, 11, 12, 13, 14, 15, 16
LABELS = ("lying", "sitting", "standing")

DEFAULTS = dict(kp_conf=0.3, lying_phi=50.0, lying_aspect=1.0, stand_s=0.35, stand_aspect=0.75, sit_s=0.45,
                long_sit_s=0.25, stand_knee=150.0, sit_knee=100.0, recline_lo=35.0, recline_hi=50.0, vote_window=15,
                knees_above_margin=0.0)


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    d = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / d, -1, 1)))) if d > 0 else np.nan


def _mid(xy, ok, i, j):
    pts = [xy[k] for k in (i, j) if ok[k]]
    return np.mean(pts, axis=0) if pts else None


def frame_features(kp, conf, box, kp_conf=DEFAULTS["kp_conf"]):
    """kp (17,2), conf (17,), box [x1,y1,x2,y2] -> dict of features (NaN where not computable)."""
    f = dict(phi=np.nan, S=np.nan, knee_max=np.nan, knee_min=np.nan, aspect=np.nan, knee_rise=np.nan)
    if box is None or not np.all(np.isfinite(box)):
        return f
    w, h = box[2] - box[0], box[3] - box[1]
    if h <= 0:
        return f
    f["aspect"] = w / h
    ok = (conf >= kp_conf) & np.all(np.isfinite(kp), axis=1)
    sh, hip = _mid(kp, ok, L_SH, R_SH), _mid(kp, ok, L_HIP, R_HIP)
    if sh is not None and hip is not None:
        t = sh - hip
        n = np.linalg.norm(t)
        if n > 0:
            f["phi"] = float(np.degrees(np.arccos(np.clip(-t[1] / n, -1, 1))))
    knees = [_angle(kp[hp], kp[kn], kp[an]) for hp, kn, an in ((L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN))
             if ok[hp] and ok[kn] and ok[an]]
    knees = [k for k in knees if np.isfinite(k)]
    if knees:
        f["knee_max"], f["knee_min"] = max(knees), min(knees)
    ank = _mid(kp, ok, L_AN, R_AN)
    if hip is not None and ank is not None:
        f["S"] = float((ank[1] - hip[1]) / h)
    kn = _mid(kp, ok, L_KN, R_KN)
    if sh is not None and kn is not None:
        f["knee_rise"] = float((sh[1] - kn[1]) / h)
    return f


def classify_frame(f, p=DEFAULTS):
    """-> (label, rule).  label is one of LABELS or 'unknown'."""
    lab, rule = _classify_frame(f, p)
    if lab == "sitting" and np.isfinite(f.get("knee_rise", np.nan)) and \
            f["knee_rise"] > p.get("knees_above_margin", 0.0):
        return "lying", "knees_above_shoulders"
    return lab, rule


def _classify_frame(f, p):
    phi_ok = np.isfinite(f["phi"])
    if phi_ok and f["phi"] > p["lying_phi"]:
        return "lying", "phi"
    if not phi_ok and np.isfinite(f["aspect"]) and f["aspect"] > p["lying_aspect"]:
        return "lying", "aspect"
    if not (np.isfinite(f["S"]) and np.isfinite(f["knee_max"])):
        return "unknown", "legs_not_visible"
    if f["S"] > p["stand_s"] and f["knee_max"] > p["stand_knee"] and \
            not (np.isfinite(f["aspect"]) and f["aspect"] >= p["stand_aspect"]):
        return "standing", "S+knee"
    if f["S"] < p["sit_s"] and f["knee_min"] < p["sit_knee"]:
        return "sitting", "S+knee"
    if f["S"] < p["long_sit_s"]:
        return "sitting", "long_sit"
    return "sitting", "fallback"


def smooth(labels, window):
    """Sliding majority vote over known labels (unknown frames keep 'unknown' unless neighbours vote)."""
    out, half = [], window // 2
    for i in range(len(labels)):
        c = Counter(l for l in labels[max(0, i - half):i + half + 1] if l != "unknown")
        out.append(c.most_common(1)[0][0] if c else "unknown")
    return out


def classify_track(track, params=None):
    """track: dict with keypoints (T,17,2), confidences (T,17), boxes (T,4).
    Returns a JSON-friendly summary plus per-frame labels/features."""
    p = {**DEFAULTS, **(params or {})}
    T = len(track["boxes"])
    feats, raw, rules = [], [], []
    for t in range(T):
        f = frame_features(track["keypoints"][t], track["confidences"][t], track["boxes"][t], p["kp_conf"])
        lab, rule = classify_frame(f, p)
        feats.append(f)
        raw.append(lab)
        rules.append(rule)
    sm = smooth(raw, int(p["vote_window"]))
    known = [l for l in sm if l != "unknown"]
    counts = Counter(known)
    label = counts.most_common(1)[0][0] if counts else "unknown"
    frac = {k: round(counts.get(k, 0) / len(known), 3) if known else 0.0 for k in LABELS}

    def med(key, sel):
        v = [feats[i][key] for i in sel if np.isfinite(feats[i][key])]
        return round(float(np.median(v)), 2) if v else None

    sel = [i for i, l in enumerate(sm) if l == label]
    support = None
    if label == "sitting":
        phi = med("phi", sel)
        # reclined torso -> something is holding the person up; otherwise unknown -> treat as supported
        if phi is not None and p["recline_lo"] <= phi <= p["recline_hi"]:
            support = "supported"
        else:
            support = "supported_default"
    rule_counts = Counter(rules[i] for i in sel) if sel else Counter()
    return dict(posture=label, sitting_support=support, confidence=frac.get(label, 0.0), fractions=frac,
                known_frame_frac=round(len(known) / T, 3) if T else 0.0,
                median_phi=med("phi", sel), median_S=med("S", sel), median_knee_max=med("knee_max", sel),
                median_aspect=med("aspect", sel), fallback_frac=round(rule_counts.get("fallback", 0) / len(sel), 3)
                if sel else 0.0, params=p), dict(raw=raw, smoothed=sm, rules=rules, features=feats)
