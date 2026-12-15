"""Prompted cross-arms test: per-frame states from each keypoint source, and the per-source / combined verdict.

The per-frame geometry and the hold rule are pose_eval/cross_arms_test.py (frame_state, holds) unchanged.
verdict() is cross_arms_test.assess() working on states computed once per frame (so it can be re-checked every
frame for an early stop); tools/selftest.py checks it equals assess() on the 22 recordings.

Sources (config cross_arms.sources):
  yolo_wrists_both    YOLO11m keypoints, wrist + 0.5 forearm = hand, BOTH arms must cross
  rtmw_hands_either   RTMW-l body points with each wrist replaced by its hand centre, hand_extend 0, EITHER arm
  yolo_wrists_either  (not default: 1 false OBEYED on 19 recordings - hand resting on the chest)
  rtmw_hands_both     (not default: misses the side-lying crossing 184556)
  yolo_raise_either   raise-arm test (prompt.test raise_arm): YOLO11m keypoints, either arm up (ma/raisearm.py)
  yolo_hand_move_either  hand-movement test (prompt.test hand_move): either hand moved from its place before the
                         prompt (ma/handmove.py)"""
import numpy as np

from cross_arms_test import DEFAULTS as CA_DEFAULTS
from cross_arms_test import frame_state, holds

from .handmove import DEFAULTS as M_DEFAULTS
from .handmove import HandMove
from .hands import hand_centres
from .raisearm import DEFAULTS as R_DEFAULTS
from .raisearm import frame_state as raise_state

SOURCES = {  # name: (needs RTMW, require, hand_extend override)
    "yolo_wrists_both": (False, "both", None),
    "yolo_wrists_either": (False, "either", None),
    "rtmw_hands_either": (True, "either", 0.0),
    "rtmw_hands_both": (True, "both", 0.0),
    "yolo_raise_either": (False, "either", None),        # raise-arm test (ma/raisearm.py)
    "yolo_hand_move_either": (False, "either", None),    # hand-movement test (ma/handmove.py)
}
RAISE = {"yolo_raise_either"}
MOVE = {"yolo_hand_move_either"}


def source_params(name, cfg):
    _, req, ext = SOURCES[name]
    if name in MOVE:
        p = {**M_DEFAULTS, **(cfg.get("rules") or {}), "require": req, "hold": cfg["hold_s"], "gap": cfg["gap_s"]}
        p["tracker"] = HandMove(p)                       # one per casualty: holds the pre-prompt hand position
        return p
    if name in RAISE:
        return {**R_DEFAULTS, **(cfg.get("rules") or {}), "require": req, "hold": cfg["hold_s"], "gap": cfg["gap_s"]}
    p = {**CA_DEFAULTS, **(cfg.get("rules") or {}), "require": req, "hold": cfg["hold_s"], "gap": cfg["gap_s"]}
    if ext is not None:
        p["hand_extend"] = ext
    return p


def state_for(name, p, pose, hands, t=None):
    """One frame's state for one source; None when that source has no data for the frame.
    t: frame time in seconds (used by the hand-movement test)."""
    if name in MOVE:
        if pose is None or pose.get("box") is None:
            return p["tracker"].feed(t, np.full((17, 2), np.nan), np.zeros(17))
        return p["tracker"].feed(t, pose["kps"], pose["conf"])
    needs_rtmw = SOURCES[name][0]
    if needs_rtmw:
        if hands is None:
            return None
        k, c = hand_centres(hands["kps"], hands["conf"], hands["hands"], hands["hand_conf"], p["kp_conf"])
        return frame_state(k, c, p)
    fs = raise_state if name in RAISE else frame_state
    if pose is None or pose.get("box") is None:
        return fs(np.full((17, 2), np.nan), np.zeros(17), p)               # -> UNKNOWN
    return fs(pose["kps"], pose["conf"], p)


def verdict(states, fps, i_cmd, p, i_deadline=None):
    """states: list of state strings (one source, evenly spaced at fps); i_cmd: index of the first frame at/after
    the command; i_deadline: index by which the hold must be COMPLETE to be 'in time' (None = no limit).
    Same decision as cross_arms_test.assess, plus timing of the first hold."""
    st = np.array(list(states), dtype=object)
    T = len(st)
    win = np.arange(T) >= i_cmd
    visible = win & (st != "UNKNOWN")
    want = (st == "BOTH") if p["require"] == "both" else np.isin(st, ["BOTH", "LEFT", "RIGHT"])
    runs = holds(want & win, fps, p["hold"], p["gap"]) if T else []
    vis_frac = float(visible.sum() / max(1, win.sum()))
    base = ~win & (st != "UNKNOWN")
    base_frac = float((want & base).sum() / base.sum()) if base.sum() else np.nan
    if runs and base.sum() >= fps * 0.5 and base_frac >= 0.5:
        v = "ALREADY_IN_POSE"
    elif runs:
        v = "OBEYED"
    elif vis_frac < p["min_visible"]:
        v = "NOT_ASSESSABLE"
    else:
        v = "NOT_OBEYED"
    hold_n = int(np.ceil(p["hold"] * fps - 1e-9))
    first_done = runs[0][0] + hold_n - 1 if runs else None       # frame at which the first hold is complete
    late = bool(v == "OBEYED" and i_deadline is not None and first_done is not None and first_done > i_deadline)
    return dict(verdict=v, late=late,
                first_hold_start_s=round((runs[0][0] - i_cmd) / fps, 2) if runs else None,
                hold_complete_s=round((first_done - i_cmd) / fps, 2) if runs else None,
                longest_hold_s=round(max(((b - a) for a, b in runs), default=0) / fps, 2),
                arms=",".join(sorted({s for a, b in runs for s in st[a:b] if s in ("BOTH", "LEFT", "RIGHT")})),
                visible_frac=round(vis_frac, 2), baseline_frames=int(base.sum()),
                baseline_in_pose=round(base_frac, 2) if np.isfinite(base_frac) else None)


def combine(per_source):
    """ALREADY_IN_POSE beats OBEYED (a pose that was there before the prompt is not a response, whatever source
    sees the hold); then OBEYED from any source; NOT_ASSESSABLE only if every source is."""
    vs = {n: r["verdict"] for n, r in per_source.items()}
    if any(v == "ALREADY_IN_POSE" for v in vs.values()):
        return "ALREADY_IN_POSE", [n for n, v in vs.items() if v == "ALREADY_IN_POSE"]
    if any(v == "OBEYED" for v in vs.values()):
        return "OBEYED", [n for n, v in vs.items() if v == "OBEYED"]
    if vs and all(v == "NOT_ASSESSABLE" for v in vs.values()):
        return "NOT_ASSESSABLE", list(vs)
    return "NOT_OBEYED", [n for n, v in vs.items() if v == "NOT_OBEYED"]
