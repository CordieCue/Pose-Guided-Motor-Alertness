#!/usr/bin/env python3
"""
Prompted motor test: did the casualty cross their arms (hand to the OPPOSITE shoulder) when asked?
Re-implementation of grand_finale_V2/pipeline/PBMA/prompt_mot.py, fixing its weak points.

  python cross_arms_test.py VIDEO|FOLDER [...] --out runs/cross_arms [--vis] [--after 2.0]
  python cross_arms_test.py ... --tracks ../test_set/motion_yolo11m/casualty_videos_15s/tracks  (reuse poses)
  python cross_arms_test.py --selftest                       (geometry checks on synthetic poses)

How it decides, per frame (COCO-17 keypoints of the target person, YOLO11m-pose + nearest-person lock):
  scale   s = max(shoulder width, torso length)      - works for small/far people and side views
  hand    = wrist + --hand-extend x (wrist - elbow)   (default 0.5).  When the arms cross, YOLO puts the
          wrist keypoints where the forearms overlap (chest centre), not at the hands; extending the
          forearm past the wrist lands on the hand.  Tested 2026-10-13: catches the real crossing in
          REC 183536 for 0.25-1.0, 0 false alarms on 113 clips without a crossing (research/cross_arms_forearm_test.py)
  BOTH also needs the raw wrists in crossed order (left wrist nearer the right shoulder than the right
          wrist) - otherwise hands clasped at the chest centre become 'crossed' once extended
  reach   hand within --reach x s of the OPPOSITE shoulder   (default 0.5)
  crossed hand past the body midline toward that shoulder: position along the shoulder axis
          p = -1 at own shoulder ... +1 at opposite shoulder, need p >= --cross (default 0.2)
  UNKNOWN when the shoulders are foreshortened (width < 0.3 s: side view / lying on the side - crossing
          cannot be judged) or the body is tiny (s < --min-scale px: keypoint noise > body size)
  an arm counts if reach AND crossed; joints need confidence >= --kp-conf
  (no left/right swap fallback: crossed wrists with swapped labels look exactly like hands on the OWN
  shoulders, and accepting that would turn a non-responder into OBEYED)
  frame states: BOTH / ONE (left or right) / NONE / UNKNOWN (shoulders or both wrists not visible)
Per video:
  --after = when the command was given.  Frames before it are the baseline, frames after it the response.
  OBEYED          the pose is held >= --hold s (gaps up to 0.2 s bridged) after --after, with both arms
                  (--require both, default) or one (--require either)
  ALREADY_IN_POSE the same pose was already held in the baseline (>= half of its visible frames) - a lying
                  casualty resting arms on the chest is not a response; repeat the command / judge by hand
  NOT_OBEYED      enough frames visible, no such hold
  NOT_ASSESSABLE  arms judgeable in < --min-visible of the response frames

Differences from grand finale v2 (also reported per video as legacy_* columns when --legacy is on):
  old: radius 70 px fixed          -> new: relative to body size (a far casualty never reached 70 px)
  old: first detected person       -> new: tracked nearest person (same lock as the rest of the pipeline)
  old: ratio of frames > 32.5 %    -> new: one sustained hold (a 3 s response in a 10 s clip was a fail)
  old: wrist near shoulder only    -> new: must also cross the midline (hand on own chest/collar != crossed)
  old: no confidence check         -> new: unseen joints are UNKNOWN, not NONE; too few -> NOT_ASSESSABLE
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pose_eval  # noqa: E402,F401  (puts MOVEMENT on sys.path)

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
DEFAULTS = dict(reach=0.5, cross=0.2, kp_conf=0.3, hold=1.0, gap=0.2, require="both", after=0.0,
                min_visible=0.3, foreshort=0.3, min_scale=30.0, hand_extend=0.5)
STATES = ("BOTH", "LEFT", "RIGHT", "NONE", "UNKNOWN")


# ---------------------------------------------------------------- per frame

def _arm(w, own, opp, mid, u, half, s, p):
    """One arm: (ok, normalised distance to the opposite shoulder, midline position p)."""
    d = float(np.linalg.norm(w - opp) / s)
    # +1 at the opposite shoulder, -1 at the own shoulder
    pos = float(np.dot(w - mid, (opp - own) / np.linalg.norm(opp - own)) / half)
    return d <= p["reach"] and pos >= p["cross"], d, pos


def frame_state(kp, conf, p=DEFAULTS):
    """kp (17,2), conf (17,) -> dict(state, left, right, d_left, d_right, p_left, p_right, scale)."""
    out = dict(state="UNKNOWN", left=None, right=None, d_left=np.nan, d_right=np.nan, p_left=np.nan,
               p_right=np.nan, scale=np.nan)
    ok = (conf >= p["kp_conf"]) & np.all(np.isfinite(kp), axis=1)
    if not (ok[L_SH] and ok[R_SH]) or not (ok[L_WR] or ok[R_WR]):
        return out
    raw_lw, raw_rw = kp[L_WR].copy(), kp[R_WR].copy()
    kp = kp.copy()
    for el, wr in ((L_EL, L_WR), (R_EL, R_WR)):       # wrist -> estimated hand along the forearm
        if ok[el] and ok[wr]:
            kp[wr] = kp[wr] + p["hand_extend"] * (kp[wr] - kp[el])
    ls, rs = kp[L_SH], kp[R_SH]
    sw = float(np.linalg.norm(rs - ls))
    torso = float(np.linalg.norm((ls + rs) / 2 - (kp[L_HIP] + kp[R_HIP]) / 2)) if ok[L_HIP] and ok[R_HIP] else 0.0
    s = max(sw, torso)
    if s < p["min_scale"] or sw < p["foreshort"] * s:
        return out
    mid, half = (ls + rs) / 2, sw / 2
    u = (rs - ls) / sw
    out["scale"] = s

    la = _arm(kp[L_WR], ls, rs, mid, u, half, s, p) if ok[L_WR] else (None, np.nan, np.nan)
    ra = _arm(kp[R_WR], rs, ls, mid, u, half, s, p) if ok[R_WR] else (None, np.nan, np.nan)
    out.update(left=la[0], right=ra[0], d_left=la[1], d_right=ra[1], p_left=la[2], p_right=ra[2])
    if la[0] and ra[0]:
        # both arms only if the forearms really cross: the (raw) left wrist must lie further toward the
        # person's right shoulder than the right wrist.  Hands clasped at the chest centre keep each wrist
        # on its own side; the hand extension alone would make them look crossed.
        axis = (rs - ls) / sw
        if np.dot(raw_lw - raw_rw, axis) <= 0:
            la, ra = (False,) + tuple(la[1:]), (False,) + tuple(ra[1:])
    if la[0] and ra[0]:
        out["state"] = "BOTH"
    elif la[0]:
        out["state"] = "LEFT"
    elif ra[0]:
        out["state"] = "RIGHT"
    else:
        out["state"] = "NONE"
    return out


# ---------------------------------------------------------------- per video

def holds(mask, fps, hold_s, gap_s):
    """[(start_frame, end_frame)] runs of True lasting >= hold_s, bridging False gaps <= gap_s."""
    m = mask.copy()
    g = int(round(gap_s * fps))
    idx = np.where(m)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= g + 1:
            m[a:b] = True
    runs, i = [], 0
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            if (j - i) / fps >= hold_s:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def assess(track, fps, p=DEFAULTS):
    kps, conf = track["keypoints"], track["confidences"]
    T = len(kps)
    states = [frame_state(kps[t], conf[t], p) for t in range(T)]
    st = np.array([x["state"] for x in states])
    t0 = int(round(p["after"] * fps))
    win = np.arange(T) >= t0
    visible = win & (st != "UNKNOWN")
    want = (st == "BOTH") if p["require"] == "both" else np.isin(st, ["BOTH", "LEFT", "RIGHT"])
    runs = holds(want & win, fps, p["hold"], p["gap"])
    vis_frac = float(visible.sum() / max(1, win.sum()))
    base = ~win & (st != "UNKNOWN")
    base_frac = float((want & base).sum() / base.sum()) if base.sum() else np.nan
    if runs and base.sum() >= fps * 0.5 and base_frac >= 0.5:
        verdict = "ALREADY_IN_POSE"
    elif runs:
        verdict = "OBEYED"
    elif vis_frac < p["min_visible"]:
        verdict = "NOT_ASSESSABLE"
    else:
        verdict = "NOT_OBEYED"
    longest = max(((b - a) for a, b in runs), default=0)
    dl = np.array([x["d_left"] for x in states])
    dr = np.array([x["d_right"] for x in states])
    with np.errstate(all="ignore"):
        best = np.nanmin(np.vstack([dl, dr])[:, win], axis=0) if win.any() else np.array([np.nan])
    return dict(verdict=verdict,
                first_hold_s=round(runs[0][0] / fps, 2) if runs else "",
                longest_hold_s=round(longest / fps, 2),
                arms=",".join(sorted({s for a, b in runs for s in st[a:b] if s in ("BOTH", "LEFT", "RIGHT")})),
                visible_frac=round(vis_frac, 2),
                baseline_in_pose=round(base_frac, 2) if np.isfinite(base_frac) else "",
                frac_both=round(float(((st == "BOTH") & win).sum() / max(1, visible.sum())), 3),
                frac_one=round(float((np.isin(st, ["LEFT", "RIGHT"]) & win).sum() / max(1, visible.sum())), 3),
                closest_reach=round(float(np.nanmin(best)), 3) if np.isfinite(best).any() else ""), states


def legacy(track, radius=70.0, ratio=0.325, start_frame=10, end_frame=300):
    """grand_finale_V2 prompt_mot.py rule on the same keypoints: either wrist within 70 px of the opposite
    shoulder in a frame; motor_status 0 (normal) if > 32.5 % of frames 11-300 qualify (no confidence check;
    frames without a person count as evaluated and not alert)."""
    kps = track["keypoints"]
    n = alert = 0
    for t in range(len(kps)):
        if not (start_frame < t + 1 <= end_frame):
            continue
        n += 1
        k = kps[t]
        if not np.all(np.isfinite(k[[L_SH, R_SH, L_WR, R_WR]])):
            continue
        if np.linalg.norm(k[L_WR] - k[R_SH]) < radius or np.linalg.norm(k[R_WR] - k[L_SH]) < radius:
            alert += 1
    r = alert / n if n else 0.0
    return dict(legacy_ratio=round(r, 3), legacy_status="0 (normal)" if r > ratio else "1")


# ---------------------------------------------------------------- pose + drawing

def run_pose(video, start, duration, max_side):
    from movement.media import iter_video
    from pose_eval.yolo_pose import YoloPoseEstimator
    fps, gen = iter_video(video, start, duration, max_side)
    est = run_pose.est = getattr(run_pose, "est", None) or YoloPoseEstimator("yolo11m-pose.pt")
    lock = est.new_lock(fps)
    kps, conf = [], []
    for i, fr in enumerate(gen):
        b, sc, ids, kp, kc = est.detect(fr, first=(i == 0))
        pick = lock.update(b, ids, fr.shape[0])
        kps.append(kp[pick].astype(float) if pick is not None else np.full((17, 2), np.nan))
        conf.append(kc[pick].astype(float) if pick is not None else np.zeros(17))
    return dict(keypoints=np.array(kps).reshape(-1, 17, 2), confidences=np.array(conf).reshape(-1, 17)), fps


def draw(video, start, duration, max_side, track, states, res, p, dst):
    import cv2
    from movement.media import iter_video
    from movement.skeletons import COCO17_SKELETON
    from visualize import GREEN, GREY, ORANGE, WHITE, text
    fps, gen = iter_video(video, start, duration, max_side)
    tmp = dst.with_suffix(".tmp.avi")
    wr = None
    want = {"BOTH", "LEFT", "RIGHT"} if p["require"] == "either" else {"BOTH"}
    run = 0
    for t, img in enumerate(gen):
        if t >= len(states):
            break
        u = max(1, round(max(img.shape[:2]) / 900))
        k, c, s = track["keypoints"][t], track["confidences"][t], states[t]
        ok = c >= p["kp_conf"]
        for a, b in COCO17_SKELETON:
            if ok[a] and ok[b]:
                cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[b])), GREY, u, cv2.LINE_AA)
        if np.isfinite(s["scale"]):
            r = int(p["reach"] * s["scale"])
            for sh, arm_ok in ((R_SH, s["left"]), (L_SH, s["right"])):   # circle = target zone for the OTHER hand
                cv2.circle(img, tuple(map(int, k[sh])), r, GREEN if arm_ok else WHITE, 2 * u, cv2.LINE_AA)
            for wr_i, sh, arm_ok in ((L_WR, R_SH, s["left"]), (R_WR, L_SH, s["right"])):
                if ok[wr_i]:
                    cv2.line(img, tuple(map(int, k[wr_i])), tuple(map(int, k[sh])), GREEN if arm_ok else ORANGE,
                             u, cv2.LINE_AA)
                    cv2.circle(img, tuple(map(int, k[wr_i])), 6 * u, GREEN if arm_ok else ORANGE, -1, cv2.LINE_AA)
        run = run + 1 if s["state"] in want and t >= p["after"] * fps else 0
        col = GREEN if s["state"] in want else (GREY if s["state"] == "UNKNOWN" else ORANGE)
        text(img, f"frame: {s['state']}   hold {run / fps:.1f}/"
                  f"{p['hold']:.1f} s", (10, 34 * u), 0.8 * u, col, 2 * u)
        text(img, f"video: {res['verdict']}", (10, 70 * u), 0.8 * u, GREEN if res["verdict"] == "OBEYED" else WHITE,
             2 * u)
        if wr is None:
            wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), fps, (img.shape[1], img.shape[0]))
        wr.write(img)
    if wr is None:
        return
    wr.release()
    if subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-preset", "veryfast",
                       "-crf", "23", "-pix_fmt", "yuv420p", "-an", str(dst)]).returncode == 0:
        tmp.unlink()


# ---------------------------------------------------------------- self test

def selftest():
    """Synthetic poses with known answers (image coords, y down; person facing the camera, so their left
    shoulder is on the image right)."""
    def pose(lw, rw, ls=(60, 0), rs=(-60, 0), hips=((40, 200), (-40, 200)), rot=0.0, scale=1.0, shift=(500, 300)):
        k = np.full((17, 2), np.nan)
        k[L_SH], k[R_SH], k[L_WR], k[R_WR] = ls, rs, lw, rw
        k[L_HIP], k[R_HIP] = hips
        k[L_EL], k[R_EL] = (90, 100), (-90, 100)
        c, s_ = np.cos(np.radians(rot)), np.sin(np.radians(rot))
        R = np.array([[c, -s_], [s_, c]])
        k = (k @ R.T) * scale + shift
        conf = np.where(np.isfinite(k[:, 0]), 0.9, 0.0)
        return np.nan_to_num(k), conf

    cases = [  # (name, kwargs, expected state)
        ("arms crossed, hands on opposite shoulders", dict(lw=(-55, 15), rw=(55, 15)), "BOTH"),
        ("only left hand to right shoulder", dict(lw=(-50, 20), rw=(-80, 230)), "LEFT"),
        ("only right hand to left shoulder", dict(lw=(80, 230), rw=(50, 20)), "RIGHT"),
        ("arms down at the sides", dict(lw=(80, 230), rw=(-80, 230)), "NONE"),
        ("hands on OWN shoulders (not crossed)", dict(lw=(55, 15), rw=(-55, 15)), "NONE"),
        ("hands together on the chest centre", dict(lw=(5, 60), rw=(-5, 60)), "NONE"),
        ("crossed, lying (rotated 90 deg)", dict(lw=(-55, 15), rw=(55, 15), rot=90), "BOTH"),
        ("crossed, lying head down (rotated 180)", dict(lw=(-55, 15), rw=(55, 15), rot=180), "BOTH"),
        ("crossed, far away (1/5 size)", dict(lw=(-55, 15), rw=(55, 15), scale=0.2), "BOTH"),
        ("crossed, close (3x size)", dict(lw=(-55, 15), rw=(55, 15), scale=3.0), "BOTH"),
        ("crossed, YOLO wrists bunched at chest centre (REC 183536)", dict(lw=(-10, 50), rw=(5, 55)), "BOTH"),
        ("side view (shoulders overlap) -> cannot judge", dict(lw=(-8, 30), rw=(10, 230), ls=(6, 0),
                                                                rs=(-6, 0)), "UNKNOWN"),
        ("crossed, tiny far body (1/10 size, 20 px)", dict(lw=(-55, 15), rw=(55, 15), scale=0.1), "UNKNOWN"),
    ]
    fails = 0
    for name, kw, want in cases:
        k, c = pose(**kw)
        got = frame_state(k, c)["state"]
        flag = "ok " if got == want else "FAIL"
        fails += got != want
        print(f"  [{flag}] {name:55s} -> {got:8s} (expected {want})")
    k, c = pose(lw=(-55, 15), rw=(55, 15))
    c[L_WR] = 0.1
    got = frame_state(k, c)["state"]
    print(f"  [{'ok ' if got == 'RIGHT' else 'FAIL'}] {'left wrist not visible, right crossed':55s} -> {got:8s} "
          f"(expected RIGHT)")
    fails += got != "RIGHT"
    c[[L_SH]] = 0.1
    got = frame_state(k, c)["state"]
    print(f"  [{'ok ' if got == 'UNKNOWN' else 'FAIL'}] {'left shoulder not visible':55s} -> {got:8s} "
          f"(expected UNKNOWN)")
    fails += got != "UNKNOWN"
    # temporal rule
    fps = 30
    seq = np.zeros(90, bool)
    seq[30:42] = True                                   # 0.4 s: too short
    r1 = holds(seq, fps, 0.5, 0.2)
    seq[50:70] = True
    seq[58:62] = False                                  # 0.67 s with a 0.13 s dropout: bridged
    r2 = holds(seq, fps, 0.5, 0.2)
    ok_t = (r1 == []) and len(r2) == 1 and r2[0] == (50, 70)
    print(f"  [{'ok ' if ok_t else 'FAIL'}] {'hold rule: 0.4 s ignored, 0.67 s with dropout kept':55s} -> {r2}")
    fails += not ok_t
    print(f"selftest: {'all passed' if not fails else f'{fails} FAILED'}")
    return fails


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--out", default="runs/cross_arms")
    ap.add_argument("--tracks", help="folder of saved tracks (<clip>.npz) to reuse instead of running YOLO")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--after", type=float, default=DEFAULTS["after"], help="ignore the first N s (prompt time)")
    ap.add_argument("--require", choices=("either", "both"), default=DEFAULTS["require"])
    ap.add_argument("--reach", type=float, default=DEFAULTS["reach"])
    ap.add_argument("--cross", type=float, default=DEFAULTS["cross"])
    ap.add_argument("--hold", type=float, default=DEFAULTS["hold"])
    ap.add_argument("--kp-conf", type=float, default=DEFAULTS["kp_conf"])
    ap.add_argument("--hand-extend", type=float, default=DEFAULTS["hand_extend"],
                    help="hand = wrist + this x (wrist - elbow); 0 = use the wrist point (old behaviour)")
    ap.add_argument("--min-scale", type=float, default=DEFAULTS["min_scale"], help="px; smaller bodies -> UNKNOWN")
    ap.add_argument("--vis", action="store_true", help="annotated video per clip")
    ap.add_argument("--vis-only-obeyed", action="store_true", help="with --vis: only for OBEYED clips")
    ap.add_argument("--legacy", action="store_true", help="also apply the grand finale v2 rule")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(selftest())
    if not args.inputs:
        ap.error("give videos/folders, or --selftest")
    from run_inference import collect
    p = {**DEFAULTS, "after": args.after, "require": args.require, "reach": args.reach, "cross": args.cross,
         "hold": args.hold, "kp_conf": args.kp_conf, "min_scale": args.min_scale, "hand_extend": args.hand_extend}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in collect(args.inputs):
        t0 = time.time()
        tf = Path(args.tracks) / f"{v.stem}.npz" if args.tracks else None
        if tf is not None and tf.exists():
            d = np.load(tf)
            tr = dict(keypoints=d["keypoints"], confidences=d["confidences"])
            fps = float(d["fps"]) if "fps" in d else 30.0
            start = float(d["start"]) if "start" in d else 0.0      # compare_pose_models.py tracks start at 5 s
            dur = len(tr["keypoints"]) / fps
        else:
            tr, fps = run_pose(v, args.start, args.duration, args.max_side)
            start, dur = args.start, args.duration
        res, states = assess(tr, fps, p)
        row = dict(clip=v.stem, frames=len(tr["keypoints"]), fps=round(fps, 2), **res)
        if args.legacy:
            row.update(legacy(tr))
        rows.append(row)
        print(f"{v.stem:22s} {res['verdict']:15s} hold {res['longest_hold_s']:4.1f} s  arms {res['arms'] or '-':11s} "
              f"visible {res['visible_frac']:.2f}  closest reach {res['closest_reach']}"
              f"{'  legacy ' + row['legacy_status'] if args.legacy else ''}  ({time.time() - t0:.0f} s)", flush=True)
        if args.vis and (res["verdict"] == "OBEYED" or not args.vis_only_obeyed):
            (out / "videos").mkdir(exist_ok=True)
            draw(v, start, dur, args.max_side, tr, states, res, p, out / "videos" / f"{v.stem}.mp4")
    if rows:
        with open(out / "cross_arms_results.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\n{sum(r['verdict'] == 'OBEYED' for r in rows)}/{len(rows)} OBEYED -> {out / 'cross_arms_results.csv'}")


if __name__ == "__main__":
    main()
