"""Annotated videos, made AFTER the decision (never slows the live loop).

Each step folder with frames.avi + track.npz gets annotated.mp4; session.mp4 is all of them in order.
Overlay: green box + skeleton of the target (grey = other joints below kp_conf), RTMW hand points (red = person's
left, blue = right) and the hand centres used by the rule (rings), shoulders (squares); top banner = step, time,
per-frame state; bottom = the casualty's final result and path."""
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

SKEL = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)]
GREEN, ORANGE, WHITE, GREY, RED, BLUE = (60, 220, 60), (40, 150, 255), (255, 255, 255), (170, 170, 170), \
    (60, 60, 255), (255, 120, 40)
STATE_COL = dict(BOTH=GREEN, LEFT=(0, 220, 255), RIGHT=(0, 220, 255), NONE=GREY, UNKNOWN=(80, 80, 200))


def text(img, s, org, scale=0.6, col=WHITE, th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def draw_frame(img, d, i, kp_conf, step, banner, footer, per_frame_label=None):
    u = max(1, round(max(img.shape[:2]) / 1000))
    b = d["boxes"][i]
    if np.isfinite(b[0]):
        k, c = d["keypoints"][i], d["confidences"][i]
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GREEN, 2 * u)
        for a, bb in SKEL:
            if c[a] >= kp_conf and c[bb] >= kp_conf:
                cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[bb])), ORANGE, 2 * u, cv2.LINE_AA)
        for j in range(17):
            if c[j] >= kp_conf:
                cv2.circle(img, tuple(map(int, k[j])), 3 * u, ORANGE, -1, cv2.LINE_AA)
        if "hands" in d and np.isfinite(d["hands"][i]).any():
            for side, col in ((0, RED), (1, BLUE)):
                hk, hc = d["hands"][i, side], d["hand_conf"][i, side]
                ok = (hc >= kp_conf) & np.isfinite(hk[:, 0])
                for q in hk[ok]:
                    cv2.circle(img, (int(q[0]), int(q[1])), 2 * u, col, -1)
                if ok.sum() >= 2:
                    cc = hk[ok].mean(0)
                    cv2.circle(img, (int(cc[0]), int(cc[1])), 9 * u, col, 2 * u, cv2.LINE_AA)
            rk, rc = d["rtmw_kps"][i], d["rtmw_conf"][i]
            for j, col in ((5, RED), (6, BLUE)):
                if rc[j] >= kp_conf:
                    cv2.drawMarker(img, (int(rk[j, 0]), int(rk[j, 1])), col, cv2.MARKER_SQUARE, 14 * u, 2 * u)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34 * u), (0, 0, 0), -1)
    text(img, banner, (8, 24 * u), 0.62 * u, WHITE, u + 1)
    y = 64 * u
    if per_frame_label:
        text(img, per_frame_label, (10, y), 0.7 * u, WHITE, 2 * u)
        y += 30 * u
    for key in sorted(k for k in d.files if k.startswith("state_")) if hasattr(d, "files") else []:
        s = str(d[key][i])
        if s:
            text(img, f"{key[6:]}: {s}", (10, y), 0.6 * u, STATE_COL.get(s, WHITE), 2 * u)
            y += 26 * u
    if "motion_score" in d:
        sc, jd, mv = float(d["motion_score"][i]), bool(d["motion_judged"][i]), bool(d["motion_moving"][i])
        lab = "MOVING" if mv else ("still" if jd else "not judged")
        col = RED if mv else (GREEN if jd else GREY)
        text(img, f"motion: {lab}  score {sc:.2f} {str(d['motion_joint'][i]) if mv else ''}", (10, y), 0.6 * u,
             col, 2 * u)
        w = int(min(sc, 2.0) / 2.0 * 200 * u)
        cv2.rectangle(img, (10, y + 8 * u), (10 + 200 * u, y + 18 * u), GREY, 1)
        cv2.rectangle(img, (10, y + 8 * u), (10 + w, y + 18 * u), col, -1)
        cv2.line(img, (10 + 100 * u, y + 4 * u), (10 + 100 * u, y + 22 * u), WHITE, 1)
    h = img.shape[0]
    cv2.rectangle(img, (0, h - 34 * u), (img.shape[1], h), (0, 0, 0), -1)
    text(img, footer, (8, h - 10 * u), 0.62 * u, WHITE, u + 1)


def encode(tmp, dst):
    if shutil.which("ffmpeg") is None:
        Path(tmp).rename(Path(dst).with_suffix(".avi"))
        return Path(dst).with_suffix(".avi")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "24", "-pix_fmt", "yuv420p", str(dst)])
    if r.returncode == 0:
        Path(tmp).unlink()
        return Path(dst)
    return Path(tmp)


def render_step(folder, decision, kp_conf=0.3, vote_s=0.5, writer=None):
    folder = Path(folder)
    if not (folder / "frames.avi").exists() or not (folder / "track.npz").exists():
        return None
    d = np.load(folder / "track.npz", allow_pickle=False)
    fps = float(d["fps"])
    labels = None
    if folder.name == "01_posture":
        from pose_eval.posture import classify_track
        tr = dict(keypoints=d["keypoints"], confidences=d["confidences"], boxes=d["boxes"])
        vw = max(1, int(round(vote_s * fps)))
        vw += vw % 2 == 0
        _, pf = classify_track(tr, {"vote_window": vw, "kp_conf": kp_conf})
        labels = [f"posture: {a}  ({r})" for a, r in zip(pf["smoothed"], pf["rules"])]
    cap = cv2.VideoCapture(str(folder / "frames.avi"))
    tmp = folder / "annotated.tmp.avi"
    wr = None
    footer = f"{decision['casualty']}: {decision['result']}  [{' > '.join(decision['path'])}]"
    i = 0
    while i < len(d["t"]):
        ok, img = cap.read()
        if not ok:
            break
        banner = f"{folder.name}  t={float(d['t'][i]):6.2f}s  people={int(d['n_people'][i])}  " \
                 f"id={int(d['track_ids'][i])}"
        draw_frame(img, d, i, kp_conf, folder.name, banner, footer, labels[i] if labels else None)
        if wr is None:
            wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), fps, (img.shape[1], img.shape[0]))
        wr.write(img)
        if writer is not None:
            writer(img, fps)
        i += 1
    cap.release()
    if wr is None:
        return None
    wr.release()
    return encode(tmp, folder / "annotated.mp4")


def support_picture(cas_dir, kp_conf=0.3):
    """02_support/support.jpg: middle frame of the decision window with the torso lean arrow."""
    cas_dir = Path(cas_dir)
    f = cas_dir / "02_support" / "result.json"
    post = cas_dir / "01_posture"
    if not f.exists() or not (post / "frames.avi").exists():
        return None
    res = json.loads(f.read_text())
    pres = json.loads((post / "result.json").read_text())
    rng = pres.get("decided_on", "")
    d = np.load(post / "track.npz")
    a, b = 0, len(d["t"])
    try:
        a, b = [int(x) for x in rng.split("frames ")[1].split(" of")[0].split("..")]
        b += 1
    except (IndexError, ValueError):
        pass
    found = [i for i in range(a, b) if np.isfinite(d["boxes"][i, 0])]
    if not found:
        return None
    i = found[len(found) // 2]
    cap = cv2.VideoCapture(str(post / "frames.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    k, c = d["keypoints"][i], d["confidences"][i]
    for x, y in SKEL:
        if c[x] >= kp_conf and c[y] >= kp_conf:
            cv2.line(img, tuple(map(int, k[x])), tuple(map(int, k[y])), ORANGE, 2, cv2.LINE_AA)
    sh = [k[j] for j in (5, 6) if c[j] >= kp_conf]
    hp = [k[j] for j in (11, 12) if c[j] >= kp_conf]
    if sh and hp:
        cv2.arrowedLine(img, tuple(np.mean(hp, 0).astype(int)), tuple(np.mean(sh, 0).astype(int)), (255, 0, 255), 3)
    text(img, f"support: {res.get('support')}  ({res.get('decided_by')})  score {res.get('score')}", (10, 30), 0.8)
    text(img, f"lean_back {res.get('median_lean_back')}  wrist_back {res.get('median_wrist_back')}", (10, 62), 0.7)
    out = cas_dir / "02_support" / "support.jpg"
    cv2.imwrite(str(out), img)
    return out


def render_casualty(cas_dir, kp_conf=0.3, vote_s=0.5):
    cas_dir = Path(cas_dir)
    decision = json.loads((cas_dir / "decision.json").read_text())
    support_picture(cas_dir, kp_conf)
    sess = {"w": None, "size": None}
    tmp = cas_dir / "session.tmp.avi"

    def add(img, fps):
        if sess["w"] is None:
            sess["size"] = (img.shape[1], img.shape[0])
            sess["w"] = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), fps, sess["size"])
        if (img.shape[1], img.shape[0]) != sess["size"]:
            img = cv2.resize(img, sess["size"])
        sess["w"].write(img)

    out = []
    for step in ("01_posture", "03_prompt", "04_response", "05_motion"):
        r = render_step(cas_dir / step, decision, kp_conf, vote_s, add)
        if r is not None:
            out.append(r)
    if sess["w"] is not None:
        sess["w"].release()
        out.append(encode(tmp, cas_dir / "session.mp4"))
    return out
