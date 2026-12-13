"""Prompted raise-arm test, per frame: is a hand clearly raised UP (toward the sky)?

Prompt: "raise your arm up toward the sky and hold it".  Rule per arm, in image coordinates (y down; the rover
camera is about level and stands still, so image-up = toward the sky for sitting AND lying people):
  scale  s = max(shoulder width, torso length)         (same as the cross-arms test; works for small / far bodies)
  rise   = (top_y - wrist_y) / s  >= rise               wrist clearly above the HIGHEST torso point (shoulders,
                                                       hips) - for sitting that is the shoulder; for a lying
                                                       body seen at an angle the hand must clear the whole body
  elbow  if the elbow is seen: (shoulder_y - elbow_y) / s >= elbow_rise   (arm lifted, not a hand flopped back
         over the head with the elbow down) AND elbow angle >= elbow_angle (arm fairly straight)
  reach  |wrist - shoulder| / s >= reach                (hand away from the body)
  an arm counts if all hold; joints need confidence >= kp_conf
  The straight-arm / reach checks reject what the first version took for a raised arm on clips with no command
  (RAISE_ARM_FALSE_ALARMS.md): a hand resting on the chest of a lying person seen from above (P2D2_G1_S25), a
  hand behind the head (S21), both hands on top of the head (S13) - all bent arms with the hand near the body;
  and S25 (lying diagonally, so the body itself rises in the image) is why rise is measured from the top of the torso.
States use the cross-arms names so the same hold / verdict code applies: BOTH (both arms raised), LEFT, RIGHT,
NONE, UNKNOWN (shoulders or both wrists not seen, or body < min_scale px).  Verdict: require 'either' (one arm
is enough - an injured casualty may only manage one), held hold_s, not already raised before the prompt."""
import numpy as np

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
DEFAULTS = dict(rise=0.6, elbow_rise=-0.15, elbow_angle=120.0, reach=0.6, kp_conf=0.3, min_scale=30.0, hold=1.0, gap=0.2, require="either",
                min_visible=0.3)


def frame_state(kp, conf, p=DEFAULTS):
    out = dict(state="UNKNOWN", rise_left=np.nan, rise_right=np.nan, scale=np.nan)
    ok = (conf >= p["kp_conf"]) & np.all(np.isfinite(kp), axis=1)
    if not (ok[L_SH] or ok[R_SH]) or not (ok[L_WR] or ok[R_WR]):
        return out
    sw = float(np.linalg.norm(kp[L_SH] - kp[R_SH])) if ok[L_SH] and ok[R_SH] else 0.0
    sh = [kp[j] for j in (L_SH, R_SH) if ok[j]]
    hp = [kp[j] for j in (L_HIP, R_HIP) if ok[j]]
    torso = float(np.linalg.norm(np.mean(sh, 0) - np.mean(hp, 0))) if hp else 0.0
    s = max(sw, torso)
    if s < p["min_scale"]:
        return out
    out["scale"] = s
    top = min(float(kp[j, 1]) for j in (L_SH, R_SH, L_HIP, R_HIP) if ok[j])   # highest torso point in the image
    arms = {}
    for name, shj, elj, wrj in (("left", L_SH, L_EL, L_WR), ("right", R_SH, R_EL, R_WR)):
        if not (ok[shj] and ok[wrj]):
            arms[name] = None
            continue
        rise = float((top - kp[wrj, 1]) / s)
        out[f"rise_{name}"] = rise
        up = rise >= p["rise"] and float(np.linalg.norm(kp[wrj] - kp[shj]) / s) >= p["reach"]
        if up and ok[elj]:
            v1, v2 = kp[shj] - kp[elj], kp[wrj] - kp[elj]
            d = float(np.linalg.norm(v1) * np.linalg.norm(v2))
            ang = float(np.degrees(np.arccos(np.clip(v1 @ v2 / d, -1, 1)))) if d > 0 else 0.0
            up = (kp[shj, 1] - kp[elj, 1]) / s >= p["elbow_rise"] and ang >= p["elbow_angle"]
        arms[name] = bool(up)
    if arms["left"] is None and arms["right"] is None:
        return out
    la, ra = bool(arms["left"]), bool(arms["right"])
    out["state"] = "BOTH" if la and ra else "LEFT" if la else "RIGHT" if ra else "NONE"
    return out


def selftest():
    """Synthetic poses (image coords, y down, person facing the camera)."""
    def pose(lw, rw, le=None, re=None, rot=0.0, scale=1.0):
        k = np.full((17, 2), np.nan)
        k[L_SH], k[R_SH], k[L_HIP], k[R_HIP] = (60, 0), (-60, 0), (40, 200), (-40, 200)
        k[L_WR], k[R_WR] = lw, rw
        k[L_EL] = le if le is not None else (90, 100)
        k[R_EL] = re if re is not None else (-90, 100)
        c, s_ = np.cos(np.radians(rot)), np.sin(np.radians(rot))
        k = (k @ np.array([[c, -s_], [s_, c]]).T) * scale + (500, 400)
        return np.nan_to_num(k), np.where(np.isfinite(k[:, 0]), 0.9, 0.0)
    cases = [
        ("arms down", dict(lw=(80, 230), rw=(-80, 230)), "NONE"),
        ("left arm straight up", dict(lw=(70, -220), rw=(-80, 230), le=(65, -110)), "LEFT"),
        ("both arms up", dict(lw=(70, -220), rw=(-70, -220), le=(65, -110), re=(-65, -110)), "BOTH"),
        ("hand at chin (wrist just above shoulder)", dict(lw=(10, -40), rw=(-80, 230), le=(80, 60)), "NONE"),
        ("hand behind head, elbow down", dict(lw=(20, -130), rw=(-80, 230), le=(100, 60)), "NONE"),
        ("arm out sideways (horizontal)", dict(lw=(260, 0), rw=(-80, 230), le=(160, 0)), "NONE"),
        ("both hands on top of the head, elbows up", dict(lw=(15, -150), rw=(-15, -150), le=(110, -110),
                                                         re=(-110, -110)), "NONE"),
        ("arm raised, elbow not seen", dict(lw=(70, -220), rw=(-80, 230), le=(np.nan, np.nan)), "LEFT"),
        ("whole pose turned 90 deg: arm along the ground", dict(lw=(70, -220), rw=(-80, 230), le=(65, -110), rot=90),
         "NONE"),
        ("tiny far body (1/10)", dict(lw=(70, -220), rw=(-80, 230), le=(65, -110), scale=0.1), "UNKNOWN"),
    ]
    fails = 0
    for name, kw, want in cases:
        k, c = pose(**kw)
        got = frame_state(k, c)["state"]
        fails += got != want
        print(f"  [{'ok ' if got == want else 'FAIL'}] {name:45s} -> {got:8s} (expected {want})")
    return fails


if __name__ == "__main__":
    raise SystemExit(selftest())
