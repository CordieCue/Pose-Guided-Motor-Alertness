"""Is a sitting person (found in 3D) supported from behind?  Pure geometry on the LiDAR cloud.

Inputs: person points (cluster from detect3d), all other non-ground points, ground-height function, sensor
at the origin (levelled frame, z up).

1. Body frame from the body itself
   trunk = person points with h >= TRUNK_H (0.45 m); legs = points with h <= LEG_H (0.35 m)
   back direction b = horizontal unit vector legs-centroid -> trunk-centroid  (seated people face their legs)
   if the legs are not separated from the trunk (< 0.15 m apart horizontally, e.g. cross-legged), b falls
   back to the sensor ray (we look at the front)                              -> flagged 'b_from_ray'
   lateral axis l = up x b
2. Rear surface: s_back = 95th percentile of trunk points along b (the rear-most VISIBLE body points: from a
   frontal view these are the shoulder/head silhouette, roughly mid-depth of the body)
3. Support candidates: non-ground, non-person points with  TRUNK_H*0.6 <= h <= top + 0.3,
   |lateral offset from the trunk centre| <= trunk half-width + 0.15 m, and along b in [s_back - 0.15, s_back + 1.5]
   per 5 cm height slice of the trunk band [TRUNK_H, top]: slice gap = 2nd-nearest candidate behind s_back
   gap      = median slice gap (slices that have any structure)
   coverage = fraction of slices whose gap <= GAP_SUP - a wall/tree/backrest covers the trunk height, a stone
              or a tuft of grass does not
4. Free space (only needed when nothing is close): LiDAR returns BEYOND the probe region along the same
   rays prove the region was seen through.  probe = the box between s_back and s_back + FREE_DEPTH behind the
   trunk, trunk height, trunk width; seen = rays (from the sensor) to any point further away that pass through it.
5. Decision (gap in metres between the rear-most visible body point and the structure):
   SUPPORTED    coverage >= 0.5 (structure within GAP_SUP = 0.25 m behind at >= half the trunk height)
   UNSUPPORTED  (gap >= GAP_UNSUP (0.45) or no candidates) and free-space probe seen through
   UNKNOWN      otherwise (in between, low coverage, or the space behind not observed)
   GAP_SUP = 0.25 m: rear-most visible point is about half a torso depth (0.10-0.15 m) in front of the real
   back, plus 2-3 cm range noise and clothing.  GAP_UNSUP = 0.45 m: a clear hand-width+ air gap.
"""
import numpy as np

TRUNK_H, LEG_H = 0.45, 0.35
GAP_SUP, GAP_UNSUP, FREE_DEPTH = 0.25, 0.45, 0.40
def near_person(P, H, frame, person, is_struct, radius=0.5):
    """(P, H, frame) of the person + all non-structure points within `radius` (xy) of them."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(P[person, :2]).query(P[:, :2])
    m = person | (~is_struct & (d <= radius))
    return P[m], H[m], frame[m]


def split_support(P, H, person_idx, objs, is_struct, grow_dist=None, max_top=1.15, max_len=1.8, min_top=TRUNK_H):
    """-> (person_mask, support_mask) over P.
    Person = the seed cluster grown by non-structure clusters that scan-line gaps can explain: within
    grow_dist (default 1.5 x the clustering link distance at the person's range, ~0.13 m at 3.5 m), no larger
    than the seed itself, and the union still person-sized (top <= 1.15 m, horizontal extent <= 1.8 m).
    Sparse lines can split one body into legs + trunk, and a body part must never count as support; but
    nearby clutter (a fence's low edge) must not be absorbed either.
    Support = structure points (walls, tall columns: trees, posts, vehicles) + remaining separate objects that
    reach trunk height (top >= TRUNK_H), are >= 0.20 m wide and have >= 100 points.
    Limitation: an object pressed against the body (backpack) is absorbed into the person."""
    from scipy.spatial import cKDTree
    from .detect3d import link_distance
    person = np.zeros(len(P), bool)
    person[person_idx] = True
    if grow_dist is None:
        grow_dist = 1.5 * float(np.median(link_distance(P[person_idx])))
    seed_n = len(person_idx)
    absorbed = True
    others = [o for o in objs if not np.array_equal(o["idx"], person_idx)]
    while absorbed:
        absorbed = False
        tree = cKDTree(P[person])
        for o in others:
            if person[o["idx"][0]]:
                continue
            if o["n"] <= seed_n and tree.query(P[o["idx"]], k=1)[0].min() <= grow_dist:
                trial = person.copy()
                trial[o["idx"]] = True
                xy = P[trial, :2]
                ext = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))
                if np.percentile(H[trial], 98) <= max_top and ext <= max_len:
                    person = trial
                    absorbed = True
                    break
    support = is_struct.copy()
    for o in others:
        if person[o["idx"][0]]:
            continue
        if o["top"] >= min_top and min(o["length"], o["width"]) >= 0.20 and o["n"] >= 100:
            support[o["idx"]] = True
    support &= ~person
    return person, support


# horizontal body-to-structure distance per trunk slice: the LiDAR sees the body's front/side surface, which
# is up to ~half a torso depth (0.10-0.15 m) from the contact; + 2-3 cm range noise + 4 cm line spacing
CONTACT_SUP, CONTACT_UNSUP = 0.20, 0.40


def body_frame(P, H):
    trunk, legs = H >= TRUNK_H, H <= LEG_H
    out = dict(ok=False)
    if trunk.sum() < 20:
        out["reason"] = "no trunk points above 0.45 m"
        return out
    tc = P[trunk, :2].mean(0)
    b, src = None, "legs"
    if legs.sum() >= 20:
        v = tc - P[legs, :2].mean(0)
        if np.linalg.norm(v) >= 0.15:
            b = v / np.linalg.norm(v)
    if b is None:
        b = tc / np.linalg.norm(tc)              # away from the sensor
        src = "b_from_ray"
    lat = np.array([-b[1], b[0]])
    a_b = (P[trunk, :2] - tc) @ b
    a_l = (P[trunk, :2] - tc) @ lat
    half_w = 0.5 * (np.percentile(a_l, 95) - np.percentile(a_l, 5))
    out.update(ok=True, b=b, lat=lat, tc=tc, src=src, s_back=float(np.percentile(a_b, 95)),
               half_w=float(max(half_w, 0.15)), top=float(np.percentile(H, 98)),
               legs_to_trunk=float(np.linalg.norm(tc - P[legs, :2].mean(0))) if legs.sum() >= 20 else np.nan)
    return out


def stability(Pp, Hp, frame, min_pts=15):
    """Per-frame body height (90th pct - the 98th jumps with a few stray returns) and centroid of the person
    inside the window.
    -> (top_range_m, centroid_shift_m) or (None, None) if fewer than 3 usable frames."""
    tops, cs = [], []
    for f in np.unique(frame):
        m = frame == f
        if m.sum() >= min_pts:
            tops.append(np.percentile(Hp[m], 90))
            cs.append(Pp[m, :2].mean(0))
    if len(tops) < 3:
        return None, None
    cs = np.array(cs)
    return float(np.ptp(tops)), float(np.max(np.linalg.norm(cs - np.median(cs, 0), axis=1)))


# measured on the still person (bags 2/3): centroid within 0.4-1.2 cm per frame, but the p90 height still
# jumps 6-8 cm between frames (the Blickfeld alternates scan lines) - so height only catches standing up
# (33 cm at bag1 26 s); real shifting in bag 1 moves the centroid 5-19 cm
MOVE_TOP, MOVE_XY = 0.15, 0.04          # m: p90 height range / centroid shift within the window = moving

# TRIAGE ADDITION (not in the research copy): a support lower than TRUNK_H right behind the hips (a box, a low
# step) is welded into the person cluster and lies below the contact band, so the trunk-band probe sees empty
# space above it and called it UNSUPPORTED (oct17 / oct17_1 / oct17_2: 49 of 49 windows wrong).  UNSUPPORTED now
# also needs the low band behind the hips [LOW_H, TRUNK_H] seen through by >= low_min rays; otherwise UNKNOWN.
# The body often hides that band from a frontal LiDAR, so some real UNSUPPORTED become UNKNOWN (the safe side).
LOW_H, LOW_SEEN_MIN = 0.15, 30
# TRIAGE ADDITION: support from ANY side counts (any_dir: the research rule ignored structure > 0.15 m in front of
# the trunk centre), and contact is measured from CONTACT_LO (an armrest, a box beside the hips) instead of TRUNK_H.
CONTACT_LO = 0.30


def support_check(Pp, Hp, Po, Ho, all_far=None, hfun=None, frame=None, near=None, low_min=LOW_SEEN_MIN,
                  any_dir=True, contact_lo=CONTACT_LO):
    """Pp/Hp: person points + heights; Po/Ho: structure/other non-ground points + heights; all_far: every
    return of the window (free-space test); hfun: height-above-ground function.  -> dict(decision, ...).

    Contact measure (independent of exactly which way the person faces):
      for each 5 cm height slice of the trunk band [TRUNK_H, top]:
        contact = horizontal distance from the body's points in the slice to the nearest structure point in
                  the same slice (+-5 cm), 2nd-nearest pair to ignore a single stray return; structure points
                  more than 0.15 m IN FRONT of the trunk centre (along the facing direction) are ignored
      coverage = share of slices with contact <= CONTACT_SUP
    SUPPORTED   coverage >= 0.5
    UNSUPPORTED share of slices with contact >= CONTACT_UNSUP (or no structure) >= 0.8, and the space behind
                the trunk was seen through by the LiDAR (free-space probe), and (low_min, triage addition) the
                low band behind the hips too - low_min None / 0 = off (the research rule)
    UNKNOWN     otherwise"""
    if frame is not None:
        # movement is checked on the person AND every non-structure point within 0.5 m of them (`near` =
        # (P, H, frame)): a person getting up can split into two clusters, each of which looks still
        dtop, dxy = stability(*(near if near is not None else (Pp, Hp, frame)))
        if dtop is not None and (dtop > MOVE_TOP or dxy > MOVE_XY):
            return dict(decision="MOVING", reason=f"person moving in the window (body height range {dtop:.2f} m, "
                                                 f"centroid shift {dxy:.2f} m) - not judged",
                        top_range_m=round(dtop, 3), centroid_shift_m=round(dxy, 3))
    F = body_frame(Pp, Hp)
    if not F["ok"]:
        return dict(decision="UNKNOWN", reason=F["reason"])
    b, tc, top = F["b"], F["tc"], F["top"]
    not_front = np.ones(len(Po), bool) if any_dir else ((Po[:, :2] - tc) @ b) >= -0.15
    near_xy = np.linalg.norm(Po[:, :2] - tc, axis=1) <= 1.5
    S, SH = Po[not_front & near_xy, :2], Ho[not_front & near_xy]
    edges = np.arange(contact_lo, top + 1e-6, 0.05)
    contact = []
    from scipy.spatial import cKDTree
    for lo, hi in zip(edges[:-1], edges[1:]):
        body = Pp[(Hp >= lo) & (Hp < hi), :2]
        st = S[(SH >= lo - 0.05) & (SH < hi + 0.05)]
        if len(body) == 0:
            contact.append(np.nan)
            continue
        if len(st) < 2:
            contact.append(np.inf)
            continue
        dd, _ = cKDTree(st).query(body, k=2)
        contact.append(float(np.sort(dd[:, 1])[0]) if len(body) else np.inf)
    contact = np.array(contact if contact else [np.nan])
    valid = ~np.isnan(contact)
    cov = float((contact[valid] <= CONTACT_SUP).mean()) if valid.any() else 0.0
    far = float((contact[valid] >= CONTACT_UNSUP).mean()) if valid.any() else 0.0
    fin = contact[valid & np.isfinite(contact)]
    res = dict(back_from=F["src"], top_m=round(top, 2), range_m=round(float(np.linalg.norm(tc)), 2),
               legs_to_trunk_m=round(F["legs_to_trunk"], 2) if np.isfinite(F["legs_to_trunk"]) else None,
               contact_median_m=round(float(np.median(fin)), 3) if len(fin) else None,
               contact_min_m=round(float(fin.min()), 3) if len(fin) else None,
               coverage=round(cov, 2), slices=int(valid.sum()))
    seen = probe_seen(all_far, hfun, tc, b, F["lat"], F["s_back"], F["half_w"], top) if all_far is not None else None
    res["probe_rays_through"] = seen
    low_ok = True
    if low_min and cov < 0.5 and far >= 0.8 and seen is not None and seen >= 20:
        seen_low = probe_seen(all_far, hfun, tc, b, F["lat"], F["s_back"], F["half_w"], TRUNK_H, h_lo=LOW_H)
        res["probe_low_rays_through"] = seen_low
        low_ok = seen_low >= low_min
    if cov >= 0.5:
        res["decision"] = "SUPPORTED"
    elif far >= 0.8 and seen is not None and seen >= 20 and low_ok:
        res["decision"] = "UNSUPPORTED"
    elif not low_ok:
        res["decision"] = "UNKNOWN"
        res["reason"] = (f"nothing behind above {TRUNK_H} m, but the space behind the hips ({LOW_H}-{TRUNK_H} m) "
                         f"was not seen ({res['probe_low_rays_through']} rays < {low_min}): a low support could hide there")
    else:
        res["decision"] = "UNKNOWN"
        res["reason"] = ("contact on < half the trunk height" if cov > 0 else
                         "space behind not observed" if far >= 0.8 else "structure at an in-between distance")
    return res


def probe_seen(Pall, hfun, tc, b, lat, s_back, half_w, top, n_samples=12, h_lo=TRUNK_H):
    """Count returns whose ray from the sensor (origin) passes through the probe box behind the trunk
    and ends at least 0.1 m beyond it.  Sampled along each ray at n_samples points (box is small).
    Box height [h_lo, top]: the trunk band by default; the low band behind the hips with h_lo=LOW_H, top=TRUNK_H."""
    P = Pall[:, :3]
    r = np.linalg.norm(P, axis=1)
    c_b0, c_b1 = s_back + 0.10, s_back + FREE_DEPTH            # leave 10 cm for the hidden back itself
    centre = tc + b * (0.5 * (c_b0 + c_b1))
    far = r > np.linalg.norm(centre) + 0.1
    P, r = P[far], r[far]
    if len(P) == 0:
        return 0
    cnt = np.zeros(len(P), bool)
    for f in np.linspace(0.0, 1.0, n_samples):
        # points along the ray at distances spanning the probe box's range
        d = np.linalg.norm(centre) + (f - 0.5) * (FREE_DEPTH + 2 * half_w)
        X = P * (d / r)[:, None]
        rel = X[:, :2] - tc
        ab, al = rel @ b, rel @ lat
        hx = hfun(X)
        inside = (ab >= c_b0) & (ab <= c_b1) & (np.abs(al) <= half_w) & (hx >= h_lo) & (hx <= top)
        cnt |= inside
    return int(cnt.sum())
