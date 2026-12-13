"""segment() from sitting_support/lidar3d/analyze.py (analyze.py itself pulls in matplotlib), plus one TRIAGE ADDITION
(rough=True; rough=False = the research segment() unchanged):

  ROUGH SURFACES  an object too big to be one person (long side > BIG_L, top > BIG_TOP) is a car, a low wall, a
                  hedge ... with whoever touches it welded on.  Search it again for surfaces with a looser fit than
                  a wall (ROUGH_THR, tilt up to ROUGH_TILT, up to 3 faces: a car corner) and make them structure.
                  What is left is re-clustered; a part that sticks out of the surfaces by >= PROTRUDE (a person
                  sitting against a car) is an object again, a part that does not is surface too.  A leftover that is
                  still too big and fits no surface (very uneven: a bush, a pile) becomes structure as a whole.
  Found on oct17_4 / oct17_5: a person sitting against a car (body ~1.05 m high, curved, so neither a wall nor
  above TALL_H) came out as one 3.3 m object -> no person; car pieces passed as the person."""
import numpy as np

from .detect3d import (NG_H, TALL_H, clusters, describe, link_distance, posture_from_shape,  # noqa: F401
                       tall_columns, vertical_planes)

BIG_L, BIG_TOP = 1.6, 0.5           # m: longer than any seated person (detect3d sitting: <= 1.6 m)
ROUGH_THR, ROUGH_TILT = 0.08, 40.0  # m off the surface / deg from vertical (car sides bulge, bonnets slope)
PROTRUDE = 0.20                     # m: a body sticks out of what it leans on by at least this much


def _big(s):
    return max(s["length"], s["width"]) > BIG_L and s["top"] > BIG_TOP


def _rough_split(P, Hn, part, rng, is_struct, rough):
    """Big object -> its rough surfaces become structure; -> the parts left that stick out of them."""
    planes = vertical_planes(P[part], rng, thr=ROUGH_THR, min_inl=150, max_planes=3, max_tilt_deg=ROUGH_TILT)
    if not planes:
        is_struct[part] = True                         # very uneven and too big for a person: all of it supports
        rough.append(dict(kind="irregular", idx=part))
        return []
    inl = np.zeros(len(part), bool)
    for p in planes:
        inl[p["idx"]] = True
        rough.append(dict(kind="surface", idx=part[p["idx"]], n=p["n"], d=p["d"]))
    is_struct[part[inl]] = True
    rem = part[~inl]
    if len(rem) == 0:
        return []
    lab = clusters(P[rem], link_distance(P[rem]))
    out = []
    for j in np.unique(lab):
        sub = rem[lab == j]
        dist = np.min([np.abs(P[sub] @ p["n"] + p["d"]) for p in planes], axis=0)
        s_ = describe(P[sub], Hn[sub]) if len(sub) >= 30 else None
        if s_ is not None and _big(s_):
            is_struct[sub] = True                      # still too big, no surface: uneven -> structure
            rough.append(dict(kind="irregular", idx=sub))
        elif np.percentile(dist, 90) < PROTRUDE:
            is_struct[sub] = True                      # flush with the surface: part of the car / wall
        else:
            out.append(sub)
    return out


def segment(Q, h, roi, seed=0, rough=True):
    """-> dict with non-ground points, structure planes, object clusters + descriptions."""
    H = h(Q)
    m = (Q[:, 0] > 0.5) & (np.hypot(Q[:, 0], Q[:, 1]) < roi) & (H > NG_H) & (H < 3.0)
    P, Hn = Q[m, :3], H[m]
    frame = Q[m, 6].astype(int) if Q.shape[1] > 6 else np.zeros(len(P), int)
    rng = np.random.default_rng(seed)
    planes = vertical_planes(P, rng)
    # keep only real walls: >= 1.0 m tall
    walls = [p for p in planes if p["extent_h"] >= 1.0]
    is_wall = np.zeros(len(P), bool)
    for p in walls:
        is_wall[p["idx"]] = True
    rest = np.flatnonzero(~is_wall)
    lab = clusters(P[rest], link_distance(P[rest]))
    is_struct = is_wall.copy()
    objs, rough_found = [], []
    for k in np.unique(lab):
        idx = rest[lab == k]
        if (Hn[idx] > TALL_H).sum() >= 3:
            # an object rising above 1.2 m (tree, post, standing person, or a person touching a tree):
            # points in the same 10 cm columns as the tall returns are structure; re-cluster the rest
            tall = tall_columns(P[idx], Hn[idx], dilate=False)
            is_struct[idx[tall]] = True
            sub = idx[~tall]
            if len(sub) == 0:
                continue
            lab2 = clusters(P[sub], link_distance(P[sub]))
            parts = [sub[lab2 == j] for j in np.unique(lab2)]
        else:
            parts = [idx]
        if rough:
            split = []
            for part in parts:
                if len(part) >= 30 and _big(describe(P[part], Hn[part])):
                    split += _rough_split(P, Hn, part, rng, is_struct, rough_found)
                else:
                    split.append(part)
            parts = split
        for part in parts:
            if len(part) < 30:
                continue
            s_ = describe(P[part], Hn[part])
            s_["idx"], s_["cls"] = part, posture_from_shape(s_)
            objs.append(s_)
    return dict(P=P, H=Hn, walls=walls, objs=objs, is_struct=is_struct, frame=frame, rough=rough_found)
