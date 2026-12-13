"""Person + support-structure detection in a levelled, accumulated LiDAR cloud (no camera).

Pipeline (all metric, gravity-aligned via the LiDAR IMU):
  1. height above the local ground (scene.ground_grid); non-ground = h > NG_H
  2. structures = vertical planes (RANSAC, normal within 25 deg of horizontal, >= 1.0 m tall and >= 0.8 m
     long) + tall thin columns (poles/trees: occupied 0.15 m xy cells that rise above 1.3 m)
  3. remaining non-ground points -> Euclidean clusters (union-find on a voxel grid, link distance scaled
     with range so the Blickfeld's line spacing does not split a body)
  4. person candidates by 3D size: sitting  0.45 m <= top height <= 1.15 m, footprint 0.25-1.3 m
                                   lying    top <= 0.50 m, long side 1.0-2.1 m
                                   standing 1.30-2.05 m, footprint <= 0.9 m
"""
import numpy as np

NG_H = 0.10                      # m above local ground = non-ground


# ---------------------------------------------------------------- planes

def fit_plane(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    return n, -n @ c


def vertical_planes(P, rng, thr=0.04, iters=600, min_inl=300, max_planes=6, max_tilt_deg=25.0):
    """Iterative RANSAC for near-vertical planes.  -> list of dict(n, d, idx, extent_h, extent_l)."""
    planes, left = [], np.arange(len(P))
    cos_max = np.sin(np.radians(max_tilt_deg))            # |n_z| <= sin(25 deg)
    for _ in range(max_planes):
        if len(left) < min_inl:
            break
        Q = P[left]
        best, best_cnt = None, 0
        for _ in range(iters):
            a, b, c = Q[rng.choice(len(Q), 3, replace=False)]
            n = np.cross(b - a, c - a)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            if abs(n[2]) > cos_max:
                continue
            cnt = int((np.abs(Q @ n - n @ a) < thr).sum())
            if cnt > best_cnt:
                best, best_cnt = (n, -n @ a), cnt
        if best is None or best_cnt < min_inl:
            break
        n, d = best
        inl = np.abs(Q @ n + d) < thr
        n, d = fit_plane(Q[inl])
        if abs(n[2]) > cos_max:
            break
        inl = np.abs(Q @ n + d) < thr
        # keep only the largest connected run along the plane (a plane can chain unrelated objects)
        idx = left[inl]
        t = np.cross(n, [0, 0, 1.0])
        t /= np.linalg.norm(t)
        s = P[idx] @ t
        order = np.argsort(s)
        gaps = np.flatnonzero(np.diff(s[order]) > 0.30)
        segs = np.split(order, gaps + 1)
        seg = max(segs, key=len)
        idx = idx[seg]
        # a wall is vertical at every point along it: keep only 10 cm stretches whose inliers form a column
        # >= 0.6 m tall (drops low things that merely lie in the same plane, e.g. legs along a tree's flank)
        sb = np.floor(P[idx] @ t / 0.10).astype(int)
        keep = np.zeros(len(idx), bool)
        for v in np.unique(sb):
            mm = sb == v
            if np.ptp(P[idx[mm], 2]) >= 0.6:
                keep |= mm
        dropped = idx[~keep]
        idx = idx[keep]
        if len(idx) < min_inl:
            left = np.setdiff1d(left, idx)
            continue
        ext_l = float(np.ptp(P[idx] @ t))
        ext_h = float(np.percentile(P[idx, 2], 98) - np.percentile(P[idx, 2], 2))
        if len(idx) < min_inl or ext_l < 0.8:
            left = np.setdiff1d(left, idx)
            continue
        planes.append(dict(n=n, d=d, idx=idx, t=t, extent_l=ext_l, extent_h=ext_h))
        left = np.setdiff1d(left, idx)
    return planes


# ---------------------------------------------------------------- clustering

def clusters(P, link):
    """Euclidean clustering: points closer than `link` (scalar or per-point array; a pair links if it is
    within the smaller of the two) are connected; labels = connected components."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if len(P) == 0:
        return np.zeros(0, int)
    link = np.broadcast_to(np.asarray(link, float), (len(P),))
    pairs = cKDTree(P).query_pairs(r=float(link.max()), output_type="ndarray")
    if len(pairs):
        dist = np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1)
        pairs = pairs[dist <= np.minimum(link[pairs[:, 0]], link[pairs[:, 1]])]
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P))) if len(pairs) \
        else coo_matrix((len(P), len(P)))
    return connected_components(g, directed=False)[1]


def link_distance(P, h_spacing_deg=0.4, v_spacing_deg=0.62, factor=2.5, floor=0.07):
    """Neighbour spacing on a surface grows with range r: about r * angle.  Link = factor x the larger
    (vertical) line spacing, at least `floor` m."""
    r = np.linalg.norm(P[:, :3], axis=1)
    return np.maximum(floor, factor * r * np.radians(max(h_spacing_deg, v_spacing_deg)))


# ---------------------------------------------------------------- shape of an object

def describe(P, H):
    """3D size of a cluster: top height above ground, footprint (PCA on xy), centroid."""
    xy = P[:, :2]
    c = xy.mean(0)
    if len(P) >= 3:
        ev, evec = np.linalg.eigh(np.cov((xy - c).T))
        major = evec[:, 1]
    else:
        major = np.array([1.0, 0])
    a = (xy - c) @ major
    b = (xy - c) @ np.array([-major[1], major[0]])
    return dict(n=len(P), top=float(np.percentile(H, 98)), bottom=float(np.percentile(H, 2)),
                length=float(np.percentile(a, 98) - np.percentile(a, 2)),
                width=float(np.percentile(b, 98) - np.percentile(b, 2)),
                cx=float(c[0]), cy=float(c[1]), range=float(np.hypot(*c)), major=major)


def person_class(s):
    top, L, W = s["top"], s["length"], s["width"]
    if 1.30 <= top <= 2.05 and L <= 0.9:
        return "standing"
    if 0.45 <= top <= 1.15 and 0.25 <= L <= 1.3 and s["bottom"] <= 0.25:
        return "sitting"
    if top <= 0.50 and 1.0 <= L <= 2.1 and s["bottom"] <= 0.20:
        return "lying"
    return None


# ---------------------------------------------------------------- structures (walls, trees, posts)

TALL_H = 1.20        # a person sitting on the ground never reaches this (seated head height ~0.85-1.0 m)


def tall_columns(P, H, cell=0.10, tall_h=TALL_H, min_tall_pts=3, dilate=True):
    """Points in xy cells (cell x cell m) that contain >= min_tall_pts returns above tall_h: trees, posts,
    walls, standing people.  Tall cells are dilated by one cell so a trunk's sloped flanks are included."""
    C = np.floor(P[:, :2] / cell).astype(np.int64)
    cells, cnt = np.unique(C[H > tall_h], axis=0, return_counts=True)
    cells = cells[cnt >= min_tall_pts]
    if len(cells) == 0:
        return np.zeros(len(P), bool)
    off = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]) if dilate else np.zeros((1, 2), int)
    grown = np.unique((cells[:, None, :] + off[None]).reshape(-1, 2), axis=0)
    base = C.min(0) - 2
    span = C.max(0) - base + 3
    code = lambda X: (X[:, 0] - base[0]) * span[1] + (X[:, 1] - base[1])  # noqa: E731
    g = grown[(grown >= base).all(1) & (grown < base + span).all(1)]
    return np.isin(code(C), code(g))


def posture_from_shape(s):
    """Seated: 0.55 <= top <= 1.15 m with a low part (legs/buttocks) near the ground.
    Lying: top <= 0.55 m and >= 0.9 m long.  Otherwise None (not a person-sized shape)."""
    top, L, W = s["top"], max(s["length"], s["width"]), min(s["length"], s["width"])
    if s["n"] < 150 or s["bottom"] > 0.25 or W < 0.18:      # thin things (fence, board edge) are not bodies
        return None
    if 0.55 <= top <= 1.15 and 0.30 <= L <= 1.6:
        return "sitting"
    if top < 0.55 and 0.9 <= L <= 2.1:
        return "lying"
    return None
