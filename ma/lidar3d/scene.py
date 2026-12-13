"""Shared scene utilities: load + level a time window, local ground model, height above ground.

Frames: LiDAR frame (x forward, y left, z up roughly).  `level()` rotates so +z = gravity-up from the
LiDAR's own IMU (mean accelerometer over the bag; the sensor is static in the windows we use).
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# windows where the sensor is static (IMU: bag2 is knocked at ~18 s)
STATIC = {"11oct_gate3_bag1": (0.0, 99.0), "11oct_gate3_bag2": (0.0, 17.8), "11oct_gate3_bag3": (0.0, 99.0),
          "12oct_gate4_bag3": (1.8, 99.0),            # 12oct_gate4_bag3: sensor bumped at ~1 s (IMU)
          "12oct_gate5_bag3": (1.0, 99.0)}            # 12oct_gate5_bag3: bumped in the first second


def load_bag(bag):
    return np.load(HERE / "data" / f"{bag}.npz")


def up_vector(d):
    g = d["imu_acc"].mean(0)
    # this IMU reports the gravity vector itself (z ~ -9.8 while the cloud's z axis points up)
    return -g / np.linalg.norm(g)


def level_R(up):
    z = up / np.linalg.norm(up)
    x = np.array([1.0, 0, 0]) - z[0] * z
    x /= np.linalg.norm(x)
    return np.vstack([x, np.cross(z, x), z])


def window(d, t0, t1, bag=None):
    """Points of all frames with t0 <= t < t1 (inside the static window), levelled. -> (N,6), n_frames"""
    lo, hi = STATIC.get(bag, (-1e9, 1e9))
    t = d["t"]
    idx = [i for i in range(len(t)) if max(t0, lo) <= t[i] < min(t1, hi)]
    if not idx:
        return np.zeros((0, 7)), 0
    P = np.vstack([np.column_stack([d[f"pts_{i}"], np.full(len(d[f"pts_{i}"]), k)]) for k, i in enumerate(idx)])
    R = level_R(up_vector(d))                     # columns: x y z intensity point_id time_offset frame
    Q = P.copy()
    Q[:, :3] = P[:, :3] @ R.T
    return Q, len(idx)


def ground_grid(Q, cell=0.4, xr=(0.5, 15.0), yr=(-10.0, 10.0), q=5, min_pts=8):
    """Local ground height per grid cell = q-th percentile of z, holes filled from neighbours, then a
    3x3 median.  Cells whose 'ground' sits far above the neighbourhood (a wall or person filling the whole
    cell) are replaced by the neighbourhood median.  Returns a function h(points) = height above ground."""
    nx, ny = int(np.ceil((xr[1] - xr[0]) / cell)), int(np.ceil((yr[1] - yr[0]) / cell))
    ix = ((Q[:, 0] - xr[0]) / cell).astype(int)
    iy = ((Q[:, 1] - yr[0]) / cell).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    G = np.full((nx, ny), np.nan)
    key = ix[ok] * ny + iy[ok]
    order = np.argsort(key)
    ks, zs = key[order], Q[ok, 2][order]
    bounds = np.flatnonzero(np.diff(ks)) + 1
    for k_arr, z_arr in zip(np.split(ks, bounds), np.split(zs, bounds)):
        if len(z_arr) >= min_pts:
            G[k_arr[0] // ny, k_arr[0] % ny] = np.percentile(z_arr, q)
    # reject cells far above a robust local plane fit (walls/people covering a cell)
    gx, gy = np.meshgrid(xr[0] + (np.arange(nx) + 0.5) * cell, yr[0] + (np.arange(ny) + 0.5) * cell, indexing="ij")
    for _ in range(2):
        F = G.copy()
        for i in range(nx):
            for j in range(ny):
                nb = G[max(0, i - 3):i + 4, max(0, j - 3):j + 4]
                nb = nb[np.isfinite(nb)]
                if len(nb) >= 4:
                    med = np.median(nb)
                    if not np.isfinite(G[i, j]) or G[i, j] > med + 0.15:
                        F[i, j] = med
        G = F
    fill = np.nanmedian(G) if np.isfinite(G).any() else 0.0
    G = np.where(np.isfinite(G), G, fill)

    def h(P):
        jx = np.clip(((P[:, 0] - xr[0]) / cell).astype(int), 0, nx - 1)
        jy = np.clip(((P[:, 1] - yr[0]) / cell).astype(int), 0, ny - 1)
        # bilinear would be nicer; nearest cell is within ~2 cm on our slopes (6 deg x 0.2 m)
        return P[:, 2] - G[jx, jy]
    return h, G, (gx, gy)
