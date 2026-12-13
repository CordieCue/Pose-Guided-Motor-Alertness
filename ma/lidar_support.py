"""Sitting SUPPORTED / UNSUPPORTED from the Blickfeld 3D LiDAR (support.method: lidar = triage.py --lidar).

The rule is sitting_support/lidar3d, copied unchanged into ma/lidar3d/ (README there: method, results, limits).
This file only feeds it: a background reader keeps the last lidar.buffer_s of point clouds + LiDAR IMU, and
check() judges the newest lidar.window_s of them - the rover is stopped at the casualty while the camera's
posture window runs, so this is the same moment the camera saw "sitting".
  live   open_feed(c)            ROS 2 subscriber (rclpy): lidar.cloud_topic, lidar.imu_topic, /tf_static
  test   open_feed(c, bag=BAG)   a recorded rosbag2 replayed in real time, looped (needs the `rosbags` package)
Both put frames in the same buffer with their arrival time, so check() runs the same code on either.

One window (as lidar3d/run_support.py): level with the IMU's gravity -> local ground (lidar.ground_s of frames)
-> walls / tall columns / clusters (segment) -> nearest SITTING-shaped cluster -> split_support -> support_check.
  SUPPORTED / UNSUPPORTED                      -> the answer
  MOVING / UNKNOWN / no sitting person found  -> the window before (up to lidar.windows)
  still nothing, or no LiDAR data             -> undecided: support.py applies lidar.fallback"""
import threading
import time
from collections import deque

import numpy as np

from .lidar3d.scene import ground_grid, level_R
from .lidar3d.segment import segment
from .lidar3d.support3d import CONTACT_LO, LOW_SEEN_MIN, near_person, split_support, support_check

DECIDED = {"SUPPORTED": "supported", "UNSUPPORTED": "unsupported"}


def cloud_to_array(m):
    """PointCloud2 (ROS or rosbags message) -> (N,6) x, y, z, intensity, point_id, point_time_offset.
    Same as lidar3d/bag_extract.py (copied: that file imports rosbags at the top)."""
    off = {f.name: f.offset for f in m.fields}
    raw = np.frombuffer(bytes(m.data), np.uint8).reshape(-1, m.point_step)
    f32 = lambda o: raw[:, o:o + 4].copy().view(np.float32).ravel()  # noqa: E731
    u32 = lambda o: raw[:, o:o + 4].copy().view(np.uint32).ravel()  # noqa: E731
    opt = lambda k: u32(off[k]).astype(np.float32) if k in off else np.zeros(len(raw), np.float32)  # noqa: E731
    a = np.column_stack([f32(off["x"]), f32(off["y"]), f32(off["z"]), opt("intensity"), opt("point_id"),
                         opt("point_time_offset")])
    return a[np.all(np.isfinite(a[:, :3]), axis=1) & (np.linalg.norm(a[:, :3], axis=1) > 0.05)]


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class LidarFeed:
    """The last buffer_s of clouds + IMU accelerations, stamped with time.monotonic() on arrival."""

    def __init__(self, c, name):
        self.c, self.name = c, name
        self.lock = threading.Lock()
        self.clouds, self.acc = deque(), deque()
        self.R_imu = np.eye(3)                   # IMU frame -> LiDAR frame (/tf_static lidar -> lidar_imu)
        self.n_clouds = 0
        self.error = None

    def add_cloud(self, pts, t=None):
        t = time.monotonic() if t is None else t
        with self.lock:
            self.clouds.append((t, pts))
            self.n_clouds += 1
            while self.clouds and self.clouds[0][0] < t - self.c["buffer_s"]:
                self.clouds.popleft()

    def add_imu(self, acc, t=None):
        t = time.monotonic() if t is None else t
        with self.lock:
            self.acc.append((t, acc))
            while self.acc and self.acc[0][0] < t - self.c["buffer_s"]:
                self.acc.popleft()

    def snapshot(self):
        with self.lock:
            return list(self.clouds), np.array([a for _, a in self.acc]).reshape(-1, 3), self.R_imu.copy()

    def status(self):
        clouds, acc, _ = self.snapshot()
        age = time.monotonic() - clouds[-1][0] if clouds else None
        return dict(source=self.name, clouds_received=self.n_clouds, clouds_buffered=len(clouds),
                    imu_buffered=len(acc), newest_age_s=None if age is None else round(age, 2), error=self.error)

    def wait(self, timeout):
        """Block until the first cloud arrives (or timeout s).  -> True if there is data."""
        t_end = time.monotonic() + timeout
        while self.n_clouds == 0 and self.error is None and time.monotonic() < t_end:
            time.sleep(0.05)
        return self.n_clouds > 0

    def close(self):
        pass

    # ------------------------------------------------------------------ the decision
    def check(self):
        """Judge the newest window(s).  -> dict(decision=SUPPORTED|UNSUPPORTED|UNDECIDED|NO_DATA, windows=[...])."""
        c = self.c
        tic = time.perf_counter()
        clouds, acc, R_imu = self.snapshot()
        res = self.status()
        if not clouds or res["newest_age_s"] > c["max_age_s"]:
            return dict(res, decision="NO_DATA", reason=("no LiDAR cloud received" if not clouds else
                        f"newest LiDAR cloud is {res['newest_age_s']} s old (> max_age_s {c['max_age_s']})")
                        + (f"; {self.error}" if self.error else ""))
        if len(acc) >= 5:
            g = (R_imu @ acc.T).T.mean(0)        # this IMU reports the gravity vector itself (lidar3d/scene.py)
            up = -g / np.linalg.norm(g)
        else:
            up = np.array([0.0, 0.0, 1.0])
            res["flag"] = "no LiDAR IMU - cloud not levelled (z taken as up)"
        R = level_R(up)
        t_end = clouds[-1][0] + 1e-6

        def window(t0, t1):
            sel = [p for t, p in clouds if t0 <= t < t1]
            if not sel:
                return np.zeros((0, 7)), 0
            P = np.vstack([np.column_stack([p, np.full(len(p), k)]) for k, p in enumerate(sel)])
            P[:, :3] = P[:, :3] @ R.T            # columns: x y z intensity point_id time_offset frame
            return P, len(sel)

        Qg, _ = window(t_end - c["ground_s"], t_end)
        h, _, _ = ground_grid(Qg)
        res["windows"] = []
        res["decision"] = "UNDECIDED"
        for k in range(int(c["windows"])):
            t1 = t_end - k * c["window_s"]
            Q, n = window(t1 - c["window_s"], t1)
            if n < c["min_frames"]:
                res["windows"].append(dict(window=k, decision="TOO_FEW_FRAMES", frames=n))
                break
            r = judge(Q, h, c)
            r.update(window=k, frames=n, age_s=round(time.monotonic() - t1, 2))
            res["windows"].append(r)
            if r["decision"] in DECIDED:
                res["decision"] = r["decision"]
                break
        res["compute_s"] = round(time.perf_counter() - tic, 2)
        return res


def judge(Q, h, c):
    """One levelled window (N,7) -> lidar3d decision dict (as run_support.py; the nearest sitting cluster).
    c: the lidar settings - roi_m, and the triage additions to the research rule (all off = the research rule):
    rough_surfaces (segment), any_direction + contact_from_m + low_free_min (support3d)."""
    roi = c["roi_m"]
    lo = c.get("contact_from_m", CONTACT_LO)
    S = segment(Q, h, roi, rough=c.get("rough_surfaces", True))
    sit = [o for o in S["objs"] if o["cls"] == "sitting"]
    if not sit:
        seen = sorted({o["cls"] for o in S["objs"] if o["cls"]})
        return dict(decision="NO_SITTING_PERSON", reason=f"no sitting-shaped cluster within {roi} m"
                    + (f" (seen: {', '.join(seen)})" if seen else ""), walls=len(S["walls"]))
    o = min(sit, key=lambda o: o["range"])
    pm, sm = split_support(S["P"], S["H"], o["idx"], S["objs"], S["is_struct"], min_top=lo)
    r = support_check(S["P"][pm], S["H"][pm], S["P"][sm], S["H"][sm], all_far=Q, hfun=h, frame=S["frame"][pm],
                      near=near_person(S["P"], S["H"], S["frame"], pm, S["is_struct"]),
                      low_min=c.get("low_free_min", LOW_SEEN_MIN), any_dir=c.get("any_direction", True), contact_lo=lo)
    r.update(person_at=f"fwd {o['cx']:.2f} lat {-o['cy']:.2f}", person_top=round(o["top"], 2), person_pts=o["n"],
             walls=len(S["walls"]))
    return r


# ---------------------------------------------------------------------- sources

class RosFeed(LidarFeed):
    """Live: rclpy subscriber spun in a daemon thread."""

    def __init__(self, c):
        super().__init__(c, f"ROS 2 {c['cloud_topic']}")
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import Imu, PointCloud2
        from tf2_msgs.msg import TFMessage
        self._own_init = not rclpy.ok()          # we started ROS here -> we shut it down in close()
        if self._own_init:
            rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("triage_lidar_support")
        self.node.create_subscription(PointCloud2, c["cloud_topic"], self._cloud, qos_profile_sensor_data)
        self.node.create_subscription(Imu, c["imu_topic"], self._imu, qos_profile_sensor_data)
        self.node.create_subscription(TFMessage, "/tf_static", self._tf,
                                      QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self._t = threading.Thread(target=self._spin, daemon=True)
        self._t.start()

    def _spin(self):
        try:
            self.ex.spin()
        except Exception as e:                   # shutdown
            self.error = f"ROS spin stopped: {e}"

    def _cloud(self, m):
        try:
            self.add_cloud(cloud_to_array(m))
        except Exception as e:
            self.error = f"bad PointCloud2: {e}"

    def _imu(self, m):
        a = m.linear_acceleration
        self.add_imu(np.array([a.x, a.y, a.z]))

    def _tf(self, m):
        for tr in m.transforms:
            if tr.header.frame_id == self.c["lidar_frame"] and tr.child_frame_id == self.c["imu_frame"]:
                q = tr.transform.rotation
                with self.lock:
                    self.R_imu = quat_to_R(q.x, q.y, q.z, q.w)

    def close(self):
        """Stop spinning and WAIT for the spin thread (as frame_sources.RosImageSource.close): a ROS thread still
        alive at exit makes the C++ runtime abort ("terminate called without an active exception")."""
        try:
            self.ex.shutdown()
            self._t.join(timeout=2)
            self.node.destroy_node()
            if self._own_init:
                self.rclpy.try_shutdown()
        except Exception:
            pass


class BagFeed(LidarFeed):
    """Test: a rosbag2 (the rover's recordings) replayed in real time from start_s, looped."""

    def __init__(self, c, bag, start_s=0.0):
        super().__init__(c, f"bag {bag} (replay from {start_s:g} s)")
        from pathlib import Path

        from rosbags.rosbag2 import Reader
        from rosbags.typesys import Stores, get_typestore
        ts = get_typestore(Stores.ROS2_HUMBLE)
        self.msgs = []                            # (t since bag start, kind, payload)
        with Reader(Path(bag)) as r:
            t0 = r.start_time
            for con, t, raw in r.messages():
                if con.topic == c["cloud_topic"]:
                    self.msgs.append(((t - t0) / 1e9, "cloud", cloud_to_array(ts.deserialize_cdr(raw, con.msgtype))))
                elif con.topic == c["imu_topic"]:
                    a = ts.deserialize_cdr(raw, con.msgtype).linear_acceleration
                    self.msgs.append(((t - t0) / 1e9, "imu", np.array([a.x, a.y, a.z])))
                elif con.topic == "/tf_static":
                    for tr in ts.deserialize_cdr(raw, con.msgtype).transforms:
                        if tr.header.frame_id == c["lidar_frame"] and tr.child_frame_id == c["imu_frame"]:
                            q = tr.transform.rotation
                            self.R_imu = quat_to_R(q.x, q.y, q.z, q.w)
        self.msgs.sort(key=lambda m: m[0])
        if not any(k == "cloud" for _, k, _ in self.msgs):
            raise RuntimeError(f"{bag}: no {c['cloud_topic']} messages")
        self.msgs = [m for m in self.msgs if m[0] >= start_s] or self.msgs
        self.stop = threading.Event()
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        first, span = self.msgs[0][0], self.msgs[-1][0] - self.msgs[0][0] + 0.1
        t_start = time.monotonic()
        lap = 0
        while not self.stop.is_set():
            for t, kind, payload in self.msgs:
                due = t_start + lap * span + (t - first)
                while not self.stop.is_set() and time.monotonic() < due:
                    time.sleep(max(0.0, min(0.02, due - time.monotonic())))
                if self.stop.is_set():
                    return
                (self.add_cloud if kind == "cloud" else self.add_imu)(payload)
            lap += 1

    def close(self):
        self.stop.set()


def open_feed(c, bag=None, start_s=0.0):
    """-> a running LidarFeed (live ROS 2, or a bag replay)."""
    return BagFeed(c, bag, start_s) if bag else RosFeed(c)
