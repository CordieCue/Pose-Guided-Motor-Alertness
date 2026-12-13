"""Slight-motion test: pose_eval/motion2.py SlightMotionDetector with its frame constants converted to seconds.

motion2 was tuned at 30 fps with baselines k = 1, 10, 30 frames (1/30, 1/3, 1 s), px thresholds 0.17 / 0.95 / 1.3
and a camera gate of 1 px/frame.  At another rate the baselines are kept in SECONDS, the thresholds are
interpolated (log time gap) and the gate is scaled to the same px/s - exactly research/pose_fps_study.py
motion_params(fps), which is what the frame-rate study validated (10 fps and up: same verdicts on the labelled
clips; 1.4 cm twitches 96 % caught at 10 fps, 0-1 % false alarms)."""
import cv2
import numpy as np

from pose_eval.motion2 import DEFAULTS as M_DEFAULTS
from pose_eval.motion2 import JOINTS, FrameResult, SlightMotionDetector, _Flow, camera_affine, keypoint_flow

T_BASE = np.array([1 / 30, 1 / 3, 1.0])
T_THR = np.array([0.17, 0.95, 1.3])


def thr_for_gap(dt):
    return float(np.interp(np.log(dt), np.log(T_BASE), T_THR))


def motion_params(fps, overrides=None, fast=False):
    """fast=False: exactly what the frame-rate study validated (strides 1 below 30 fps).
    fast=True: + strides kept in seconds like the deployed 30 fps (1, 3, 5) = every 1/30, 1/10, 1/6 s, and the
    camera motion estimated once per frame at cam_scale (see FastSlightMotionDetector)."""
    if abs(fps - 30) < 0.5:
        p = dict(M_DEFAULTS)                                  # exactly the tuned 30 fps configuration
    else:
        ks = sorted({1} | {max(1, int(round(t * fps))) for t in T_BASE})
        p = {**M_DEFAULTS, "ks": tuple(ks), "strides": tuple(1 for _ in ks),
             "thr_px": {k: thr_for_gap(k / fps) for k in ks}, "cam_gate": M_DEFAULTS["cam_gate"] * 30.0 / fps}
    if fast:
        stride_s = {k: s_ / 30.0 for k, s_ in zip(M_DEFAULTS["ks"], M_DEFAULTS["strides"])}   # 1->1/30 s, ...
        base_s = dict(zip(M_DEFAULTS["ks"], T_BASE))
        st = []
        for k in p["ks"]:
            near = min(base_s, key=lambda k30: abs(np.log(base_s[k30]) - np.log(k / fps)))
            st.append(max(1, int(np.floor(stride_s[near] * fps + 0.5))))
        p = {**p, "strides": tuple(st), "cam_scale": 0.5}
    return {**p, **(overrides or {})}


class FastSlightMotionDetector(SlightMotionDetector):
    """motion2.SlightMotionDetector with the camera motion estimated ONCE per frame.

    The original estimates the camera similarity separately for every baseline k (corner detection on the full
    1280 px frame each time: ~60 % of its run time).  Here the frame-to-frame similarity is estimated once, on the
    frame scaled by cam_scale (0.5), and the one for baseline k is the product of the last k frame-to-frame ones.
    Remaining global error is removed by motion2's own background-ring median subtraction.  Everything else
    (flow, crop, ring, thresholds, 2-of-3 rule, camera gate) is motion2 unchanged.
    tools/validate_fast_motion.py compares it with the original on the labelled clips and the injection test."""

    def __init__(self, fps, params=None):
        super().__init__(fps, params)
        from collections import deque
        self.A = deque(maxlen=self.kmax)                      # frame-to-frame 3x3 camera transforms
        self.small = deque(maxlen=2)
        self.small_hist = deque(maxlen=self.kmax + 1)        # small frames aligned with self.frames

    def _cam(self, g_prev_small, g_small, box):
        sc = self.p.get("cam_scale", 1.0)
        m = camera_affine(g_prev_small, g_small, None if box is None else box * sc)
        m = m.copy()
        m[:, 2] /= sc
        return m

    def _compose(self, k):
        M = np.eye(3)
        for a in list(self.A)[-k:]:
            M = np.vstack([a, [0, 0, 1]]) @ M
        return M[:2]

    def update(self, frame, box, kps, kconf):
        p = self.p
        s = min(1.0, p["max_side"] / max(frame.shape[:2])) if p["max_side"] else 1.0
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if s < 1:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        sc = p.get("cam_scale", 1.0)
        gs = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else g
        ok = box is not None and np.all(np.isfinite(box))
        res = FrameResult()
        m1 = None
        if self.frames:
            m1 = self._cam(self.small[-1], gs, np.asarray(box, float) * s if ok else None)
            self.A.append(m1)
            h, w = g.shape
            c = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
            self.cam.append(float(np.linalg.norm(c @ m1[:, :2].T + m1[:, 2] - c, axis=1).max() / s))
        self.small.append(gs)
        self.small_hist.append(gs)
        if not ok:
            self.run = 0
            self.frames.append((g, None))
            self.d1.append(np.full((17, 2), np.nan))
            self._finish(res)
            return res
        box = np.asarray(box, float) * s
        kps = np.asarray(kps, float) * s
        self.body.append(max(box[2] - box[0], box[3] - box[1]))
        bl = float(np.median(self.body))
        self.run += 1
        self.frames.append((g, box))
        best = (0.0, "", 0)
        judged = False
        for k, stride in zip(p["ks"], p["strides"]):
            cam_moving = p["cam_gate"] is not None and len(self.cam) >= k and max(list(self.cam)[-k:]) > p["cam_gate"]
            if self.run <= k + p["settle"] or len(self.frames) <= k or self.t % stride or cam_moving:
                if k == 1:
                    self.d1.append(np.full((17, 2), np.nan))
                continue
            judged = True
            g0 = self.frames[-1 - k][0]
            if k == 1:
                cam = m1
            elif p.get("cam_long", "full") == "chain":
                cam = self._compose(k)
            elif p.get("cam_long", "full") == "small":
                cam = self._cam(self.small_hist[-1 - k], gs, box)
            else:                                             # full: motion2's own estimate (full frame)
                cam = None
            d, rq = keypoint_flow(g0, g, box, kps, kconf, self.flow, bl, p["margin"], p["kp_conf"], cam=cam)
            d, rq = d / s, rq / s
            if k == 1:
                self.d1.append(d)
                mag = np.linalg.norm(d, axis=1)
            else:
                acc = np.nansum(np.stack(list(self.d1)[-k:]), 0) if len(self.d1) >= k else np.full((17, 2), np.nan)
                mag = np.fmin(np.linalg.norm(d, axis=1), np.linalg.norm(acc, axis=1))
            mag = np.where(np.isfinite(mag), mag - (rq if np.isfinite(rq) else 0.0), -np.inf)
            j = int(np.argmax(mag))
            self.hist[k].append(mag[j] / p["thr_px"][k])
            h = sorted(self.hist[k], reverse=True)
            sc_ = h[p["need"] - 1] if len(h) >= p["need"] else 0.0
            if sc_ > best[0]:
                best = (float(sc_), JOINTS[j], k)
        res.score, res.joint, res.k = best
        res.moving = res.score > 1.0
        res.judged = judged
        self._finish(res)
        return res


class ParallelSlightMotionDetector(SlightMotionDetector):
    """motion2.SlightMotionDetector with its baselines' optical flows computed AT THE SAME TIME (teleops 2026-10-21).

    Per frame the original runs keypoint_flow once per judged baseline k (a full-frame camera estimate + DIS on the
    person's crop), one after another: ~0.15 s each on the Orin at 1280 px with a casualty close to the camera, so
    3 baselines at 11.7 fps took ~0.5 s a frame - far behind the camera, and the motor result waited ~100 s for the
    queue to drain.  Here those calls run on their own threads (OpenCV releases the GIL; one DIS object per k), and
    everything that depends on their order (d1, hist, the score) is done after, in k order, exactly as the original:
    the same numbers, frame for frame (tests/motion_parallel_check.py)."""

    def __init__(self, fps, params=None):
        super().__init__(fps, params)
        from concurrent.futures import ThreadPoolExecutor
        self.flows = {k: _Flow(self.p["flow"]) for k in self.p["ks"]}
        self.kpool = ThreadPoolExecutor(max_workers=len(self.p["ks"]), thread_name_prefix="motion-k")

    def close(self):
        self.kpool.shutdown(wait=True)

    def update(self, frame, box, kps, kconf):
        p = self.p
        s = min(1.0, p["max_side"] / max(frame.shape[:2])) if p["max_side"] else 1.0
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if s < 1:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ok = box is not None and np.all(np.isfinite(box))
        res = FrameResult()
        m1 = None
        if self.frames:
            m1 = camera_affine(self.frames[-1][0], g, np.asarray(box, float) * s if ok else None)
            h, w = g.shape
            c = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
            self.cam.append(float(np.linalg.norm(c @ m1[:, :2].T + m1[:, 2] - c, axis=1).max() / s))
        if not ok:
            self.run = 0
            self.frames.append((g, None))
            self.d1.append(np.full((17, 2), np.nan))
            self._finish(res)
            return res
        box = np.asarray(box, float) * s
        kps = np.asarray(kps, float) * s
        self.body.append(max(box[2] - box[0], box[3] - box[1]))
        bl = float(np.median(self.body))
        self.run += 1
        self.frames.append((g, box))
        todo = []                                             # (k, the future of its flow, or None = not judged)
        for k, stride in zip(p["ks"], p["strides"]):
            cam_moving = p["cam_gate"] is not None and len(self.cam) >= k and max(list(self.cam)[-k:]) > p["cam_gate"]
            if self.run <= k + p["settle"] or len(self.frames) <= k or self.t % stride or cam_moving:
                todo.append((k, None))
                continue
            g0 = self.frames[-1 - k][0]
            todo.append((k, self.kpool.submit(keypoint_flow, g0, g, box, kps, kconf, self.flows[k], bl,
                                              p["margin"], p["kp_conf"], m1 if k == 1 else None)))
        best = (0.0, "", 0)
        judged = False
        for k, fut in todo:                                   # the original loop's bookkeeping, in k order
            if fut is None:
                if k == 1:
                    self.d1.append(np.full((17, 2), np.nan))
                continue
            judged = True
            d, rq = fut.result()
            d, rq = d / s, rq / s
            if k == 1:
                self.d1.append(d)
                mag = np.linalg.norm(d, axis=1)
            else:
                acc = np.nansum(np.stack(list(self.d1)[-k:]), 0) if len(self.d1) >= k else np.full((17, 2), np.nan)
                mag = np.fmin(np.linalg.norm(d, axis=1), np.linalg.norm(acc, axis=1))
            mag = np.where(np.isfinite(mag), mag - (rq if np.isfinite(rq) else 0.0), -np.inf)
            j = int(np.argmax(mag))
            self.hist[k].append(mag[j] / p["thr_px"][k])
            h = sorted(self.hist[k], reverse=True)
            sc = h[p["need"] - 1] if len(h) >= p["need"] else 0.0
            if sc > best[0]:
                best = (float(sc), JOINTS[j], k)
        res.score, res.joint, res.k = best
        res.moving = res.score > 1.0
        res.judged = judged
        self._finish(res)
        return res


class Motion:
    """Feed every processed frame from the start of the test; summary() over any frame range.

    threaded=True: update() only queues the frame; one worker thread runs the detector in order (OpenCV and
    numpy release the GIL), so the CPU optical flow overlaps the GPU pose / RTMW work of the same and the next
    frame.  update() then returns a Future of the row; summary() waits for the queue to drain."""

    def __init__(self, fps, overrides=None, fast=False, threaded=False, parallel=False):
        self.fps = fps
        self.fast = fast
        self.p = motion_params(fps, overrides, fast)
        par = parallel and not fast and not str(self.p["flow"]).startswith("raft")   # parallel: same numbers, faster
        self.det = (FastSlightMotionDetector if fast else ParallelSlightMotionDetector if par
                    else SlightMotionDetector)(fps, self.p)
        self.rows = []                                        # (moving, score, judged, joint, k) per frame
        self.ms = []                                          # detector time per frame
        self.pool = None
        self.futs = []
        if threaded:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motion")

    def _update(self, frame, pose):
        import time
        t0 = time.perf_counter()
        box = pose.get("box") if pose else None
        r = self.det.update(frame, box, pose["kps"] if pose else None, pose["conf"] if pose else None)
        self.ms.append((time.perf_counter() - t0) * 1000)
        row = (bool(r.moving), float(r.score), bool(r.judged), r.joint, int(r.k))
        self.rows.append(row)
        return row

    @property
    def n_frames(self):
        """Frames handed over so far (done or still queued)."""
        return getattr(self, "_n", 0)

    def update(self, frame, pose):
        self._n = getattr(self, "_n", 0) + 1
        if self.pool is None:
            return self._update(frame, pose)
        f = self.pool.submit(self._update, frame, pose)
        self.futs.append(f)
        return f

    def drain(self):
        for f in self.futs:
            if not f.cancelled():
                f.result()                                    # re-raises a worker exception here
        self.futs = []

    def cancel(self):
        """Drop the frames still waiting in the queue (the decision no longer needs them)."""
        for f in self.futs:
            f.cancel()
        self.cancelled = True

    def settle(self, deadline):
        """teleops casualty flow (2026-10-21): the frames checked by `deadline` (time.monotonic()) are kept, the ones
        still queued are dropped - the movement check is judged when the recording ends, never after a backlog
        (CASUALTY_FLOW_PLAN.md rule 4: it waited 105-208 s). -> (frames checked, frames dropped)."""
        import time
        for f in self.futs:                                  # one worker: the rows come in order
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                f.result(timeout=left)
            except Exception:                                # not done in time (or failed: summary() re-raises it)
                break
        dropped = sum(1 for f in self.futs if f.cancel())
        self.dropped = getattr(self, "dropped", 0) + dropped
        return len(self.rows), dropped

    def close(self):
        self.drain()
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
        if hasattr(self.det, "close"):
            self.det.close()

    def summary(self, a=0, b=None):
        self.drain()
        rows = self.rows[a:b]
        if not rows:
            return dict(moving=False, judged_frac=0.0, frames=0, moving_time_s=0.0, peak_score=0.0, peak_joint="",
                        peak_baseline_frames=0, peak_t_s=None, first_moving_t_s=None)
        mov = np.array([r[0] for r in rows])
        sc = np.array([r[1] for r in rows])
        jd = np.array([r[2] for r in rows])
        i = int(sc.argmax())
        first = int(np.argmax(mov)) if mov.any() else None
        return dict(moving=bool(mov.any()), judged_frac=round(float(jd.mean()), 3), frames=len(rows),
                    moving_time_s=round(float(mov.sum() / self.fps), 2), peak_score=round(float(sc[i]), 2),
                    peak_joint=rows[i][3], peak_baseline_frames=rows[i][4], peak_t_s=round(i / self.fps, 2),
                    first_moving_t_s=round(first / self.fps, 2) if first is not None else None)
