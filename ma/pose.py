"""YOLO pose + ByteTrack + nearest-person lock, one frame at a time.

Same model call, tracker and lock as pose_eval/pose_eval/yolo_pose.py (YoloPoseEstimator.detect +
NearestPersonLock).  The lock is copied here because importing yolo_pose.py pulls in MOVEMENT/AlphaPose, which is
not needed on the rover; tools/selftest.py checks that both give the same target on saved clips."""
import time
from pathlib import Path

import numpy as np

from . import WEIGHTS


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nearest_score(boxes, img_h):
    """Higher = nearer: box diagonal (works for lying people too) + a bonus for a low box bottom."""
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    return np.hypot(w, h) / img_h + 0.5 * boxes[:, 3] / img_h


class NearestPersonLock:
    """Copy of pose_eval.yolo_pose.NearestPersonLock: pick the nearest person once, then keep their track ID.
    Re-selects after the target is missing lost_timeout_s; a re-ID'd target is kept by box overlap; someone
    else takes over only when switch_margin x nearer for switch_hold_s."""

    def __init__(self, fps, lost_timeout_s=1.0, switch_margin=1.5, switch_hold_s=2.0):
        self.lost_frames = lost_timeout_s * fps
        self.hold_frames = switch_hold_s * fps
        self.margin = switch_margin
        self.target, self.last_box, self.lost, self.challenger, self.hold = None, None, 0, None, 0
        self.switches = 0

    def update(self, boxes, ids, img_h):
        pick = None
        if len(boxes):
            near = nearest_score(boxes, img_h)
            if self.target is not None and self.target in ids:
                pick = int(np.where(ids == self.target)[0][0])
                best = int(near.argmax())
                if best != pick and near[best] > self.margin * near[pick]:
                    self.hold = self.hold + 1 if self.challenger == ids[best] else 1
                    self.challenger = ids[best]
                    if self.hold >= self.hold_frames:
                        pick, self.target, self.hold, self.challenger = best, ids[best], 0, None
                        self.switches += 1
                else:
                    self.hold, self.challenger = 0, None
            elif self.target is not None and self.last_box is not None and self.lost < self.lost_frames:
                ov = np.array([iou(b, self.last_box) for b in boxes])
                if ov.max() > 0.3:
                    pick = int(ov.argmax())
                    self.target = ids[pick]
            if pick is None and (self.target is None or self.lost >= self.lost_frames):
                pick = int(near.argmax())
                if self.target is not None:
                    self.switches += 1
                self.target = ids[pick]
        if pick is None:
            self.lost += 1
        else:
            self.lost = 0
            self.last_box = boxes[pick]
        return pick


def resolve_weights(w):
    p = Path(w).expanduser()
    if p.exists():
        return str(p)
    if (WEIGHTS / p.name).exists():
        return str(WEIGHTS / p.name)
    return str(w)                                   # let ultralytics download a stock name




class PoseEngine:
    """The YOLO pose model + ByteTrack: one frame in, the raw per-person arrays out.  Runs in the caller's process,
    or inside ma/pose_worker.py (PoseTracker own_process).

    cfg half: FP16 on the GPU (Orin: pose 72 -> 51 ms; same posture label on 2929/2929 frames, keypoints 0.18 px
    median apart).  cfg high_priority: the model runs on a high-priority CUDA stream (ahead of other GPU work of
    the same process).  Both off by default."""

    def __init__(self, cfg):
        from ultralytics import YOLO
        self.cfg = cfg
        self.weights = resolve_weights(cfg["weights"])
        self.model = YOLO(self.weights, task="pose")
        self.device = cfg.get("device")
        cuda = False
        try:
            import torch
            cuda = torch.cuda.is_available()
        except ImportError:
            pass
        if self.device is None:
            self.device = 0 if cuda else "cpu"
        on_gpu = cuda and str(self.device) != "cpu"
        self.half = bool(cfg.get("half", False)) and on_gpu
        self._prec = {"quantize": 16} if self.half else {}           # ultralytics >= 8.4: `half` is deprecated
        self.stream = None
        if cfg.get("high_priority", False) and on_gpu:
            _, highest = torch.cuda.Stream.priority_range()
            self.stream = torch.cuda.Stream(priority=highest)
        self._raw = (np.zeros((0, 4)), None)
        self.model.add_callback("on_predict_postprocess_end", self._keep_raw)   # runs before the tracker's

    def reset(self):
        """Fresh ByteTrack state.  (track() is always called with persist=True and the trackers are dropped here
        instead: older ultralytics versions register the persist flag of the FIRST call only, so persist=False on
        frame 0 would re-create the tracker on every frame.)"""
        if getattr(self.model, "predictor", None) is not None and hasattr(self.model.predictor, "trackers"):
            del self.model.predictor.trackers

    def _keep_raw(self, pred):
        r = pred.results[0]
        b = r.boxes.xyxy.cpu().numpy().copy() if r.boxes is not None else np.zeros((0, 4))
        k = r.keypoints.xy.cpu().numpy().copy() if r.keypoints is not None else None
        self._raw = (b, k)

    def infer(self, frame):
        """-> None (nobody) or (boxes, ids, kps, kconf, raw_boxes, raw_kps) as numpy arrays."""
        c = self.cfg
        kw = dict(persist=True, tracker=c["tracker"], classes=[0], imgsz=c["imgsz"], conf=c["conf"],
                  device=self.device, verbose=False, **self._prec)
        if self.stream is None:
            r = self.model.track(frame, **kw)[0]
        else:
            import torch
            with torch.cuda.stream(self.stream):
                r = self.model.track(frame, **kw)[0]
            self.stream.synchronize()                 # the results are read below on the default stream
        if r.boxes is None or not len(r.boxes) or r.keypoints is None:
            return None
        boxes = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else -np.arange(1, len(boxes) + 1)
        kps = r.keypoints.xy.cpu().numpy()
        kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kps.shape[:2])
        return boxes, ids, kps, kc, self._raw[0], self._raw[1]


class RemotePoseEngine:
    """PoseEngine in its own process (ma/pose_worker.py): the frame goes through shared memory, the arrays come
    back through a pipe.  In its own process the model does not share the pipeline's Python lock (GIL): measured
    2026-10-19 on the Orin with the speech processing running in the pipeline, 7-8 -> 13 pose frames/s, and the
    speech takes ran ~30% faster too.  Raises RuntimeError when the worker fails (PoseTracker then falls back)."""

    START_TIMEOUT = 300.0                       # model load + CUDA init in the worker
    CALL_TIMEOUT = 30.0

    def __init__(self, cfg):
        import os
        import subprocess
        import sys
        from multiprocessing import shared_memory
        from multiprocessing.connection import Connection
        self.cfg = cfg
        self.weights = resolve_weights(cfg["weights"])
        self._shm_mod = shared_memory
        self.shm, self.buf = None, None
        to_child_r, to_child_w = os.pipe()
        from_child_r, from_child_w = os.pipe()
        # The worker only needs the GPU: one CPU thread per math library.  Unlimited, OpenMP + OpenBLAS start 8 threads
        # each that spin between the small CPU steps (pre/post-processing, ByteTrack): measured 412% CPU and 87 ms
        # per frame, vs 66% CPU and 47 ms with these limits (2026-10-19).
        n = str(int(self.cfg.get("worker_threads", 1)))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
                   OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n)
        self.proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("pose_worker.py")),
                                      str(to_child_r), str(from_child_w)],
                                     pass_fds=(to_child_r, from_child_w), env=env, close_fds=True)
        os.close(to_child_r)
        os.close(from_child_w)
        self.tx = Connection(to_child_w, readable=False)
        self.rx = Connection(from_child_r, writable=False)
        self._send(dict(cfg))
        msg = self._recv(self.START_TIMEOUT)
        if not (isinstance(msg, tuple) and msg[0] == "ready"):
            self.close()
            raise RuntimeError(f"pose worker did not start: {msg!r}")
        _, self.device, self.half, self.high_priority = msg
        import atexit
        atexit.register(self.close)

    def _send(self, msg):
        try:
            self.tx.send(msg)
        except (OSError, ValueError) as e:                         # broken pipe: the worker is gone
            raise RuntimeError(f"pose worker gone ({e!r})") from None

    def _recv(self, timeout):
        try:
            if not self.rx.poll(timeout):
                raise RuntimeError(f"pose worker: no answer within {timeout:g} s")
            msg = self.rx.recv()
        except (EOFError, OSError) as e:                            # the worker died
            raise RuntimeError(f"pose worker gone ({e!r}, exit code {self.proc.poll()})") from None
        if isinstance(msg, tuple) and msg and isinstance(msg[0], str) and msg[0] == "error":
            raise RuntimeError(f"pose worker: {msg[1]}")
        return msg

    SHM_PREFIX = "teleops_pose_"

    @staticmethod
    def _pid_ns():
        import os
        try:
            return os.stat("/proc/self/ns/pid").st_ino
        except OSError:
            return 0

    @classmethod
    def _sweep_stale_shm(cls):
        """Remove frame buffers of pipelines that are gone: a force-killed pipeline (the launcher's SIGKILL after
        5 s) cannot unlink its buffer, which then stays in /dev/shm (RAM) until a reboot.  Names carry the pid and
        the pid namespace (containers share /dev/shm through --ipc host, but each counts its own pids)."""
        import os
        for f in Path("/dev/shm").glob(f"{cls.SHM_PREFIX}{cls._pid_ns()}_*"):   # only this pid namespace's pids
            try:
                pid = int(f.name.rsplit("_", 2)[1])
                os.kill(pid, 0)                      # alive (or not ours to signal) -> keep
            except ProcessLookupError:
                try:
                    f.unlink()
                except OSError:
                    pass
            except (ValueError, PermissionError):
                pass

    def _ensure_shm(self, nbytes):
        if self.shm is not None and self.shm.size >= nbytes:
            return
        import os
        old = self.shm
        if old is None:
            self._sweep_stale_shm()
        side = int(self.cfg.get("shm_side", 1280))
        self._shm_n = getattr(self, "_shm_n", 0) + 1
        self.shm = self._shm_mod.SharedMemory(name=f"{self.SHM_PREFIX}{self._pid_ns()}_{os.getpid()}_{self._shm_n}", create=True,
                                              size=max(nbytes, side * side * 3))
        self.buf = np.ndarray((self.shm.size,), np.uint8, buffer=self.shm.buf)
        self._send(("shm", self.shm.name))
        self._recv(self.CALL_TIMEOUT)
        if old is not None:
            old.close()
            old.unlink()

    def reset(self):
        self._send(("reset",))
        self._recv(self.CALL_TIMEOUT)

    def infer(self, frame):
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        self._ensure_shm(frame.nbytes)
        self.buf[:frame.nbytes] = frame.reshape(-1)
        self._send(("frame", frame.shape))
        msg = self._recv(self.CALL_TIMEOUT)
        if not (isinstance(msg, tuple) and msg and isinstance(msg[0], str) and msg[0] == "result"):
            raise RuntimeError(f"pose worker: unexpected reply {type(msg).__name__}")
        return msg[1]

    def close(self):
        try:
            self.tx.send(None)
        except (OSError, ValueError):
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        if self.shm is not None:
            try:
                self.shm.close()
                self.shm.unlink()
            except (FileNotFoundError, BufferError):
                pass
            self.shm = None


class PoseTracker:
    """Call once per processed frame, in order.  Returns the locked target (or None) and its raw detection box
    (before ByteTrack's Kalman smoothing - the box RTMW is run on, as in the RTMW study).

    The nearest-person lock always lives here (the motor session tunes lock.lost_frames / hold_frames); the model
    (PoseEngine) runs in this process, or in its own with cfg own_process (RemotePoseEngine).  If the worker cannot
    start or dies, the tracker says so once and goes on with the model in this process."""

    def __init__(self, cfg, fps):
        import threading
        self.cfg = cfg
        self.engine = None
        self._busy = threading.RLock()       # teleops 2026-10-21: one call at a time (the casualty flow's face check and
                                             # a motor round may ask at once; the worker's pipe takes one frame at a time)
        if cfg.get("own_process", False):
            try:
                self.engine = RemotePoseEngine(cfg)
                print(f"[pose] model in its own process (pid {self.engine.proc.pid}): "
                      f"{'FP16' if self.engine.half else 'FP32'}, device {self.engine.device}", flush=True)
            except Exception as e:
                print(f"[pose] !! own process failed ({e}) - running the model in this process", flush=True)
                self.engine = None
        if self.engine is None:
            self.engine = PoseEngine(cfg)
        self.weights, self.device = self.engine.weights, self.engine.device
        self.reset(fps)

    def reset(self, fps):
        """New casualty: fresh ByteTrack state and a fresh lock."""
        c = self.cfg
        with self._busy:
            self._call(lambda: self.engine.reset())
            self.lock = NearestPersonLock(fps, c["lost_timeout_s"], c["switch_margin"], c["switch_hold_s"])
            self.n = 0

    def _call(self, fn):
        """Run fn on the engine; a dead worker is replaced by the model in this process (once)."""
        try:
            return fn()
        except RuntimeError as e:
            if not isinstance(self.engine, RemotePoseEngine):
                raise
            print(f"[pose] !! {e} - going on with the model in this process", flush=True)
            self.engine.close()
            self.engine = PoseEngine(self.cfg)
            return fn()

    @staticmethod
    def _raw_box(tracked_box, kps, raw_b, raw_k):
        if not len(raw_b):
            return tracked_box
        if raw_k is not None and len(raw_k) == len(raw_b):
            j = int(np.argmin(np.abs(raw_k - kps).reshape(len(raw_k), -1).sum(1)))      # same detection row
        else:
            j = int(np.argmax([iou(x, tracked_box) for x in raw_b]))
        return raw_b[j].astype(float)

    def __call__(self, frame):
        with self._busy:
            return self._infer(frame)

    def _infer(self, frame):
        t0 = time.perf_counter()
        r = self._call(lambda: self.engine.infer(frame))
        self.n += 1
        out = dict(box=None, raw_box=None, kps=np.full((17, 2), np.nan), conf=np.zeros(17), track_id=-1,
                   n_people=0, ms=0.0)
        if r is not None:
            boxes, ids, kps, kc, raw_b, raw_k = r
            out["n_people"] = len(boxes)
            pick = self.lock.update(boxes, ids, frame.shape[0])
            if pick is not None:
                out.update(box=boxes[pick].astype(float), kps=kps[pick].astype(float), conf=kc[pick].astype(float),
                           track_id=int(ids[pick]))
                out["raw_box"] = self._raw_box(out["box"], kps[pick], raw_b, raw_k)
        else:
            self.lock.update(np.zeros((0, 4)), np.zeros(0, int), frame.shape[0])
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out
