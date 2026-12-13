"""Frame sources.  Both give (t, frame): t = seconds since the session started, frame resized to max_side.

VideoFileSource  a recorded video replayed as if it were the camera: every step-th frame, step =
                 round(native fps / processing fps), t = video time.  Runs as fast as the machine allows.
CameraSource     live camera (V4L2 index, device path, GStreamer pipeline or URL).  A grabber thread always
                 holds the newest frame; read() hands out frames on a fixed cadence of 1/fps seconds, so
                 the motion detector sees evenly spaced frames.  If the processing is slower than the cadence,
                 frames are skipped (never queued) - set_fps() lowers the cadence to what the device keeps up
                 with, so the spacing stays even."""
import sys
import threading
import time

import cv2


def _resize(frame, max_side):
    s = max_side / max(frame.shape[:2])
    if s < 1:
        frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return frame


class VideoFileSource:
    live = False

    def __init__(self, path, fps, max_side=1280, start=0.0):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video {path}")
        f = self.cap.get(cv2.CAP_PROP_FPS)
        self.native_fps = f if f and f > 1 else 30.0
        self.step = max(1, int(round(self.native_fps / fps)))
        self.fps = self.native_fps / self.step
        self.max_side = max_side
        self.i = -1                                   # native frame index of the last frame read
        self.ended = False
        n = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.duration = n / self.native_fps if n and n > 0 else None
        if start > 0:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
            self.i = int(round(start * self.native_fps)) - 1
        self.t0 = max(0.0, start)

    def read(self):
        """-> (t, frame) or None at the end of the video."""
        while True:
            ok, frame = self.cap.read()
            if not ok:
                self.ended = True
                return None
            self.i += 1
            if self.i % self.step == 0:
                return self.i / self.native_fps - self.t0, _resize(frame, self.max_side)

    def set_fps(self, fps):
        return self.fps                               # a file always replays at its fixed step

    def now(self, t_last):
        return t_last                                 # file time only advances with the frames

    def close(self):
        self.cap.release()


class CameraSource:
    live = True

    def __init__(self, spec, fps, max_side=1280, width=None, height=None, cam_fps=None):
        if isinstance(spec, str) and spec.isdigit():
            spec = int(spec)
        if isinstance(spec, int) and sys.platform.startswith("linux"):
            self.cap = cv2.VideoCapture(spec, cv2.CAP_V4L2)
        elif isinstance(spec, str) and "!" in spec:
            self.cap = cv2.VideoCapture(spec, cv2.CAP_GSTREAMER)
        else:
            self.cap = cv2.VideoCapture(spec)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {spec!r}")
        if isinstance(spec, int):
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if cam_fps:
                self.cap.set(cv2.CAP_PROP_FPS, cam_fps)
        self.native_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.fps = min(fps, self.native_fps)
        self.max_side = max_side
        self.ended = False
        self.duration = None
        self.lock = threading.Lock()
        self.latest, self.latest_t, self.seq = None, None, 0
        self.stop = False
        self.t0 = time.monotonic()
        self.th = threading.Thread(target=self._grab, daemon=True)
        self.th.start()
        self.next_due = None
        self.last_seq = -1

    def _grab(self):
        fails = 0
        while not self.stop:
            ok, frame = self.cap.read()
            t = time.monotonic() - self.t0
            if not ok:
                fails += 1
                if fails > 50:
                    self.ended = True
                    return
                time.sleep(0.01)
                continue
            fails = 0
            with self.lock:
                self.latest, self.latest_t, self.seq = frame, t, self.seq + 1

    def now(self, t_last=None):
        return time.monotonic() - self.t0

    def restart(self):
        """New casualty: session time 0 = now; only frames grabbed from now on are handed out."""
        with self.lock:
            self.t0 = time.monotonic()
            self.last_seq = self.seq
            self.latest_t = -1.0
        self.next_due = None
        self.ended = False

    def read(self, timeout=5.0):
        """Newest frame at or after the next due time (1/fps after the previous one)."""
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end and not self.ended:
            with self.lock:
                frame, t, seq = self.latest, self.latest_t, self.seq
            if frame is not None and seq != self.last_seq and (self.next_due is None or t >= self.next_due):
                self.last_seq = seq
                # keep the cadence; if we fell behind by more than a frame, restart it from now
                self.next_due = t + 1.0 / self.fps if self.next_due is None or t - self.next_due > 1.0 / self.fps \
                    else self.next_due + 1.0 / self.fps
                return t, _resize(frame, self.max_side)
            time.sleep(0.002)
        self.ended = True
        return None

    def set_fps(self, fps):
        self.fps = min(fps, self.native_fps)
        return self.fps

    def close(self):
        self.stop = True
        self.th.join(timeout=1.0)
        self.cap.release()


class RealTimeFileSource(VideoFileSource):
    """Testing without the camera: a video file played back IN REAL TIME and handed out like CameraSource (frames
    whose time has passed while the pipeline was busy are skipped), so the live timing can be tested on a PC."""
    live = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.wall0 = None

    def now(self, t_last=None):
        return 0.0 if self.wall0 is None else time.monotonic() - self.wall0

    def restart(self):
        self.wall0 = None

    def read(self):
        if self.wall0 is None:
            self.wall0 = time.monotonic() - (self.i + 1) / self.native_fps
        while True:
            r = super().read()
            if r is None:
                return None
            lag = self.now() - r[0]
            if lag < 1.0 / self.fps:
                time.sleep(max(0.0, -lag))
                return r
