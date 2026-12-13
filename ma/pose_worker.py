"""The pose model (ma.pose.PoseEngine) in its own process, for PoseTracker with cfg own_process.

Started by ma.pose.RemotePoseEngine as  python3 pose_worker.py <fd_in> <fd_out>  (two pipe ends).  Protocol
(multiprocessing.connection pickles): first the pose cfg dict -> ("ready", device, half, high_priority); then
  ("shm", name)        attach the frame buffer (shared memory created by the parent) -> ("ok",)
  ("frame", shape)     a uint8 frame of that shape is in the buffer -> ("result", PoseEngine.infer())
  ("reset",)           fresh ByteTrack state -> ("ok",)
  None                 exit
Any exception goes back as ("error", text).  When the parent dies its pipe end closes: recv() fails and the
worker exits (also after a hard exit of the pipeline)."""
import os
import sys
import traceback
from multiprocessing import resource_tracker, shared_memory
from multiprocessing.connection import Connection
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # the folder holding the ma package

import numpy as np  # noqa: E402


def main():
    rx = Connection(int(sys.argv[1]), writable=False)
    tx = Connection(int(sys.argv[2]), readable=False)
    shm, buf = None, None
    try:
        cfg = rx.recv()
        from ma.pose import PoseEngine
        eng = PoseEngine(cfg)
        warm = np.zeros((720, 1280, 3), np.uint8)
        for _ in range(3):                   # the first GPU calls are slow (CUDA init): not in a posture window
            eng.infer(warm)
        eng.reset()
        tx.send(("ready", eng.device, eng.half, eng.stream is not None))
    except Exception:
        tx.send(("error", traceback.format_exc(limit=3)))
        return
    while True:
        try:
            msg = rx.recv()
        except (EOFError, OSError):          # the pipeline is gone
            break
        if msg is None:
            break
        try:
            if msg[0] == "frame":
                shape = tuple(msg[1])
                n = int(np.prod(shape))
                tx.send(("result", eng.infer(buf[:n].reshape(shape))))
            elif msg[0] == "shm":
                if shm is not None:
                    shm.close()
                shm = shared_memory.SharedMemory(name=msg[1])
                resource_tracker.unregister(shm._name, "shared_memory")   # the parent owns (and unlinks) it
                buf = np.ndarray((shm.size,), np.uint8, buffer=shm.buf)
                tx.send(("ok",))
            elif msg[0] == "reset":
                eng.reset()
                tx.send(("ok",))
            else:
                tx.send(("error", f"unknown message {msg[0]!r}"))
        except (EOFError, OSError, BrokenPipeError):
            break
        except Exception:
            try:
                tx.send(("error", traceback.format_exc(limit=3)))
            except OSError:
                break
    if shm is not None:
        buf = None
        shm.close()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
