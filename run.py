#!/usr/bin/env python3
"""Motor-alertness pipeline: NORMAL / ABNORMAL / ABSENT (/ NOT_TESTABLE) for the nearest casualty.

Live (rover, camera + speaker):
  python run.py --camera 0 --id C07                         # one casualty, then exit
  python run.py --camera 0 --repeat                         # Enter = assess the next casualty, q = quit
  python run.py --camera "v4l2src device=/dev/video0 ! image/jpeg,width=1920,height=1080 ! jpegdec ! videoconvert ! appsink"

Recorded video, replayed as if it were the camera (no sound unless --speaker):
  python run.py VIDEO [VIDEO|FOLDER ...]                    # one casualty per video, id = file name
  python run.py VIDEO --prompt-at 6.5                       # the prompt was given at 6.5 s in this video
  python run.py VIDEO --support supported                   # skip the support rule (e.g. LiDAR said so)

Options for both: --config my.yaml, --set timing.motion_s=7 (any config key, repeatable), --out DIR,
--render (annotated videos for testing; off by default, or later with render.py).  Every casualty gets a folder (see ma/store.py); runs/summary.csv
gets one line per casualty."""
import argparse
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ma import config as C  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".webm"}


def collect(inputs):
    out = []
    for p in map(Path, inputs):
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXT)
        elif p.exists():
            out.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    return out


def summary_row(root, d):
    f = Path(root) / "summary.csv"
    new = not f.exists()
    keys = ["casualty", "result", "reason", "path", "flags", "source", "mode", "fps", "observed_s", "wall_s",
            "median_ms", "folder"]
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        if new:
            w.writeheader()
        w.writerow({k: (" > ".join(d[k]) if k == "path" else " | ".join(d[k]) if k == "flags" else d.get(k))
                    for k in keys})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", help="video files or folders (file mode)")
    ap.add_argument("--camera", help="live: V4L2 index, /dev/videoN, GStreamer pipeline or URL")
    ap.add_argument("--width", type=int, default=None, help="live: camera width (e.g. 1920)")
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--cam-fps", type=float, default=None)
    ap.add_argument("--repeat", action="store_true", help="live: keep assessing casualties (Enter = next)")
    ap.add_argument("--id", help="casualty id (live default: casualty_<time>; file mode: the file name)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=None, help="output root (default save.root)")
    ap.add_argument("--prompt-at", type=float, default=None, help="file mode: second at which to give the prompt")
    ap.add_argument("--start", type=float, default=0.0, help="file mode: start at this second of the video")
    ap.add_argument("--support", choices=("supported", "unsupported"), help="force the sitting-support answer")
    ap.add_argument("--speaker", action="store_true", help="file mode: really play the prompt")
    ap.add_argument("--render", action="store_true", help="testing: make annotated videos after each decision")
    ap.add_argument("--no-render", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not args.videos and args.camera is None:
        ap.error("give video file(s) or --camera")

    cfg = C.load(args.config, args.set)
    if args.out:
        cfg["save"]["root"] = str(Path(args.out).resolve())
    if args.render:
        cfg["save"]["annotated"] = True
    if args.no_render:
        cfg["save"]["annotated"] = False
    root = C.resolve(cfg["save"]["root"])
    root.mkdir(parents=True, exist_ok=True)

    import cv2
    from ma.pipeline import Models, Session
    from ma.render import render_casualty
    from ma.source import CameraSource, VideoFileSource
    fps = float(cfg["processing"]["fps"])
    models = Models(cfg, fps)

    def assess(src, cid):
        t0 = time.time()
        speaker = True if src.live else (args.speaker or bool(cfg["prompt"]["play_in_file_mode"]))
        s = Session(cfg, models, src, cid, speaker=speaker, prompt_at=args.prompt_at,
                    support_override=args.support)
        d = s.run()
        s.c.close()
        print(f"==> {d['casualty']}: {d['result']}   ({d['reason']})   path: {' > '.join(d['path'])}"
              f"{'   FLAGS: ' + ' | '.join(d['flags']) if d['flags'] else ''}   [{time.time() - t0:.1f} s]",
              flush=True)
        summary_row(root, d)
        if cfg["save"]["annotated"]:
            t1 = time.time()
            vids = render_casualty(d["folder"], cfg["pose"]["kp_conf"], cfg["posture"]["vote_s"])
            print(f"    annotated: {len(vids)} video(s) in {time.time() - t1:.1f} s -> {d['folder']}", flush=True)
        return d

    if args.camera is not None:
        cv2.setNumThreads(4)
        src = CameraSource(args.camera, fps, cfg["processing"]["max_side"], args.width, args.height, args.cam_fps)
        try:
            while True:
                cid = args.id or f"casualty_{time.strftime('%H%M%S')}"
                if args.repeat:
                    a = input(f"[Enter] assess {cid}, or type an id, q = quit: ").strip()
                    if a.lower() == "q":
                        break
                    cid = a or cid
                src.restart()                                 # session time starts now
                assess(src, cid)
                if not args.repeat:
                    break
        finally:
            src.close()
        return

    for v in collect(args.videos):
        src = VideoFileSource(v, fps, cfg["processing"]["max_side"], args.start)
        try:
            assess(src, args.id if args.id and len(args.videos) == 1 else v.stem)
        finally:
            src.close()


if __name__ == "__main__":
    main()
