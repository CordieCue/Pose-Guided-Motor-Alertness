#!/usr/bin/env python3
"""Re-run the decision tree on saved casualty folders with changed settings (no camera, no YOLO/RTMW re-run).

  python replay.py runs/C07__20261014_153000 --set timing.motion_s=8 --set motion.params.cam_gate=3
  python replay.py runs/*__2026101* --config field.yaml          # many folders; prints old -> new result
  python replay.py runs/C07__... --rerun-models                    # also re-run YOLO / RTMW on the saved frames

Default config = the folder's own config_used.yaml (+ --set).  Output: a new folder <root>/<id>__replay__<time>/
with the same layout, and a line "old -> new" per casualty (also in <root>/replay_summary.csv).
The prompt is given at the same time as in the original run.  Only recorded frames exist: a run that stopped at
NORMAL after the posture step cannot show what the prompt branch would have done."""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ma import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--config", help="YAML to use instead of each folder's config_used.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", help="output root (default: <folder's parent>/replays)")
    ap.add_argument("--rerun-models", action="store_true", help="run YOLO / RTMW again on the saved frames")
    ap.add_argument("--render", action="store_true", help="also make the annotated videos")
    ap.add_argument("--support", choices=("supported", "unsupported", "rule"),
                    help="force the sitting-support answer; 'rule' = use the rule even if the original run was "
                         "forced (default: same as the original run)")
    args = ap.parse_args()

    from ma.pipeline import Models, Session, needs_rtmw
    from ma.render import render_casualty
    from ma.replay import ReplayModels, ReplaySource, original_decision, prompt_time, support_override
    real_models = None
    for folder in map(Path, args.folders):
        if not (folder / "01_posture").exists():
            print(f"skip {folder}: not a casualty folder")
            continue
        cfg = C.load(args.config or folder / "config_used.yaml", args.set)
        root = Path(args.out) if args.out else folder.parent / "replays"
        cfg["save"]["root"] = str(root.resolve())
        cfg["save"]["raw_video"] = bool(args.render)       # the frames are in the original folder already
        src = ReplaySource(folder, float(cfg["processing"]["fps"]))
        if args.rerun_models:
            real_models = real_models or Models(cfg, src.fps)
            models = real_models
        else:
            models = ReplayModels(src, needs_rtmw(cfg))
        old = original_decision(folder)
        cid = (old or {}).get("casualty", folder.name.split("__")[0]) + "__replay"
        sup = support_override(folder) if args.support is None else (None if args.support == "rule" else args.support)
        s = Session(cfg, models, src, cid, speaker=False, prompt_at=prompt_time(folder), support_override=sup)
        d = s.run()
        s.c.close()
        src.close()
        if src.no_video:
            print(f"  note: no frames.avi in {sorted(src.no_video)} -> blank frames there (motion not replayable)")
        o = (old or {}).get("result", "?")
        print(f"{folder.name}: {o} -> {d['result']}   ({d['reason']})   path: {' > '.join(d['path'])}"
              f"{'   FLAGS: ' + ' | '.join(d['flags']) if d['flags'] else ''}")
        f = root / "replay_summary.csv"
        new = not f.exists()
        with open(f, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["original_folder", "old_result", "new_result", "reason", "path", "flags", "settings",
                            "replay_folder"])
            w.writerow([folder, o, d["result"], d["reason"], " > ".join(d["path"]), " | ".join(d["flags"]),
                        " ".join(args.set) + (f" config={args.config}" if args.config else ""), d["folder"]])
        if args.render:
            render_casualty(d["folder"], cfg["pose"]["kp_conf"], cfg["posture"]["vote_s"])


if __name__ == "__main__":
    main()
