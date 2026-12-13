#!/usr/bin/env python3
"""Testing only: annotated videos for saved casualty folders (not part of the field pipeline).

  python render.py runs/C07__20261014_153000            # one casualty
  python render.py runs/*__2026101*                     # many
Writes annotated.mp4 in every step folder, 02_support/support.jpg and session.mp4 (all steps in a row).
Needs the frames.avi + track.npz that every run saves (save.raw_video: true)."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    import yaml
    from ma.render import render_casualty
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        raise SystemExit(__doc__)
    for f in map(Path, sys.argv[1:]):
        if not (f / "decision.json").exists():
            print(f"skip {f}: no decision.json")
            continue
        cfg = yaml.safe_load((f / "config_used.yaml").read_text()) if (f / "config_used.yaml").exists() else {}
        t0 = time.time()
        vids = render_casualty(f, cfg.get("pose", {}).get("kp_conf", 0.3), cfg.get("posture", {}).get("vote_s", 0.5))
        print(f"{f.name}: {len(vids)} video(s) in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
