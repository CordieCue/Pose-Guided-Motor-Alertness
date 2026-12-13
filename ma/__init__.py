"""Motor-alertness pipeline: posture -> (support) -> prompt -> cross-arms response -> motion.

The rules themselves are imported from pose_eval (one copy of every tuned rule):
  pose_eval/pose_eval/posture.py   lying / sitting / standing
  pose_eval/pose_eval/motion2.py   slight-motion detector (optical flow)
  pose_eval/cross_arms_test.py     crossed-arms frame state + hold rule"""
import sys
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent
POSE_EVAL = PIPE / "pose_eval"
WEIGHTS = POSE_EVAL / "weights"

if str(POSE_EVAL) not in sys.path:
    sys.path.insert(0, str(POSE_EVAL))

LABELS = ("NORMAL", "ABNORMAL", "ABSENT", "NOT_TESTABLE")
