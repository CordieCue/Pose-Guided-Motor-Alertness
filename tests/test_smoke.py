"""Fast checks that do not require a model checkpoint or camera."""
import unittest

from ma import PIPE, POSE_EVAL, WEIGHTS
from ma.config import load, resolve


class StandaloneSmokeTest(unittest.TestCase):
    def test_paths_and_main_pipeline_defaults(self):
        cfg = load()
        self.assertEqual(POSE_EVAL, PIPE / "pose_eval")
        self.assertEqual(WEIGHTS, PIPE / "pose_eval" / "weights")
        self.assertTrue((POSE_EVAL / "pose_eval" / "posture.py").is_file())
        self.assertEqual(cfg["prompt"]["test"], "hand_move")
        self.assertEqual(cfg["prompt"]["attempts"], 1)
        self.assertEqual(cfg["timing"]["response_s"], 5.3)
        self.assertTrue(cfg["motion"]["parallel"])
        self.assertEqual(resolve(cfg["raise_arm"]["audio"]), PIPE / "assets" / "prompt_raise_arm.wav")

    def test_overrides(self):
        cfg = load(overrides=["prompt.attempts=2", "pose.own_process=false"])
        self.assertEqual(cfg["prompt"]["attempts"], 2)
        self.assertFalse(cfg["pose"]["own_process"])


if __name__ == "__main__":
    unittest.main()
