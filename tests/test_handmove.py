"""The hand_move rule (ma/handmove.py) on synthetic COCO keypoints: what is OBEYED and what is not."""
import unittest

import numpy as np

from ma.handmove import DEFAULTS, HandMove

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 9, 10, 11, 12


def pose(l_wr=(140, 350), r_wr=(260, 350), shift=(0, 0)):
    """A seated person: shoulders at y=200, hips at y=400 (body scale 200 px), hands resting in the lap."""
    kp = np.zeros((17, 2))
    kp[L_SH], kp[R_SH] = (150, 200), (250, 200)
    kp[L_HIP], kp[R_HIP] = (160, 400), (240, 400)
    kp[L_WR], kp[R_WR] = l_wr, r_wr
    kp[[L_SH, R_SH, L_HIP, R_HIP]] += shift
    conf = np.zeros(17)
    conf[[L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP]] = 1.0
    return kp, conf


def tracker():
    tr = HandMove(dict(DEFAULTS))
    for i in range(10):                                  # 1 s of rest before the prompt (the baseline)
        tr.feed(i * 0.1, *pose())
    tr.freeze()
    return tr


class HandMoveRule(unittest.TestCase):
    def test_hand_raised_above_shoulder_is_obeyed(self):
        self.assertEqual(tracker().feed(2.0, *pose(r_wr=(270, 100)))["state"], "RIGHT")

    def test_both_hands_up_is_both(self):
        self.assertEqual(tracker().feed(2.0, *pose(l_wr=(120, 120), r_wr=(280, 120)))["state"], "BOTH")

    def test_hand_lifted_to_chest_is_not_obeyed(self):
        # up 0.40 x body (< move 0.45) and still 0.35 x body below the shoulder: fidgeting, not a raise
        self.assertEqual(tracker().feed(2.0, *pose(r_wr=(260, 270)))["state"], "NONE")

    def test_hand_moved_sideways_is_not_obeyed(self):
        self.assertEqual(tracker().feed(2.0, *pose(r_wr=(400, 350)))["state"], "NONE")

    def test_body_moved_is_not_judged(self):
        # torso shifted 0.5 x body (sat up, rolled over, camera cut): the motion check decides instead
        self.assertEqual(tracker().feed(2.0, *pose(r_wr=(270, 100), shift=(0, -100)))["state"], "UNKNOWN")

    def test_raise_during_the_prompt_is_not_counted(self):
        tr = tracker()
        tr.not_counted_between(1.0, 3.0)                 # before the person has heard the instruction
        self.assertEqual(tr.feed(2.0, *pose(r_wr=(270, 100)))["state"], "NONE")
        self.assertEqual(tr.feed(3.5, *pose(r_wr=(270, 100)))["state"], "RIGHT")


if __name__ == "__main__":
    unittest.main()
