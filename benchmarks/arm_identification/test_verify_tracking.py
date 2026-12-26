"""Offline checks on recorded delay grids."""

import json
from pathlib import Path
import tempfile
import unittest

from verify_tracking import verify


class VerificationTest(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.report = dict(first_attach_step=1,
                           last_attach_step=3,
                           attach_stride=2,
                           duration_steps=4,
                           max_attach_delay_steps=0,
                           max_detach_delay_steps=3,
                           delay_stride=2,
                           steps=20,
                           candidates=2,
                           pairs_per_candidate=3,
                           evaluated=4,
                           choice=dict(attach_step=1,
                                       detach_step=5,
                                       worst_attach_delay_steps=0,
                                       worst_detach_delay_steps=2,
                                       worst_peak_mm=2.))
        self.trials = [
            "1,0,3,2,15,0", "3,0,3,2,20,0", "1,0,0,1,0,0", "1,0,2,2,17,0"
        ]
        self.summaries = ["1,5,complete,3,2,0,2", "3,7,pruned,1,2,0,3"]

    def check(self):
        (self.root / "report.json").write_text(json.dumps(self.report))
        (self.root / "tested.csv"
        ).write_text("attach_step,attach_delay_steps,detach_delay_steps,"
                     "peak_point_error_mm,peak_point_step,saturated_steps\n" +
                     "\n".join(self.trials))
        (self.root / "candidates.csv").write_text(
            "attach_step,detach_step,status,tested_pairs,observed_peak_mm,"
            "attach_delay_steps,detach_delay_steps\n" +
            "\n".join(self.summaries))
        self.assertEqual(verify(self.root), self.report)

    def test_tied_partial_bound(self):
        self.check()
        self.report["choice"]["worst_detach_delay_steps"] = 3
        self.assertRaisesRegex(ValueError, "choice", self.check)

    def test_unresolved(self):
        self.trials[1] = "3,0,3,1,20,0"
        self.summaries[1] = "3,7,pruned,1,1,0,3"
        self.assertRaisesRegex(ValueError, "unresolved", self.check)

    def test_one_pair_per_pickup(self):
        self.report.update(max_detach_delay_steps=0,
                           pairs_per_candidate=1,
                           evaluated=2)
        self.report["choice"]["worst_detach_delay_steps"] = 0
        self.trials = ["1,0,0,2,15,0", "3,0,0,2,20,0"]
        self.summaries = ["1,5,complete,1,2,0,0", "3,7,complete,1,2,0,0"]
        self.check()
        self.trials.append(self.trials[0])
        self.assertRaisesRegex(ValueError, "duplicate trial", self.check)

    def test_repeat_after_complete_grid(self):
        self.trials.append(self.trials[0])
        self.report["evaluated"] += 1
        self.assertRaisesRegex(ValueError, "duplicate trial", self.check)

    def test_invalid_trials(self):
        for trial in [
                self.trials[0], "1,0,1,2,17,0", "1,0,2,nan,17,0",
                "1,0,2,2,21,0", "1,0,2,2,17,1"
        ]:
            with self.subTest(trial=trial):
                self.trials[-1] = trial
                self.assertRaises(ValueError, self.check)

    def test_ranges(self):
        self.report.update(peak_limit_mm=2., acceptable_ranges=[[1, 1]])
        self.assertRaisesRegex(ValueError, "unresolved", self.check)
        self.trials[1] = "3,0,3,3,20,0"
        self.summaries[1] = "3,7,pruned,1,3,0,3"
        self.check()
        self.report["acceptable_ranges"] = [[1, 3]]
        self.assertRaisesRegex(ValueError, "incorrect acceptable", self.check)

    def test_all_saturated(self):
        self.trials = ["1,0,3,2,15,2", "3,0,3,2,20,1"]
        self.summaries = ["1,5,saturated,1,2,0,3", "3,7,saturated,1,2,0,3"]
        self.report.update(choice=None, evaluated=2)
        self.check()


if __name__ == "__main__":
    unittest.main()
