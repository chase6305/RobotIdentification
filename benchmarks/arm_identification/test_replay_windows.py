"""Check dense CSV sampling against explicit inclusive replay intervals."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from capture_io import read_motion, read_replay_windows, replay_slices


class ReplayWindowTest(unittest.TestCase):

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "holdout_dense.csv"

    def write_samples(self, count, offset=0.0):
        rows = ["time_s,q/j,dq/j,ddq/j,tau/j"]
        for i in range(count):
            t = i / 8 + (offset if i == 3 else 0)
            rows.append(f"{t},{i},{-i},{i * 2},{i / 3:.17g}")
        self.path.write_bytes("\r\n\r\n".join(rows).encode())

    def test_shared_and_disjoint_samples(self):
        for count, starts in ((9, [0, 1, 3, 5]), (17, [0, 4, 8, 13])):
            with self.subTest(count=count):
                self.write_samples(count)
                dense = read_motion(self.path, ["j"])
                windows = read_replay_windows(self.path, ["j"], 4, .25)
                for samples, start in zip(windows, starts, strict=True):
                    np.testing.assert_array_equal(samples,
                                                  dense[start:start + 3])

    def test_nonuniform_time_between_windows(self):
        self.write_samples(17, offset=.01)
        with self.assertRaisesRegex(ValueError, "uniform integration grid"):
            read_replay_windows(self.path, ["j"], 4, .25)

    def test_nonfinite_selected_sample(self):
        self.write_samples(17)
        self.path.write_bytes(self.path.read_bytes().replace(
            b",4,-4,", b",4,nan,"))
        with self.assertRaisesRegex(ValueError, "invalid replay samples"):
            read_replay_windows(self.path, ["j"], 4, .25)

    def test_unavailable_window(self):
        time = np.arange(9) / 8
        for count, duration in ((0, .25), (7, .25), (1, 1.), (1, 0.)):
            with self.subTest(count=count, duration=duration):
                with self.assertRaises(ValueError):
                    replay_slices(time, count, duration)


if __name__ == "__main__":
    unittest.main()
