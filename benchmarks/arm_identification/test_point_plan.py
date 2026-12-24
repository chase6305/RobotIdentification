"""Verify the plan reader across chunk boundaries and on a single model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arm_models import ARMS
from capture_io import dataset_header, reference_blocks, write_dataset
from check_points import check
from simulation import matches_reference_states


class PointPlanTest(unittest.TestCase):

    def test_last_sample_and_chunk_boundary(self):
        time = np.linspace(0., 1., 8193)
        omega = 2 * np.pi
        angle = omega * time
        coefficients = {
            "offset_rad": [0.],
            "sin_rad": [[1.]],
            "cos_rad": [[0.]],
            "frequency_hz": 1.,
        }
        points = np.column_stack((time, np.sin(angle), omega * np.cos(angle),
                                  -omega**2 * np.sin(angle), time * 0))
        self.assertTrue(matches_reference_states(coefficients, points, 1))
        for row, col in ((4095, 1), (4096, 2), (8192, 3)):
            with self.subTest(row=row, col=col):
                changed = points.copy()
                changed[row, col] += .01
                self.assertFalse(
                    matches_reference_states(coefficients, changed, 1))

    def test_streamed_and_in_memory_grids_match(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.csv"
            joints = ("joint",)
            for count in (4095, 4096, 4097, 8192, 8193):
                with self.subTest(count=count):
                    points = np.zeros((count, 5))
                    points[:, 0] = np.linspace(0., 8.3, count)
                    write_dataset(path, points, dataset_header(joints))
                    for motion in (None, points):
                        blocks = list(
                            reference_blocks(path,
                                             joints,
                                             count,
                                             8.3,
                                             motion=motion))
                        data, grid = zip(*blocks)
                        np.testing.assert_array_equal(np.vstack(data), points)
                        np.testing.assert_array_equal(np.concatenate(grid),
                                                      points[:, 0])

    def test_streamed_row_count_and_boundary(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.csv"
            joints = ("joint",)
            header = ",".join(dataset_header(joints))
            prefix = header + "\n" + "".join(
                f"{i},0,0,0,0\n" for i in range(4096))
            prefix += "  # comment\n\n"

            def read(tail):
                path.write_text(prefix + tail, encoding="utf-8")
                return list(reference_blocks(path, joints, 4097, 4096.))

            valid = "4096,0,0,0,0 # endpoint\n"
            self.assertEqual(len(read(valid)), 2)
            for tail, error in (("", "wrong number"), (valid + "4097,0,0,0,0",
                                                       "wrong number"),
                                ("4095,0,0,0,0", "timestamps must increase"),
                                ("4096,0,0,0,nan", "invalid motion"),
                                ("4096,0,0,0", "invalid motion")):
                with self.subTest(tail=tail), self.assertRaisesRegex(
                        ValueError, error):
                    read(tail)

    def test_single_model_and_interior_timestamp(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            directory = path / "pm01"
            directory.mkdir()
            joints = ARMS["pm01"].joints
            dof = len(joints)
            reference = {
                "offset_rad": [0.] * dof,
                "sin_rad": [[0.]] * dof,
                "cos_rad": [[0.]] * dof,
                "frequency_hz": 1.,
            }
            limits = {
                "minimum_position_rad": [-1.] * dof,
                "maximum_position_rad": [1.] * dof,
                "maximum_velocity_rad_s": [1.] * dof,
                "maximum_acceleration_rad_s2": [1.] * dof,
            }
            names = ("baseline", "optimized", "holdout")
            design = {
                "references": dict.fromkeys(names, reference),
                "kinematic_limits": limits
            }
            report = {
                "design_only": True,
                "training_period_s": 1.,
                "holdout_period_s": 1.,
                "sample_count": 3,
                "robots": {
                    "pm01": {
                        "joint_names": joints,
                        "design": design
                    }
                },
            }
            (path / "report.json").write_text(json.dumps(report),
                                              encoding="utf-8")
            points = np.zeros((3, 1 + 4 * dof))
            points[:, 0] = [0., .5, 1.]
            for name in names:
                write_dataset(directory / f"{name}_states.csv", points,
                              dataset_header(joints))
            check(path)
            with self.assertRaises(ValueError):
                check(path, robot="both")
            with self.assertRaises(ValueError):
                check(path, sample_count=401)
            # The stationary states fit every time. Only a full grid check
            # can detect this change to an interior timestamp.
            points[1, 0] = .51
            write_dataset(directory / "optimized_states.csv", points,
                          dataset_header(joints))
            with self.assertRaisesRegex(AssertionError,
                                        "optimized: timestamps"):
                check(path)


if __name__ == "__main__":
    unittest.main()
