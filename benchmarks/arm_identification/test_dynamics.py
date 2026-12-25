"""Offline checks for the optional dynamics adapters without engine imports."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from capture_io import dataset_header
from check_dynamics import check_torques, drive_parameters, replay, require_close
from dynamics_engines import fixed_base_model
from reference_plan import ARMS


class DynamicsTest(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_identified_drive(self):
        fit = {"full_parameters": [0.] * 10 + [2., 3.]}
        robot = {
            "joint_names": ["j"],
            "actuators": {
                "j": {}
            },
            "fit": {
                "physical_arm_fit": fit
            }
        }
        np.testing.assert_array_equal(drive_parameters(robot), [[2.], [3.]])
        del robot["actuators"]
        with self.assertRaisesRegex(ValueError, "parameter vector"):
            drive_parameters(robot)
        fit["full_parameters"] = fit["full_parameters"][:10]
        np.testing.assert_array_equal(drive_parameters(robot), [[0.], [0.]])

    def test_torque_blocks_and_state_alignment(self):
        # Rigid torque 1 plus 2 * acceleration and 3 * velocity.
        count = 517
        header = ','.join(dataset_header(['j'])) + '\n'

        def rows(torque):
            return [f"{i},0,1,2,{torque}\n" for i in range(count)]

        measured = self.root / "holdout.csv"
        predicted = self.root / "holdout_predicted_physical_arm.csv"
        actual = rows(9)
        native = rows(8)
        native[-1] = f"{count-1},0,1,2,7\n"
        measured.write_text(header + "\n".join(actual))
        predicted.write_text(header + "".join(native))

        def score():
            return check_torques(self.root, ["j"], count,
                                 {"test": (lambda q, v, a: np.ones(1), None)},
                                 np.array([[2.], [3.]]))

        result = score()["test"]
        self.assertEqual(result["max_difference_nm"], 1.)
        self.assertEqual(result["worst_time_s"], count - 1)
        self.assertEqual(result["holdout_rmse_nm"], 1.)
        native[-1] = f"{count-1},1,1,2,7\n"
        predicted.write_text(header + "".join(native))
        with self.assertRaisesRegex(ValueError, "different holdout states"):
            score()
        predicted.write_text(header + "".join(native[:-1]))
        with self.assertRaises(ValueError):
            score()
        actual[256] = actual[255]
        for path in (measured, predicted):
            path.write_text(header + "".join(actual))
        with self.assertRaisesRegex(ValueError, "timestamps must increase"):
            score()

    def test_fixed_end_inertia(self):
        path = self.root / "arm.urdf"
        xml = """<robot><link name="a"/><link name="b"/>
          <joint type="fixed" name="J_FIXED_ELBOW_END_L">
          <parent link="a"/><child link="b"/></joint></robot>"""
        path.write_text(xml)
        result = fixed_base_model(path, ARMS["pm01"])
        self.assertEqual(len(result.findall("link")), 1)
        self.assertIsNone(result.find("joint"))
        self.assertEqual(path.read_text(), xml)
        with self.assertRaisesRegex(ValueError, "missing inertia"):
            fixed_base_model(path, ARMS["openarm"])
        path.write_text(xml.replace('type="fixed"', 'type="revolute"'))
        with self.assertRaisesRegex(ValueError, "missing inertia"):
            fixed_base_model(path, ARMS["pm01"])

    def test_invalid_joint_links(self):
        path = self.root / "arm.urdf"
        xml = """<robot><link name="a"/><link name="b"/>
          <joint name="j"><parent link="a"/><child link="b"/></joint></robot>"""
        for role, link in (("parent", "a"), ("child", "b")):
            valid = f'<{role} link="{link}"/>'
            for invalid in ("", f"<{role}/>", f'<{role} link="unknown"/>'):
                with self.subTest(role=role, invalid=invalid):
                    path.write_text(xml.replace(valid, invalid))
                    with self.assertRaisesRegex(ValueError,
                                                f"j: invalid {role} link"):
                        fixed_base_model(path, ARMS["pm01"])

    def test_replay_drive_and_limits(self):
        # M = 1 + 1. The first step reaches v = 1 and q = 0.5.
        # The second torque balances damping, keeping v constant.
        window = np.array([[0., 0., 0., 0., 4.], [.5, .5, 1., 0., 3.],
                           [1., 1., 1., 0., 0.]])

        def run(mass, upper):
            return replay([window], lambda q, v, a: np.zeros(1),
                          lambda q: np.array([[mass]]), np.array([[1.], [3.]]),
                          ([-1.], [upper]))

        result = run(1., 1.)
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["position_rmse_rad"], 0.)
        with self.assertRaisesRegex(ValueError, "joint limits"):
            run(1., .9)
        with self.assertRaises(np.linalg.LinAlgError):
            run(-1., 1.)
        with self.assertRaisesRegex(ValueError, "mass matrix"):
            run(np.nan, 1.)

    def test_nonfinite_metrics_fail(self):
        for value in (np.nan, np.inf, 2.e-7):
            with self.assertRaisesRegex(ValueError, "differs from native"):
                require_close(value, 0., "torque")
