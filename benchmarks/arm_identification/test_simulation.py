"""Exercise named-joint ordering and torque handling on a two-hinge model."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import mujoco
import numpy as np

from arm_models import export_identified_arm, export_mujoco_model
from capture_io import dataset_header, write_dataset
from simulation import ArmDynamics, rollout


class ArmDynamicsTest(unittest.TestCase):

    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string("""
          <mujoco>
            <worldbody>
              <body>
                <joint name="a" type="hinge" axis="0 0 1"/>
                <geom type="sphere" size=".1" mass="1"/>
                <body pos=".4 0 0">
                  <joint name="b" type="hinge" axis="0 1 0"/>
                  <geom type="sphere" size=".15" mass="2"/>
                </body>
              </body>
            </worldbody>
          </mujoco>
        """)
        self.arm = ArmDynamics._named_model(self.model, ["a", "b"], "test")

    def test_principal_inertia_retry(self):
        # One hinge through the center of mass. Its acceleration torque
        # depends on the full tensor along the non-axis-aligned hinge.
        robot = ET.fromstring("""
          <robot name="test">
            <link name="base"/><link name="arm"/>
            <joint name="a" type="revolute">
              <parent link="base"/><child link="arm"/>
              <axis xyz="0 .6 .8"/>
              <limit lower="-2" upper="2" effort="100" velocity="5"/>
            </joint>
          </robot>
        """)
        tensor = np.array([[.014, .0005, .0002], [.0005, .013, -.0015],
                           [.0002, -.0015, .004]])
        axis = np.array([0., .6, .8])
        motion = np.zeros((3, 5))
        motion[:, 0] = [0., .1, .2]
        motion[:, 3] = [10., -5., 3.]
        motion[:, 4] = motion[:, 3] * (axis @ tensor @ axis)
        fit = {
            "physical_arm_fit": {
                "full_parameters": [
                    2., 0., 0., 0., *tensor[np.tril_indices(3)]
                ]
            }
        }
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "holdout_predicted_physical_arm.csv"
            write_dataset(path, motion, dataset_header(["a"]))

            # Force the retry even on importer versions with lower error.
            def export(*args, **kwargs):
                arm, prediction = export_mujoco_model(*args, **kwargs)
                if not kwargs["principal_inertias"]:
                    prediction = prediction + 1e-3
                return arm, prediction

            with patch("arm_models.export_mujoco_model", side_effect=export):
                arm = export_identified_arm(fit, robot, directory, ["a"],
                                            motion, None)
            result = fit["physical_arm_fit"]
            self.assertGreater(result["urdf_import_max_difference_nm"], 1e-7)
            self.assertLess(result["reloaded_max_difference_nm"], 1e-12)
            frame = np.empty(9)
            mujoco.mju_quat2Mat(frame, arm.model.body_iquat[1])
            rotation = frame.reshape(3, 3)
            np.testing.assert_allclose(
                rotation @ np.diag(arm.model.body_inertia[1]) @ rotation.T,
                tensor,
                rtol=0,
                atol=1e-14)
            # Opting in starts from the principal frame without a retry.
            result.pop("urdf_import_max_difference_nm")
            with patch("arm_models.export_mujoco_model",
                       side_effect=export) as calls:
                export_identified_arm(fit,
                                      robot,
                                      directory, ["a"],
                                      motion,
                                      None,
                                      principal_inertias=True)
            calls.assert_called_once()
            self.assertTrue(calls.call_args.kwargs["principal_inertias"])
            self.assertNotIn("urdf_import_max_difference_nm", result)
            self.assertLess(result["reloaded_max_difference_nm"], 1e-12)
            # A genuine discrepancy must still fail after the retry.
            motion[:, 4] += 1.
            write_dataset(path, motion, dataset_header(["a"]))
            with self.assertRaisesRegex(ValueError, "native holdout"):
                export_identified_arm(fit, robot, directory, ["a"], motion,
                                      None)

    def test_torque_order_and_ownership(self):
        state = np.array([[.1, -.3], [.2, .6], [2., -1.]])
        data = mujoco.MjData(self.model)
        expected = self.arm.inverse_torque(data, *state)
        self.assertFalse(np.shares_memory(expected, data.qfrc_inverse))
        reverse = ArmDynamics._named_model(self.model, ["b", "a"], "test")
        actual = reverse.inverse_torque(data, *state[:, ::-1])
        self.assertFalse(np.shares_memory(actual, data.qfrc_inverse))
        np.testing.assert_array_equal(actual, expected[::-1])

    def run_command(self, command):
        motion = np.zeros((3, 9))
        motion[:, 0] = [0., .001, .002]
        reference = {
            "offset_rad": [0., 0.],
            "frequency_hz": 1.,
            "sin_rad": [[0.], [0.]],
            "cos_rad": [[0.], [0.]]
        }
        with patch("simulation.WARMUP_SECONDS",
                   0.), patch.object(ArmDynamics,
                                     "inverse_torque",
                                     return_value=np.array(command)):
            return rollout(self.arm,
                           self.arm, {"holdout": motion},
                           {"holdout": reference},
                           np.array([1., 2.]),
                           replay=True)

    def test_step_warning_stops_recording(self):

        def warn(model, data):
            data.warning[0].number = 1

        with patch("simulation.mujoco.mj_step", warn):
            with self.assertRaisesRegex(ValueError, "integration warning"):
                self.run_command([0., 0.])

    def test_clips_finite_commands_only(self):
        for command, expected_count in (([1., -2.], 0), ([3., -4.], 3)):
            labels, diagnostics, dense = self.run_command(command)
            self.assertEqual(diagnostics["holdout"]["saturation_steps"],
                             expected_count)
            np.testing.assert_array_equal(labels["holdout"][:, -2:],
                                          [[1., -2.]] * 3)
            np.testing.assert_array_equal(dense[:, -2:], labels["holdout"][:,
                                                                           -2:])
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, "non-finite torque"):
                self.run_command([0., value])


if __name__ == "__main__":
    unittest.main()
