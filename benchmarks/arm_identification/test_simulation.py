"""Exercise named-joint ordering and torque handling on a two-hinge model."""

import unittest
from unittest.mock import patch

import mujoco
import numpy as np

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
