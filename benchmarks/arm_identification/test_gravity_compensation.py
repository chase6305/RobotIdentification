"""Check the sign, units and ordering of static torque predictions."""

import unittest

import mujoco
import numpy as np

from gravity_compensation import holding_torques
from simulation import ArmDynamics


class GravityTest(unittest.TestCase):

    def setUp(self):
        model = mujoco.MjModel.from_xml_string("""
          <mujoco>
            <option gravity="0 0 -9.81"/>
            <worldbody>
              <body>
                <joint name="pitch" axis="0 1 0"/>
                <geom type="sphere" size=".1" pos=".5 0 0" mass="2"/>
              </body>
              <body pos="2 0 0">
                <joint name="yaw" axis="0 0 1"/>
                <geom type="sphere" size=".1" pos=".5 0 0" mass="1"/>
              </body>
            </worldbody>
          </mujoco>""")
        self.arm = ArmDynamics._named_model(model, ["yaw", "pitch"], "test")

    def test_static_balance(self):
        poses = np.array([[.1, 0.], [.2, np.pi / 2], [.3, np.pi]])
        torques = holding_torques(self.arm, poses)
        np.testing.assert_allclose(torques, [[0., -9.81], [0., 0.], [0., 9.81]],
                                   atol=1e-12)
        data = mujoco.MjData(self.arm.model)
        for pose, torque in zip(poses, torques):
            data.qpos[self.arm.positions] = pose
            data.qfrc_applied[self.arm.dofs] = torque
            mujoco.mj_forward(self.arm.model, data)
            np.testing.assert_allclose(data.qacc, 0., atol=1e-12)

    def test_invalid_poses(self):
        for bad in ([[0.]], [[np.nan, 0.]], [0., 0.]):
            with self.assertRaises(ValueError):
                holding_torques(self.arm, bad)
