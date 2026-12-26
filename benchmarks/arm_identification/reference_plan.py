"""Arm specifications and Fourier reference states for offline point checks."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Arm:
    urdf: str
    base: str
    joints: tuple[str, ...]
    flange_joint: str
    flange_z_sign: int
    fixed_joints: tuple[str, ...] = ()


ARMS = {
    "pm01":
        Arm("Engineai_PM01/urdf/robot.urdf",
            "LINK_TORSO_YAW",
            ("J13_SHOULDER_PITCH_L", "J14_SHOULDER_ROLL_L",
             "J15_SHOULDER_YAW_L", "J16_ELBOW_PITCH_L", "J17_ELBOW_YAW_L"),
            flange_joint="J_FIXED_ELBOW_END_L",
            flange_z_sign=-1,
            fixed_joints=("J_FIXED_ELBOW_END_L",)),
    "openarm":
        Arm("OpenArm/left_arm.urdf",
            "left_arm_base",
            ("SHOULDER_PITCH_L_J1", "SHOULDER_ROLL_L_J2", "ELBOW_PITCH_L_J3",
             "ELBOW_YAW_L_J4", "WRIST_PITCH_L_J5", "WRIST_YAW_L_J6",
             "WRIST_ROLL_L_J7"),
            flange_joint="LEFT_HAND_CONNECTOR",
            flange_z_sign=1),
}


def harmonic_states(coefficients, time):
    offset = np.asarray(coefficients["offset_rad"])
    sine = np.asarray(coefficients["sin_rad"])
    cosine = np.asarray(coefficients["cos_rad"])
    omega = 2.0 * np.pi * coefficients["frequency_hz"] * np.arange(
        1, sine.shape[1] + 1)
    angle = time[:, np.newaxis] * omega
    sin_angle, cos_angle = np.sin(angle), np.cos(angle)
    position = offset + sin_angle @ sine.T + cos_angle @ cosine.T
    velocity = cos_angle @ (omega * sine).T - sin_angle @ (omega * cosine).T
    acceleration = -sin_angle @ (omega**2 * sine).T - cos_angle @ (omega**2 *
                                                                   cosine).T
    return position, velocity, acceleration


def matches_reference_states(coefficients, points, dof):
    """Compare all recorded q, dq and ddq columns in blocks."""
    block_rows = 4096
    for start in range(0, len(points), block_rows):
        block = points[start:start + block_rows]
        state = np.hstack(harmonic_states(coefficients, block[:, 0]))
        recorded = block[:, 1:-dof]
        if state.shape != recorded.shape or not np.allclose(
                state, recorded, rtol=0.0, atol=1e-12):
            return False
    return True
