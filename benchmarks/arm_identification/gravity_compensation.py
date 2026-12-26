"""Compute offline static holding torques from an exported arm fit."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from capture_io import dataset_header, read_motion
from reference_plan import ARMS
from simulation import ArmDynamics


class Gravity:
    """Static inverse dynamics with a private zero-velocity workspace."""

    def __init__(self, arm):
        self.arm = arm
        self.data = mujoco.MjData(arm.model)

    def evaluate(self, pose):
        """Return model gravity in requested order, valid until the next call."""
        model, data = self.arm.model, self.data
        data.qpos[self.arm.positions] = pose
        # At rest all velocity terms stay zero. Only refresh the transforms
        # and subtree centers of mass needed for the bias pass of RNE.
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_rne(model, data, 0, data.qfrc_bias)
        return data.qfrc_bias[self.arm.dofs]


def holding_torques(arm, positions):
    """Return g(q) in the requested joint order, in N m."""
    q = np.asarray(positions, dtype=float)
    model = arm.model
    if q.ndim != 2 or q.shape[1] != model.nq or not np.isfinite(q).all():
        raise ValueError("expected one finite angle per joint and pose")
    gravity = Gravity(arm)
    result = np.empty_like(q)
    for i, pose in enumerate(q):
        result[i] = gravity.evaluate(pose)
    if not np.isfinite(result).all():
        raise ValueError("non-finite gravity compensation")
    return result


def export(directory, robot, output, model="identified_arm"):
    joints = ARMS[robot].joints
    root = directory / robot
    arm = ArmDynamics.from_mjcf(root / (model + ".xml"), joints)
    motion = read_motion(root / "holdout.csv", joints)
    torque = holding_torques(arm, motion[:, 1:1 + len(joints)])
    labels = dataset_header(joints, fields=("tau_gravity_nm",))
    with output.open("x", encoding="utf-8") as stream:
        np.savetxt(stream,
                   np.column_stack((motion[:, 0], torque)),
                   delimiter=",",
                   fmt="%.17g",
                   header=",".join(labels),
                   comments="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--robot", choices=tuple(ARMS), required=True)
    parser.add_argument("--model",
                        choices=("identified_arm", "identified_payload"),
                        default="identified_arm")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        export(args.directory, args.robot, args.output, args.model)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
