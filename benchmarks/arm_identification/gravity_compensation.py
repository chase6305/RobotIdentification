"""Compute offline static holding torques from an exported arm fit."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from capture_io import dataset_header, read_motion
from reference_plan import ARMS
from simulation import ArmDynamics


def holding_torques(arm, positions):
    """Return g(q) in the requested joint order, in N m."""
    q = np.asarray(positions, dtype=float)
    model = arm.model
    if q.ndim != 2 or q.shape[1] != model.nq or not np.isfinite(q).all():
        raise ValueError("expected one finite angle per joint and pose")
    data = mujoco.MjData(model)
    data.qvel[:] = 0.
    result = np.empty_like(q)
    for i, pose in enumerate(q):
        data.qpos[arm.positions] = pose
        # At rest the Coriolis and centrifugal terms vanish. Read only
        # the bias, excluding actuator, passive and constraint forces.
        mujoco.mj_forward(model, data)
        result[i] = data.qfrc_bias[arm.dofs]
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
