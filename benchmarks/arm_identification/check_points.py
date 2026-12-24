"""Verify exported joint references against their plan and Fourier coefficients."""

import argparse
import json
from pathlib import Path

import numpy as np

from arm_models import ARMS
from capture_io import reference_blocks
from simulation import harmonic_states, matches_reference_states


def check(path, sample_count=None, robot=None):
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    count = report["sample_count"]
    if not report["design_only"] or type(count) is not int or count < 3:
        raise ValueError("expected a point plan with at least three samples")
    if sample_count is not None and sample_count != count:
        raise ValueError(f"expected {sample_count} points, got {count}")
    robots = report["robots"]
    if not robots or not set(robots).issubset(ARMS):
        raise ValueError("missing or unknown arm in point plan")
    if robot is not None:
        requested = set(ARMS) if robot == "both" else {robot}
        if set(robots) != requested:
            raise ValueError(f"expected a point plan for {robot}")
    for name, data in robots.items():
        joints = ARMS[name].joints
        if tuple(data["joint_names"]) != joints:
            raise ValueError(f"{name}: wrong joint order in point plan")
        limits = data["design"]["kinematic_limits"]
        references = data["design"]["references"]
        for split in ("baseline", "optimized", "holdout"):
            coefficients = references[split]
            filename = path / name / f"{split}_states.csv"
            duration = report["holdout_period_s" if split ==
                              "holdout" else "training_period_s"]
            for points, expected in reference_blocks(filename, joints, count,
                                                     duration):
                np.testing.assert_allclose(
                    points[:, 0],
                    expected,
                    rtol=1e-14,
                    atol=0.,
                    err_msg=f"{name}/{split}: timestamps")
                if not matches_reference_states(coefficients, points,
                                                len(joints)):
                    raise ValueError(
                        f"{name}/{split}: joint states disagree with the Fourier coefficients"
                    )
            dense_time = np.linspace(0.0, duration, 1001)
            q, dq, ddq = harmonic_states(coefficients, dense_time)
            if (np.any(q < limits["minimum_position_rad"]) or
                    np.any(q > limits["maximum_position_rad"]) or
                    np.any(np.abs(dq) > limits["maximum_velocity_rad_s"]) or
                    np.any(
                        np.abs(ddq) > limits["maximum_acceleration_rad_s2"])):
                raise ValueError(
                    f"{name}/{split}: exported trajectory violated its limits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--sample-count",
                        type=int,
                        help="require this many points per trajectory")
    parser.add_argument("--robot",
                        choices=("both", *ARMS),
                        help="require exactly this selection of arms")
    args = parser.parse_args()
    try:
        check(args.plan, args.sample_count, args.robot)
    except (OSError, ValueError, KeyError, AssertionError) as error:
        parser.error(str(error))
