"""Regression checks on the benchmark demo, including a payload cycle."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from capture_io import read_motion
from compare_gravity import compare
from gravity_compensation import export
from reference_plan import ARMS


def check(directory, name, output):
    joints = ARMS[name].joints
    motion = read_motion(directory / name / "holdout.csv", joints)
    static = output / "gravity.csv"
    export(directory, name, static)
    values = np.loadtxt(static, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(values[:, 0], motion[:, 0])
    if not np.isfinite(values).all():
        raise ValueError("invalid gravity CSV")
    for key, on, off in (("fixed", None, None), ("cycle", .5, 1.5)):
        folder = output / key
        results = compare(directory, folder, name, 2., 0, on, off)
        for mode in ("identified_arm", "identified_payload"):
            fit = results[mode]
            if (fit["saturated_steps"] or fit["peak_height_error_mm"] > 1. or
                    fit["joint_rmse_rad"]
                    >= results["nominal"]["joint_rmse_rad"]):
                raise ValueError(f"{name} {key} {mode} failed pose holding")

        def read(mode):
            return np.loadtxt(folder / (mode + ".csv"),
                              delimiter=",",
                              skiprows=1)

        fitted = read("identified_arm")
        if on is None:
            np.testing.assert_allclose(fitted[0, 1 + len(joints):-1],
                                       values[0, 1:],
                                       rtol=0.,
                                       atol=1e-12)
        else:
            nominal = read("nominal")
            start, end = [int(round(t / fitted[1, 0])) for t in (on, off)]
            np.testing.assert_array_equal(fitted[:start], nominal[:start])
            np.testing.assert_array_equal(fitted[start, 1:1 + len(joints)],
                                          nominal[start, 1:1 + len(joints)])
            # Compensation changes at both transitions, without a position reset.
            for step in (start, end):
                delta = fitted[step] - fitted[step - 1]
                if (np.max(abs(delta[1:1 + len(joints)])) > 1e-4 or
                        np.max(abs(delta[1 + len(joints):-1])) < .05):
                    raise ValueError(
                        f"{name} invalid payload transition at {step}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for robot in ARMS:
        with TemporaryDirectory() as folder:
            check(args.directory, robot, Path(folder))
            print(robot, "gravity checks passed")
