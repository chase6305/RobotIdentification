"""Regression checks on the benchmark demo, including a payload cycle."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from capture_io import read_motion
from compare_gravity import compare
from gravity_compensation import export
from reference_plan import ARMS
from sweep_gravity import sweep


def check_sweep(directory, name, output):
    ref = {}
    for label in ("cycle", "delayed"):
        report = json.loads((output / label / "comparison.json").read_text())
        ref[report.get("switch_delay_steps", 0)] = report["results"]
    delay = max(ref)
    folder = output / "sweep"
    sweep(directory,
          folder,
          name,
          attach=.5,
          detach=1.5,
          stop=3,
          stride=2,
          max_delay_steps=delay,
          delay_stride=delay)
    with (folder / "trials.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (folder / "summary.csv").open() as stream:
        groups = list(csv.DictReader(stream))
    # Two poses, four controllers at zero delay, two at nonzero delay.
    if len(rows) != 12 or len(groups) != 6:
        raise ValueError("unexpected sweep size")
    for group in groups:
        lag = int(group["delay_steps"])
        key = group["controller"]
        trials = [
            r for r in rows
            if int(r["delay_steps"]) == lag and r["controller"] == key
        ]
        if [r["pose"] for r in trials] != ["0", "2"]:
            raise ValueError("unexpected holdout selection")
        for metric, expected in ref[lag][key].items():
            if float(trials[0][metric]) != expected:
                raise ValueError(f"sweep mismatch for {key} {metric}")
        peaks = [float(r["peak_height_error_mm"]) for r in trials]
        actual = [
            float(group[k])
            for k in ("median_peak_mm", "p95_peak_mm", "worst_peak_mm")
        ]
        np.testing.assert_allclose(actual, np.percentile(peaks, [50, 95, 100]))
        if int(group["worst_pose"]) != 2 * np.argmax(peaks):
            raise ValueError("wrong worst pose")


def check(directory, name, output):
    joints = ARMS[name].joints
    motion = read_motion(directory / name / "holdout.csv", joints)
    static = output / "gravity.csv"
    export(directory, name, static)
    values = np.loadtxt(static, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(values[:, 0], motion[:, 0])
    if not np.isfinite(values).all():
        raise ValueError("invalid gravity CSV")
    rejected = output / "invalid"
    for on, delay in [(None, .1), (.5, -.1), (.5, np.nan), (.5, 1.5)]:
        try:
            compare(directory, rejected, name, 2., 0, on, switch_delay=delay)
        except ValueError as exc:
            if "delay" not in str(exc) or rejected.exists():
                raise
        else:
            raise ValueError("accepted an invalid controller delay")
    cases = [
        ("fixed", None, None, 0.),
        ("cycle", .5, 1.5, 0.),
        ("delayed", .5, 1.5, .05),
    ]
    for key, on, off, delay in cases:
        folder = output / key
        results = compare(directory, folder, name, 2., 0, on, off, delay)
        lag = 0
        if delay:
            report = json.loads((folder / "comparison.json").read_text())
            lag = round(delay / report["timestep_s"])
            if report["switch_delay_steps"] != lag or not lag:
                raise ValueError("unexpected compensation delay")
            for mode in ("feedback", "nominal"):
                filename = mode + ".csv"
                reference = output / "cycle" / filename
                if (folder / filename).read_bytes() != reference.read_bytes():
                    raise ValueError("switch delay changed a baseline")
        for mode in ("identified_arm", "identified_payload"):
            fit = results[mode]
            if (fit["saturated_steps"] or
                (not delay and fit["peak_height_error_mm"] > 1.) or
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
            start, end = [round(t / fitted[1, 0]) + lag for t in (on, off)]
            np.testing.assert_array_equal(fitted[:start], nominal[:start])
            np.testing.assert_array_equal(fitted[start, 1:1 + len(joints)],
                                          nominal[start, 1:1 + len(joints)])
            # A delayed switch occurs while the arm is already moving.
            max_motion = 1e-3 if delay else 1e-4
            for step in (start, end):
                delta = fitted[step] - fitted[step - 1]
                if (np.max(abs(delta[1:1 + len(joints)])) > max_motion or
                        np.max(abs(delta[1 + len(joints):-1])) < .05):
                    raise ValueError(
                        f"{name} invalid payload transition at {step}")

    check_sweep(directory, name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for robot in ARMS:
        with TemporaryDirectory() as folder:
            check(args.directory, robot, Path(folder))
            print(robot, "gravity checks passed")
