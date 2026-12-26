"""Verify exported arm dynamics with an independent URDF reader."""

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from capture_io import check_time_order, dataset_header, read_raw_blocks, read_replay_windows
import dynamics_engines
from reference_plan import ARMS

ENGINES = {
    "pybullet": dynamics_engines.pybullet,
    "dart": dynamics_engines.dart,
    "drake": dynamics_engines.drake
}


def drive_parameters(robot):
    dof = len(robot["joint_names"])
    # The actuator metadata describes the simulated plant. Only the fitted
    # coefficients belong in the identified model.
    params = np.asarray(robot["fit"]["physical_arm_fit"]["full_parameters"],
                        dtype=float)
    driven = bool(robot.get("actuators"))
    size = (12 if driven else 10) * dof
    if params.shape != (size,) or not np.isfinite(params).all():
        raise ValueError("invalid physical arm parameter vector")
    if driven:
        return params[10 * dof:].reshape(dof, 2).T
    return np.zeros((2, dof))


def check_torques(directory, joints, expected_count, models, drive):
    n = len(joints)
    rotor, damping = drive
    header = dataset_header(joints)
    actual = read_raw_blocks(directory / "holdout.csv", header)
    native = read_raw_blocks(directory / "holdout_predicted_physical_arm.csv",
                             header)
    previous_time = -np.inf
    count = 0
    squared = dict.fromkeys(models, 0.)
    results = {name: {"max_difference_nm": -1.} for name in models}
    for measured, prediction in zip(actual, native, strict=True):
        if not np.array_equal(measured[:, :-n], prediction[:, :-n]):
            raise ValueError("native prediction has different holdout states")
        check_time_order(directory / "holdout.csv", measured[:, 0],
                         previous_time)
        previous_time = measured[-1, 0]
        q, v, a, tau = np.split(measured[:, 1:], 4, axis=1)
        motor = a * rotor + v * damping
        for name, (inverse, _) in models.items():
            torque = np.stack([inverse(*row) for row in zip(q, v, a)])
            if torque.shape != tau.shape:
                raise ValueError(
                    f"{name}: unexpected inverse dynamics output size")
            torque += motor
            if not np.isfinite(torque).all():
                raise ValueError(f"{name}: non-finite torque prediction")
            gaps = abs(torque - prediction[:, -n:])
            row, column = np.unravel_index(gaps.argmax(), gaps.shape)
            result = results[name]
            if gaps[row, column] > result["max_difference_nm"]:
                result.update(max_difference_nm=float(gaps[row, column]),
                              worst_joint=joints[column],
                              worst_time_s=float(measured[row, 0]))
            squared[name] += float(np.sum((torque - tau)**2))
        count += len(torque)
    if count < 3 or count != expected_count:
        raise ValueError("unexpected holdout sample count")
    for name, result in results.items():
        result.update(samples=count,
                      holdout_rmse_nm=math.sqrt(squared[name] / (count * n)))
    return results


def replay(windows, inverse, mass, drive, limits):
    """Match the native semi-implicit step with independent rigid-body terms."""
    rotor, damping = drive
    diagonal = np.diag(rotor)
    zero = np.zeros_like(rotor)
    lower, upper = limits
    floor = np.eye(len(rotor)) * 1.e-9
    squared = maximum = 0.
    steps = 0
    for window in windows:
        positions, velocities, _, torques = np.split(window[:, 1:], 4, axis=1)
        q = positions[0].copy()
        v = velocities[0].copy()
        simulated = np.empty_like(positions[1:])
        for i, dt in enumerate(np.diff(window[:, 0])):
            matrix = mass(q)
            if (matrix.shape != diagonal.shape or
                    not np.isfinite(matrix).all() or
                    np.max(abs(matrix - matrix.T)) > 1.e-9):
                raise ValueError("invalid replay mass matrix")
            matrix = matrix + diagonal
            # Reject non-positive and near-singular effective mass matrices.
            np.linalg.cholesky(matrix - floor)
            bias = inverse(q, v, zero) + damping * v
            if not np.isfinite(bias).all():
                raise ValueError("non-finite replay bias")
            v += dt * np.linalg.solve(matrix, torques[i] - bias)
            q += dt * v
            if not np.isfinite(q).all():
                raise ValueError("non-finite replay position")
            simulated[i] = q
        if not ((simulated >= lower) & (simulated <= upper)).all():
            raise ValueError("replay left the joint limits")
        error = simulated - positions[1:]
        squared += float(np.sum(error**2))
        steps += len(simulated)
        maximum = max(maximum, float(np.max(abs(error[-1]))))
    return {
        "windows": len(windows),
        "steps": steps,
        "position_rmse_rad": math.sqrt(squared / (steps * len(rotor))),
        "maximum_final_position_error_rad": maximum
    }


def require_close(actual, expected, label):
    difference = abs(actual - expected)
    if not math.isfinite(difference) or difference > 1.e-7:
        raise ValueError(f"{label} differs from native by {difference:.6g}")


def position_limits(path, joints):
    root = ET.parse(path)
    bounds = []
    for name in joints:
        limit = root.find(f"joint[@name='{name}']/limit")
        if limit is None:
            raise ValueError(f"missing limits on {name}")
        bounds.append([float(limit.attrib[key]) for key in ("lower", "upper")])
    lower, upper = np.asarray(bounds).T
    if not np.isfinite(bounds).all() or np.any(lower >= upper):
        raise ValueError("invalid joint limits")
    return lower, upper


def check_arm(directory, arm, robot, engines):
    if tuple(robot["joint_names"]) != arm.joints:
        raise ValueError("unexpected report joint order")
    fit = robot["fit"]
    if "physical_arm_fit" not in fit:
        raise ValueError("a whole-arm fit is required, use --estimate-arm")
    drive = drive_parameters(robot)
    path = directory / "identified_arm.urdf"
    with ExitStack() as stack:
        models = {
            name: stack.enter_context(ENGINES[name](path, arm))
            for name in engines
        }
        results = check_torques(directory, arm.joints,
                                robot["samples"]["holdout"], models, drive)
        for name, result in results.items():
            require_close(
                result["max_difference_nm"], 0.,
                f"{name} {result['worst_joint']} torque (N m) at {result['worst_time_s']:.8g} s"
            )
            require_close(result["holdout_rmse_nm"],
                          fit["physical_arm_fit"]["holdout_rmse_nm"],
                          f"{name} holdout RMSE (N m)")
        if "replay" in fit:
            native = fit["replay"]["physical_arm"]
            if native["complete_windows"] != native["windows"]:
                raise ValueError("incomplete native replay")
            windows = read_replay_windows(directory / "holdout_dense.csv",
                                          arm.joints, native["windows"],
                                          native["window_seconds"])
            limits = position_limits(path, arm.joints)
            for name, (inverse, mass) in models.items():
                metrics = replay(windows, inverse, mass, drive, limits)
                for key in ("position_rmse_rad",
                            "maximum_final_position_error_rad"):
                    require_close(metrics[key], native[key], f"{name} {key}")
                results[name]["replay"] = metrics
    return results


def check(directory, engine):
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    robots = report["robots"]
    if not isinstance(robots, dict) or not robots or set(robots) - ARMS.keys():
        raise ValueError("expected PM01 or OpenArm results")
    engines = list(ENGINES) if engine == "all" else [engine]
    results = {}
    for name, robot in robots.items():
        if report.get("replay") and "replay" not in robot["fit"]:
            raise ValueError(f"{name}: missing native replay metrics")
        try:
            results[name] = check_arm(directory / name, ARMS[name], robot,
                                      engines)
        except (KeyError, TypeError, ValueError, RuntimeError, ET.ParseError,
                np.linalg.LinAlgError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    versions = {
        name: version("dartpy" if name == "dart" else name) for name in engines
    }
    return {"engines": versions, "robots": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--engine", choices=(*ENGINES, "all"), required=True)
    parser.add_argument("--output",
                        type=Path,
                        help="new JSON file for the verification metrics")
    args = parser.parse_args()
    try:
        report = check(args.directory, args.engine)
        if args.output:
            text = json.dumps(report, indent=2, allow_nan=False)
            with args.output.open("x", encoding="utf-8") as f:
                f.write(text + "\n")
        for robot, results in report["robots"].items():
            for name, r in results.items():
                print(
                    f"{robot} {name}: {r['samples']} samples, maximum torque difference "
                    f"{r['max_difference_nm']:.3g} N m on {r['worst_joint']} at {r['worst_time_s']:.6g} s"
                )
    except ImportError as exc:
        parser.error(
            f"{exc}. Install requirements-dynamics.txt in a separate environment"
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
