"""Cross-check C++ reference terms and MuJoCo tracking on the demo capture."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from capture_io import read_motion
from check_dynamics import drive_parameters
from compare_tracking import compare, prepare, reference_points
from reference_plan import ARMS
from simulation import ArmDynamics, inverse_dynamics
from sweep_tracking import sweep
from optimize_tracking import optimize
from verify_tracking import verify


def check(directory, executable, name, output):
    joints = ARMS[name].joints
    root = directory / name
    robot = json.loads((directory / "report.json").read_text())["robots"][name]
    motion = read_motion(root / "holdout_dense.csv", joints)
    n = len(joints)
    drive = drive_parameters(robot)
    experiment = prepare(directory, executable, name, 1.5, 4.5)
    cycle = experiment.cycle
    # Read each URDF independently. Only the payload-only fit gets the
    # known drive prior. Check it against the simulated plant coefficients.
    payload = prepare(directory,
                      executable,
                      name,
                      1.5,
                      4.5,
                      model="identified_payload")
    plant = cycle.plants[0]
    prior = np.vstack([
        plant.model.dof_armature[plant.dofs],
        plant.model.dof_damping[plant.dofs]
    ])
    cases = (("nominal", experiment.empty, drive), ("identified_arm",
                                                    experiment.loaded, drive),
             ("nominal", payload.empty, prior), ("identified_payload",
                                                 payload.loaded, prior))
    samples = motion[::31]
    stationary = samples.copy()
    stationary[:, n + 1:] = 0.
    for key, terms, coefficients in cases:
        arm = ArmDynamics.from_urdf(root / (key + ".urdf"),
                                    joints,
                                    coefficients.T,
                                    principal_inertias=True)
        expected = inverse_dynamics(arm, {
            "full": samples,
            "gravity": stationary
        })
        for mode in expected:
            np.testing.assert_allclose(terms[mode][::31],
                                       expected[mode][:, -n:],
                                       rtol=0.,
                                       atol=1e-8)
        np.testing.assert_allclose(terms["gravity_friction"] - terms["gravity"],
                                   experiment.v * coefficients[1],
                                   rtol=0.,
                                   atol=1e-12)
    lag = cycle.delay_steps(.05)
    shifted = experiment.terms("full", lag)
    loaded = np.zeros(len(motion), dtype=bool)
    loaded[cycle.attach_step + lag:cycle.detach_step + lag] = True
    np.testing.assert_array_equal(shifted[loaded],
                                  experiment.loaded["full"][loaded])
    np.testing.assert_array_equal(shifted[~loaded],
                                  experiment.empty["full"][~loaded])
    results = compare(directory, output, executable, name, 1.5, 4.5)
    for mode, metrics in results.items():
        trace = np.loadtxt(output / (mode + ".csv"), delimiter=",", skiprows=1)
        np.testing.assert_allclose(trace[:, 0],
                                   motion[:, 0],
                                   rtol=0.,
                                   atol=1e-12)
        q = trace[:, 1:n + 1]
        points = reference_points(cycle.plants[0], q, cycle.parent,
                                  cycle.center)
        distance = np.linalg.norm(points - experiment.points, axis=1) * 1000.
        np.testing.assert_allclose(trace[:, -1], distance, rtol=0., atol=1e-10)
        np.testing.assert_allclose(metrics["joint_rmse_rad"],
                                   np.sqrt(np.mean((q - experiment.q)**2)))
        if metrics["saturated_steps"] or (abs(trace[:, n + 1:-1])
                                          > cycle.effort).any():
            raise ValueError(f"{name} {mode} saturated")
    if not (results["full"]["peak_point_error_mm"] < 1. and
            results["full"]["joint_rmse_rad"] < results["gravity"]
            ["joint_rmse_rad"] < results["feedback"]["joint_rmse_rad"]):
        raise ValueError(f"{name} unexpected tracking errors")
    delayed, _ = experiment.run("full", lag)
    sync = np.loadtxt(output / "full.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(delayed[:cycle.attach_step],
                                  sync[:cycle.attach_step])
    np.testing.assert_array_equal(delayed[cycle.attach_step, 1:n + 1],
                                  sync[cycle.attach_step, 1:n + 1])
    if np.array_equal(delayed[cycle.attach_step], sync[cycle.attach_step]):
        raise ValueError("expected a torque change on the attachment step")

    grid = output / "sweep"
    start = cycle.attach_step
    duration = cycle.detach_step - start
    sweep(directory, grid, executable, name, start, start + 16, 16, duration,
          lag, lag)
    with (grid / "trials.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 4:
        raise ValueError("unexpected tracking sweep size")
    for row, (on, delay) in zip(rows, [(start, 0), (start, lag),
                                       (start + 16, 0), (start + 16, lag)],
                                strict=True):
        off = on + duration
        if [int(row[k]) for k in ("attach_step", "detach_step", "delay_steps")
           ] != [on, off, delay]:
            raise ValueError("unexpected switch grid")
        trace, metrics = experiment.with_events(on, off).run("full", delay)
        metrics.update(loaded_peak_mm=trace[on:off, -1].max(),
                       released_peak_mm=trace[off:, -1].max())
        for key, value in metrics.items():
            if float(row[key]) != value:
                raise ValueError(f"{name} sweep mismatch for {key}")

    with (grid / "timing.csv").open() as stream:
        timing = list(csv.DictReader(stream))
    peaks = np.array([float(row["peak_point_error_mm"]) for row in rows
                     ]).reshape(2, 2)
    for j, (bound, row) in enumerate(zip([0, lag], timing, strict=True)):
        best = int(np.argmin(peaks[:, :j + 1].max(axis=1)))
        worst = int(np.argmax(peaks[best, :j + 1]))
        if (int(row["max_delay_steps"]) != bound or
                int(row["attach_step"]) != start + 16 * best or
                int(row["worst_delay_steps"]) != lag * worst or
                float(row["worst_peak_mm"]) != peaks[best, worst]):
            raise ValueError(f"{name} incorrect timing selection")

    folder = output / "independent"
    report = optimize(directory,
                      folder,
                      executable,
                      name,
                      start,
                      start + 16,
                      16,
                      duration,
                      3,
                      4,
                      3,
                      peak_limit_mm=1000.)
    verify(folder)
    if report["acceptable_ranges"] != [[start, start + 16]]:
        raise ValueError("incorrect pickup interval")
    with (folder / "tested.csv").open() as stream:
        measured = {
            (int(row["attach_step"]), int(row["attach_delay_steps"]),
             int(row["detach_delay_steps"])):
                float(row["peak_point_error_mm"])
            for row in csv.DictReader(stream)
        }
    if len(measured) != report["evaluated"]:
        raise ValueError("repeated delay pair")
    options = []
    for on in [start, start + 16]:
        run = experiment.with_events(on, on + duration)
        peaks = {}
        for a in [0, 3]:
            for b in [0, 3, 4]:
                peak = run.run("full", a,
                               detach_delay=b)[1]["peak_point_error_mm"]
                if measured.pop((on, a, b), peak) != peak:
                    raise ValueError("independent tracking mismatch")
                peaks[a, b] = peak
        options.append((max(peaks.values()), on, max(peaks, key=peaks.get)))
    peak, on, pair = min(options)
    choice = report["choice"]
    if measured or (choice["worst_peak_mm"], choice["attach_step"],
                    choice["worst_attach_delay_steps"],
                    choice["worst_detach_delay_steps"]) != (peak, on, *pair):
        raise ValueError("independent optimizer disagrees with full grid")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    for robot in ARMS:
        with TemporaryDirectory() as folder:
            check(args.directory, args.executable, robot, Path(folder) / "run")
            print(robot, "tracking checks passed")
