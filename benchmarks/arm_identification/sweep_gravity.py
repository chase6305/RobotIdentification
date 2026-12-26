"""Measure pose holding across a range of holdout rows and load signal delays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from capture_io import output_directory
from compare_gravity import prepare
from reference_plan import ARMS


def sweep(directory,
          output,
          name,
          *,
          seconds=2.,
          attach=None,
          detach=None,
          start=0,
          stop=None,
          stride=1,
          max_delay_steps=0,
          delay_stride=1):
    experiment = prepare(directory, name, seconds, attach, detach)
    count = len(experiment.targets)
    if stop is None:
        stop = count
    if not 0 <= start < stop <= count or stride < 1:
        raise ValueError(
            "expected a nonempty holdout range and positive stride")
    poses = range(start, stop, stride)
    if max_delay_steps < 0 or delay_stride < 1:
        raise ValueError("expected nonnegative delay and positive delay stride")
    # Validate the upper bound even when the stride would skip it.
    experiment.schedules(max_delay_steps)
    delays = range(0, max_delay_steps + 1, delay_stride)
    dt = experiment.timestep
    report = dict(robot=name,
                  pose_start=start,
                  pose_stop=stop,
                  pose_stride=stride,
                  pose_count=len(poses),
                  steps=experiment.steps,
                  timestep_s=dt,
                  attach_step=experiment.attach_step,
                  detach_step=experiment.detach_step,
                  delay_stride=delay_stride,
                  max_delay_steps=max_delay_steps,
                  delay_count=len(delays))
    with output_directory(output, staging_prefix=".sweep-") as stage:
        with (stage / "trials.csv").open(
                "w", newline="") as trials, (stage / "summary.csv").open(
                    "w", newline="") as summary:
            write_trials(experiment, name, poses, delays, trials, summary)
        (stage / "report.json"
        ).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def write_trials(experiment, name, poses, delays, trials, summary):
    """Keep only one group of peak errors and one simulated trace at a time."""
    rows, groups = csv.writer(trials), csv.writer(summary)
    labels = ["delay_steps", "delay_s", "controller"]
    groups.writerow(labels + [
        "poses", "median_peak_mm", "p95_peak_mm", "worst_peak_mm", "worst_pose",
        "saturated_steps"
    ])
    header = False
    dt = experiment.timestep
    for delay in delays:
        for key, schedule in experiment.schedules(delay).items():
            # The two baselines have no model switch at any delay.
            if delay and len(schedule) == 1:
                continue
            group = [delay, delay * dt, key]
            peaks = np.empty(len(poses))
            saturation = 0
            for i, pose in enumerate(poses):
                try:
                    result = experiment.run(pose, schedule)[1]
                except ValueError as exc:
                    raise ValueError(
                        f"{name} {key} pose {pose}, delay {delay} steps: {exc}"
                    ) from exc
                if not header:
                    rows.writerow(labels + ["pose", *result])
                    header = True
                rows.writerow([*group, pose, *result.values()])
                peaks[i] = result["peak_height_error_mm"]
                saturation += result["saturated_steps"]
            worst = int(np.argmax(peaks))
            groups.writerow([
                *group,
                len(poses), *np.percentile(peaks, [50, 95]), peaks[worst],
                poses[worst], saturation
            ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--robot",
                        choices=tuple(ARMS),
                        required=True,
                        dest="name")
    parser.add_argument("--seconds", type=float, default=2.)
    parser.add_argument("--attach-at", dest="attach", type=float)
    parser.add_argument("--detach-at", dest="detach", type=float)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, help="exclusive holdout row index")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-delay-steps",
                        type=int,
                        default=0,
                        help="inclusive upper bound in plant steps")
    parser.add_argument("--delay-stride", type=int, default=1)
    args = parser.parse_args()
    try:
        report = sweep(**vars(args))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    print(
        f"{args.name}: {report['pose_count']} poses, {report['delay_count']} delay settings"
    )


if __name__ == "__main__":
    main()
