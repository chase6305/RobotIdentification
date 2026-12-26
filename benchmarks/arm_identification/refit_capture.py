"""Refit a saved MuJoCo capture from its recorded encoder and torque CSVs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

# The refit CLI only needs dynamics, including when it exports a model.
if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco
import numpy as np

from arm_models import ARMS
from capture_io import output_directory, read_motion, write_median_raw
from run_experiment import (NativeUsageError, RAW_ESTIMATORS,
                            add_inertia_export_argument,
                            add_torque_alignment_arguments,
                            configure_native_threads, differentiation_metrics,
                            export_arm_fit, fit_native_arm, preprocess_training,
                            print_summary, select_torque_alignment,
                            validate_delay_search_options)

_ARM_MODEL_FILES = ("nominal.urdf", "truth.urdf")
_TRAINING_SPLITS = ("baseline", "optimized")


def _check_median_input(capture_dir, report):
    if "training_capture_aggregation" in report:
        raise ValueError(f"capture {capture_dir} is already aggregated. "
                         "Use the original captures to compute a new median.")


def collect_capture_dirs(primary_dir, repeat_paths, primary_report, arm_names):
    """Return the primary capture followed by the validated repeats."""
    if repeat_paths:
        _check_median_input(primary_dir, primary_report)
    capture_dirs = [primary_dir]
    for repeat_path in repeat_paths:
        repeat_dir = repeat_path.resolve(strict=True)
        if repeat_dir in capture_dirs:
            raise ValueError(f"duplicate repeat capture {repeat_dir}")
        repeat_report = json.loads(
            (repeat_dir / "report.json").read_text(encoding="utf-8"))
        if repeat_report["design_only"]:
            raise ValueError(
                f"repeat capture {repeat_dir} has reference points only")
        _check_median_input(repeat_dir, repeat_report)
        primary_delay = primary_report.get("torque_delay_ms", 0.0)
        repeat_delay = repeat_report.get("torque_delay_ms", 0.0)
        if (repeat_report["acquisition"] != primary_report["acquisition"] or
                repeat_delay != primary_delay):
            raise ValueError(
                f"repeat capture {repeat_dir} has different acquisition settings"
            )
        for arm_name in arm_names:
            primary_arm = primary_report["robots"][arm_name]
            repeat_arm = repeat_report["robots"].get(arm_name)
            if repeat_arm is None:
                raise ValueError(
                    f"{arm_name} is missing from repeat capture {repeat_dir}")
            if (repeat_arm["joint_names"] != primary_arm["joint_names"] or
                    repeat_arm.get("actuators") != primary_arm.get("actuators")
                    or repeat_arm["design"]["references"]
                    != primary_arm["design"]["references"]):
                raise ValueError(
                    f"{arm_name} uses different joints, drive or references in {repeat_dir}"
                )
            for filename in _ARM_MODEL_FILES:
                primary_model = primary_dir / arm_name / filename
                repeat_model = repeat_dir / arm_name / filename
                if repeat_model.read_bytes() != primary_model.read_bytes():
                    raise ValueError(
                        f"{arm_name} uses a different {filename} in {repeat_dir}"
                    )
        capture_dirs.append(repeat_dir)
    return capture_dirs


def stage_arm(source_report, arm_name, output, capture_dirs):
    arm_dirs = [capture_dir / arm_name for capture_dir in capture_dirs]
    primary_arm_dir = arm_dirs[0]
    arm_metadata = source_report["robots"][arm_name]
    output_dir = output / arm_name
    output_dir.mkdir()

    holdout_files = ("holdout.csv",)
    if source_report["replay"]:
        holdout_files += ("holdout_dense.csv",)
    for filename in (*_ARM_MODEL_FILES, "calibration.csv", *holdout_files):
        shutil.copyfile(primary_arm_dir / filename, output_dir / filename)

    joints = arm_metadata["joint_names"]
    for split in _TRAINING_SPLITS:
        filename = f"train_{split}_raw.csv"
        raw_inputs = [arm_dir / filename for arm_dir in arm_dirs]
        if len(raw_inputs) == 1:
            shutil.copyfile(raw_inputs[0], output_dir / filename)
        else:
            write_median_raw(output_dir / filename, raw_inputs, joints)
    # The native fit checks the remaining rows after this capture-specific prefix.
    for filename in holdout_files:
        read_motion(output_dir / filename, joints, max_rows=3)


def fit_training(args, source_report, arm_name, output, primary, alignment):
    arm_report = dict(source_report["robots"][arm_name])
    output_dir = output / arm_name
    joints = arm_report["joint_names"]
    if alignment is None:
        arm_report.setdefault(
            "torque_alignment",
            {"delay_ms": source_report.get("align_torque_ms", 0.0)})
        alignment = select_torque_alignment(args, output_dir, arm_report)
    arm_report["torque_alignment"] = alignment
    delay_ms = alignment["delay_ms"]

    preprocessing = preprocess_training(args, output_dir, delay_ms)
    if source_report["fit_input"] == "simulator" and delay_ms == 0.0:
        for split in _TRAINING_SPLITS:
            filename = f"train_{split}.csv"
            preprocessing[split].update(
                differentiation_metrics(
                    read_motion(output_dir / filename, joints),
                    read_motion(primary / arm_name / filename, joints),
                    len(joints)))

    arm_report["preprocessing"] = preprocessing
    arm_report["fit"], drive = fit_native_arm(args, output_dir, arm_report)
    return arm_report, drive


def refit_arms(args, source_report, arm_names, output, capture_dirs):

    search = args.search_torque_delay_ms is not None

    def stage(name, parallel):
        stage_arm(source_report, name, output, capture_dirs)
        if search and parallel:
            try:
                return select_torque_alignment(args,
                                               output / name,
                                               source_report["robots"][name],
                                               parallel=True)
            except NativeUsageError:
                # Older executables can still search serially in each worker.
                pass
        return None

    def fit(name, alignment):
        return fit_training(args, source_report, name, output, capture_dirs[0],
                            alignment)

    def finish(name, result):
        arm_report, drive = result
        export_arm_fit(args, output / name, arm_report, arm_report["fit"],
                       drive)
        return arm_report

    robots = {}
    if args.jobs == 1 or len(arm_names) == 1:
        for name in arm_names:
            alignment = stage(name, parallel=args.jobs == 2)
            robots[name] = finish(name, fit(name, alignment))
        return robots

    # Stage CSVs and export MuJoCo models on the main thread. Each native
    # fit owns a separate directory. Join all workers before staging cleanup.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        # Give both jobs to the larger search first. Its subsequent fit
        # overlaps the smaller arm's serial search and fit.
        order = sorted(arm_names,
                       key=lambda name: len(ARMS[name].joints),
                       reverse=True) if search else arm_names
        pending = {}
        for name in order:
            alignment = stage(name, parallel=not pending)
            pending[name] = pool.submit(fit, name, alignment)
        for name, future in pending.items():
            robots[name] = finish(name, future.result())
    return {name: robots[name] for name in arm_names}


def run(args):
    source_report = json.loads(
        (args.capture / "report.json").read_text(encoding="utf-8"))
    if source_report["design_only"]:
        raise ValueError("the input directory has reference points only")
    available_arms = source_report["robots"]
    arm_names = tuple(available_arms) if args.robot == "both" else (args.robot,)
    if not arm_names or any(name not in available_arms or name not in ARMS
                            for name in arm_names):
        raise ValueError("the requested arm is missing from the capture")
    capture_dirs = collect_capture_dirs(args.capture, args.repeat_capture,
                                        source_report, arm_names)
    for name, default in (("raw_estimator", "periodic-fourier"),
                          ("raw_harmonics", 7), ("raw_window", 5),
                          ("estimate_arm", False), ("estimate_payload", False)):
        if getattr(args, name) is None:
            setattr(args, name, source_report.get(name, default))
    if args.principal_inertias is None:
        args.principal_inertias = args.estimate_arm and source_report.get(
            "principal_inertias", False)
    if args.principal_inertias and not args.estimate_arm:
        raise ValueError("--principal-inertias requires --estimate-arm")
    if not args.huber_auto and args.huber_delta_nm is None:
        args.huber_auto = source_report.get("huber_auto", False)
        args.huber_delta_nm = source_report.get("huber_delta_nm", .06)
    args.executable = args.executable.resolve(strict=True)

    with output_directory(args.output, staging_prefix=".arm-refit-") as staged:
        report = write_refit(args, source_report, arm_names, staged,
                             capture_dirs)
    if args.summary:
        print_summary(report)
    print(args.output / "report.json")


def write_refit(args, source_report, arm_names, output, capture_dirs):
    manual_delay_ms = args.align_torque_ms
    if manual_delay_ms is None:
        recorded_delay_ms = source_report.get("align_torque_ms", 0.0)
        manual_delay_ms = (0.0 if args.search_torque_delay_ms is not None else
                           recorded_delay_ms)
    capture_version = source_report.get("capture_mujoco_version",
                                        source_report["mujoco_version"])
    report = dict(
        source_report,
        refit_source=str(capture_dirs[0]),
        capture_mujoco_version=capture_version,
        mujoco_version=mujoco.__version__,
        numpy_version=np.__version__,
        fit_input="raw",
        raw_estimator=args.raw_estimator,
        raw_harmonics=args.raw_harmonics,
        raw_window=args.raw_window,
        align_torque_ms=manual_delay_ms,
        search_torque_delay_ms=args.search_torque_delay_ms,
        huber_auto=args.huber_auto,
        huber_delta_nm=None if args.huber_auto else args.huber_delta_nm,
        estimate_arm=args.estimate_arm,
        estimate_payload=args.estimate_payload)
    if args.principal_inertias:
        report["principal_inertias"] = True
    else:
        report.pop("principal_inertias", None)
    report["robots"] = refit_arms(args, source_report, arm_names, output,
                                  capture_dirs)
    if len(capture_dirs) > 1:
        report["training_capture_aggregation"] = {
            "method": "median",
            "captures": [str(path) for path in capture_dirs],
        }
    destination = output / "report.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",
                        type=Path,
                        help="existing arm experiment directory")
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--output",
                        type=Path,
                        required=True,
                        help="new refit directory")
    parser.add_argument("--robot", choices=("both", *ARMS), default="both")
    parser.add_argument(
        "--jobs",
        type=int,
        choices=(1, 2),
        default=1,
        help="concurrent arm fits or single-arm delay solves (default: 1)")
    parser.add_argument(
        "--repeat-capture",
        type=Path,
        action="append",
        default=[],
        help="add a synchronized capture to the sample-wise median")
    parser.add_argument("--raw-estimator", choices=RAW_ESTIMATORS)
    parser.add_argument("--raw-window", type=int)
    parser.add_argument("--raw-harmonics", type=int)
    add_torque_alignment_arguments(parser)
    add_inertia_export_argument(parser)
    parser.add_argument("--estimate-arm", action=argparse.BooleanOptionalAction)
    parser.add_argument("--estimate-payload",
                        action=argparse.BooleanOptionalAction)
    parser.add_argument("--summary", action="store_true")
    huber = parser.add_mutually_exclusive_group()
    huber.add_argument("--huber-auto", action="store_true")
    huber.add_argument("--huber-delta-nm", type=float)
    args = parser.parse_args()
    validate_delay_search_options(parser, args)
    configure_native_threads(args.jobs)
    try:
        args.capture = args.capture.resolve(strict=True)
        run(args)
    except (KeyError, OSError, ET.ParseError, ValueError) as error:
        print(f"arm refit: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
