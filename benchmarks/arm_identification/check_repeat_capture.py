"""Verify a median refit and its standalone refit against the original captures."""

from itertools import zip_longest
import json
from pathlib import Path
import sys

import numpy as np

from capture_io import check_time_order, dataset_header, read_raw_blocks


def read_report(capture):
    return json.loads((capture / "report.json").read_text(encoding="utf-8"))


def check_copy(original, copy):
    with original.open("rb") as source, copy.open("rb") as target:
        while True:
            block = source.read(65536)
            if target.read(65536) != block:
                raise ValueError(f"{copy} differs from {original}")
            if not block:
                return


def check_median(median_csv, inputs, joints):
    header = dataset_header(joints, ("q", "tau"))
    blocks = [read_raw_blocks(path, header) for path in (median_csv, *inputs)]
    checked = 0
    previous_time = -np.inf
    for observed, *samples in zip_longest(*blocks):
        if observed is None or any(rows is None or rows.shape != observed.shape
                                   for rows in samples):
            raise ValueError(
                f"length mismatch in {median_csv} after {checked} rows")

        check_time_order(median_csv, observed[:, 0], previous_time)
        previous_time = observed[-1, 0]
        for path, rows in zip(inputs, samples):
            if not np.array_equal(observed[:, 0], rows[:, 0]):
                row = checked + np.argmax(observed[:, 0] != rows[:, 0]) + 1
                raise ValueError(
                    f"timestamp mismatch with {path} in {median_csv} at data row {row}"
                )
        expected = np.median([rows[:, 1:] for rows in samples], axis=0)
        if not np.array_equal(observed[:, 1:], expected):
            offset, channel = np.unravel_index(
                np.argmax(observed[:, 1:] != expected), expected.shape)
            raise ValueError(
                f"incorrect median in {median_csv} at data row {checked + offset + 1}, {header[channel + 1]}"
            )
        checked += len(observed)
    if checked < 3:
        raise ValueError(f"too few samples in {median_csv}")


def check(median_dir, refit_dir, captures):
    primary_dir = captures[0]
    primary_report = read_report(primary_dir)
    arm_names = list(primary_report["robots"])
    aggregation = {
        "method": "median",
        "captures": [str(capture.resolve()) for capture in captures],
    }
    for output in (median_dir, refit_dir):
        report = read_report(output)
        if report["training_capture_aggregation"] != aggregation:
            raise ValueError(
                f"{output} has different training capture provenance")
        if list(report["robots"]) != arm_names:
            raise ValueError(
                f"{output} has different arms from the primary capture")

    primary_files = ["calibration.csv", "holdout.csv"]
    if primary_report["replay"]:
        primary_files.append("holdout_dense.csv")
    for arm in arm_names:
        for filename in primary_files:
            for output in (median_dir, refit_dir):
                check_copy(primary_dir / arm / filename,
                           output / arm / filename)
        joints = primary_report["robots"][arm]["joint_names"]
        for filename in ("train_baseline_raw.csv", "train_optimized_raw.csv"):
            median_csv = median_dir / arm / filename
            inputs = [capture / arm / filename for capture in captures]
            check_median(median_csv, inputs, joints)
            check_copy(median_csv, refit_dir / arm / filename)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(
            "usage: check_repeat_capture.py MEDIAN REFIT CAPTURE REPEAT [REPEAT ...]"
        )
    median_dir, refit_dir, *captures = map(Path, sys.argv[1:])
    check(median_dir, refit_dir, captures)
