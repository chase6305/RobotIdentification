"""Verify an independent-delay search from its recorded trials, without physics dependencies."""

import argparse
from collections import deque
import csv
import json
import math
from pathlib import Path


def rows(path, fields):
    with path.open(newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != fields.split():
            raise ValueError(f"unexpected header in {path.name}")
        yield from reader


def _verify(directory):
    report = json.loads((directory / "report.json").read_text())
    first, last, stride, duration, pickup, release, inc, steps = (
        report[key]
        for key in ("first_attach_step", "last_attach_step", "attach_stride",
                    "duration_steps", "max_attach_delay_steps",
                    "max_detach_delay_steps", "delay_stride", "steps"))
    if (any(
            type(i) is not int
            for i in (first, last, stride, duration, pickup, release, inc,
                      steps)) or not 0 < first <= last or
            min(stride, inc) < 1 or not 0 <= pickup < duration or release < 0 or
            last + duration + release >= steps):
        raise ValueError("invalid grid")
    starts = range(first, last + 1, stride)
    count = (1 + (pickup + inc - 1) // inc) * (1 + (release + inc - 1) // inc)
    if (report["pairs_per_candidate"] != count or
            report["candidates"] != len(starts)):
        raise ValueError("incorrect grid size")

    def valid(delay, limit):
        return delay == limit or (0 <= delay < limit and delay % inc == 0)

    pending = {}
    worst = {}
    counts = {}
    saturated = set()
    for on, a, b, peak, step, clipped in rows(
            directory / "tested.csv",
            "attach_step attach_delay_steps detach_delay_steps "
            "peak_point_error_mm peak_point_step saturated_steps"):
        on, a, b, step, clipped = map(int, (on, a, b, step, clipped))
        peak = float(peak)
        if (on not in starts or not valid(a, pickup) or not valid(b, release) or
                not math.isfinite(peak) or peak < 0 or not 0 <= step <= steps or
                not 0 <= clipped <= steps):
            raise ValueError(f"invalid trial at {on}, {a}, {b}")
        # Most pickups are pruned after one trial. Its pair is already
        # in worst. Allocate a set only if we see a second trial.
        n = counts.get(on, 0)
        if n == 1 and count > 1:
            pending[on] = {worst[on][1:]}
        if n == count or (n and (a, b) in pending[on]):
            raise ValueError(f"duplicate trial at {on}, {a}, {b}")
        counts[on] = n + 1
        if n:
            if n + 1 == count:
                # Every further row for a complete grid is a duplicate.
                del pending[on]
            else:
                pending[on].add((a, b))
        if clipped:
            saturated.add(on)
        # Minimize negative peak, breaking ties by the delay pair.
        trial = (-peak, a, b)
        worst[on] = min(trial, worst.get(on, trial))
    if sum(counts.values()) != report["evaluated"] or len(worst) != len(starts):
        raise ValueError("missing or miscounted trials")

    summaries = rows(
        directory / "candidates.csv",
        "attach_step detach_step status tested_pairs "
        "observed_peak_mm attach_delay_steps detach_delay_steps")
    for on, row in zip(starts, summaries, strict=True):
        start, off, status, n, peak, a, b = row
        expected = "saturated" if on in saturated else (
            "complete" if counts[on] == count else "pruned")
        if (int(start) != on or int(off) != on + duration or
                status != expected or int(n) != counts[on] or
            (-float(peak), int(a), int(b)) != worst[on]):
            raise ValueError(f"incorrect candidate summary at {on}")

    # A complete minimum of the observed lower bounds proves optimality.
    # No assumptions about evaluation order or monotonicity are required.
    minimum = min(((-worst[on][0], on) for on in starts if on not in saturated),
                  default=None)
    choice = None
    if minimum is not None:
        peak, on = minimum
        if counts[on] != count:
            raise ValueError(f"unresolved candidate at {on}")
        _, a, b = worst[on]
        choice = dict(attach_step=on,
                      detach_step=on + duration,
                      worst_attach_delay_steps=a,
                      worst_detach_delay_steps=b,
                      worst_peak_mm=peak)
    if choice != report["choice"]:
        raise ValueError("incorrect minimax choice")
    eligible = []
    if "peak_limit_mm" in report or "acceptable_ranges" in report:
        limit = report["peak_limit_mm"]
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("invalid peak limit")
        eligible = [
            on for on in starts
            if on not in saturated and -worst[on][0] <= limit
        ]
        if any(counts[on] != count for on in eligible):
            raise ValueError("unresolved pickup at or below peak limit")
        checked = []
        for lo, hi in report["acceptable_ranges"]:
            if (lo not in starts or hi not in starts or lo > hi or
                (checked and lo <= checked[-1] + stride)):
                raise ValueError("invalid pickup range")
            checked.extend(range(lo, hi + 1, stride))
        if checked != eligible:
            raise ValueError("incorrect acceptable pickup ranges")
    return report, {on: -worst[on][0] for on in eligible}


def verify(directory):
    return _verify(directory)[0]


def jitter_windows(peaks, jitter):
    """Find nominal pickups whose entire jitter interval passed every run."""
    if jitter < 0:
        raise ValueError("pickup jitter must be nonnegative")
    # Maintain the maximum over a consecutive 2*jitter+1 step window.
    queue = deque()
    previous = None
    best = None
    ranges = []
    for step, peak in sorted(peaks.items()):
        if previous is None or step != previous + 1:
            queue.clear()
            first = step
        previous = step
        while queue and queue[0][0] < step - 2 * jitter:
            queue.popleft()
        while queue and queue[-1][1] < peak:
            queue.pop()
        queue.append((step, peak))
        if step - first < 2 * jitter:
            continue
        center = step - jitter
        if ranges and ranges[-1][1] == center - 1:
            ranges[-1][1] = center
        else:
            ranges.append([center, center])
        worst_step, worst = queue[0]
        if best is None or worst < best["worst_peak_mm"]:
            best = dict(attach_step=center,
                        worst_peak_mm=worst,
                        worst_actual_attach_step=worst_step)
    return dict(pickup_jitter_steps=jitter,
                acceptable_ranges=ranges,
                choice=best)


def shared(directories, jitter):
    """Combine compatible threshold runs, allowing different fitted models."""
    common = None
    for directory in directories:
        report, peaks = _verify(directory)
        if "peak_limit_mm" not in report or report["attach_stride"] != 1:
            raise ValueError("need peak limits and unit pickup stride")
        settings = {
            key: report[key]
            for key in ("robot", "controller", "reference_sha256", "steps",
                        "timestep_s", "first_attach_step", "last_attach_step",
                        "duration_steps", "max_attach_delay_steps",
                        "max_detach_delay_steps", "delay_stride",
                        "peak_limit_mm")
        }
        if common is None:
            common = peaks
            base = settings
        else:
            if settings != base:
                raise ValueError("incompatible references, grids or limits")
            common = {
                step: max(common[step], peaks[step])
                for step in common.keys() & peaks.keys()
            }
    if common is None:
        raise ValueError("no search directories")
    result = jitter_windows(common, jitter)
    result.update(base)
    if result["choice"] is not None:
        choice = result["choice"]
        choice["detach_step"] = choice["attach_step"] + base["duration_steps"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument(
        "--pickup-jitter-steps",
        type=int,
        help=
        "combine threshold searches and allow this many steps of early or late pickup"
    )
    args = parser.parse_args()
    try:
        if args.pickup_jitter_steps is not None:
            print(
                json.dumps(shared(args.directory, args.pickup_jitter_steps),
                           allow_nan=False))
            return
        for directory in args.directory:
            report = verify(directory)
            print(directory, report["evaluated"], "trials verified",
                  json.dumps(report["choice"]))
    except (ValueError, TypeError, KeyError, OverflowError, OSError,
            csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
