"""Choose a pickup time with independently delayed load and release signals."""

import argparse
import csv
from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
import subprocess

from capture_io import output_directory
from compare_tracking import DEFAULT_EXECUTABLE, MODELS, prepare
from reference_plan import ARMS


@dataclass
class Candidate:
    start: int
    peak: float = -1.
    pair: tuple = ()
    tested: int = 0
    saturated: bool = False

    @property
    def rank(self):
        return self.peak, self.start

    def observe(self, pair, metrics):
        self.tested += 1
        value = metrics["peak_point_error_mm"]
        if value > self.peak or (value == self.peak and pair < self.pair):
            self.peak, self.pair = value, pair
        self.saturated = bool(metrics["saturated_steps"])


def search(starts, pickups, releases, simulate, record, *, peak_limit_mm=None):
    """Minimize the maximum peak on a finite grid, breaking ties by start.

    A partially observed maximum is a lower bound, even for nonmonotone
    tracking errors. Only a fully tested, unsaturated candidate can supply
    the upper bound. No extrapolation from the corners is needed.
    """
    if peak_limit_mm is not None and (not math.isfinite(peak_limit_mm) or
                                      peak_limit_mm < 0):
        raise ValueError("expected a finite nonnegative peak limit")
    candidates = [Candidate(start) for start in starts]
    corners = list(
        dict.fromkeys([(pickups[-1], releases[-1]), (0, releases[-1]),
                       (pickups[-1], 0)]))
    best = None

    def can_prune(rank):
        # Even after finding the optimum, finish all candidates that
        # might pass the requested inclusive limit.
        return (best is not None and rank >= best.rank and
                (peak_limit_mm is None or rank[0] > peak_limit_mm))

    def evaluate(candidate, pairs):
        # The simulator and consumer need independent iterators. The second
        # pass generates one row of the delay matrix at a time.
        trials = simulate(candidate.start, pairs())
        for pair, metrics in zip(pairs(), trials, strict=True):
            record(candidate.start, pair, metrics)
            candidate.observe(pair, metrics)
            if candidate.saturated or can_prune(candidate.rank):
                break

    def remaining():
        for a in reversed(pickups):
            for b in reversed(releases):
                if (a, b) not in corners:
                    yield a, b

    # A single pair often rules out most of the grid. Defer the
    # other corners until the candidate reaches the front of the queue.
    queue = []
    count = len(pickups) * len(releases)
    for candidate in candidates:
        evaluate(candidate, lambda: iter(corners[:1]))
        if not candidate.saturated:
            queue.append((candidate.rank, candidate))
    heapq.heapify(queue)
    while queue:
        rank, candidate = heapq.heappop(queue)
        if can_prune(rank):
            break
        if candidate.tested < len(corners):
            evaluate(candidate, lambda: iter(corners[1:]))
            if candidate.saturated:
                continue
            if queue and candidate.rank > queue[0][0]:
                heapq.heappush(queue, (candidate.rank, candidate))
                continue
        if candidate.tested < count:
            evaluate(candidate, remaining)
        if (not candidate.saturated and candidate.tested == count and
            (best is None or candidate.rank < best.rank)):
            best = candidate
    return candidates, best


def optimize(directory,
             output,
             executable,
             name,
             first,
             last,
             stride,
             duration,
             max_attach,
             max_detach,
             delay_stride=1,
             *,
             model=MODELS[0],
             peak_limit_mm=None):
    if (not 0 < first <= last or min(stride, duration, delay_stride) < 1 or
            not 0 <= max_attach < duration or max_detach < 0):
        raise ValueError("invalid pickup grid, carry duration or signal delay")
    experiment = prepare(directory,
                         executable,
                         name,
                         first,
                         first + duration,
                         event_steps=True,
                         model=model)
    experiment.with_events(last, last + duration).cycle.check_delay(max_detach)
    starts = range(first, last + 1, stride)

    def axis(limit):
        # Always cover the specified upper bound even for an uneven stride.
        return [*range(0, limit, delay_stride), limit]

    pickups, releases = axis(max_attach), axis(max_detach)
    count = len(pickups) * len(releases)

    simulate = experiment.pickup_simulator(starts, duration)
    with output_directory(output, staging_prefix=".optimize-") as stage:
        with (stage / "tested.csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow([
                "attach_step", "attach_delay_steps", "detach_delay_steps",
                "peak_point_error_mm", "peak_point_step", "saturated_steps"
            ])

            def record(start, pair, metrics):
                rows.writerow([
                    start, *pair, metrics["peak_point_error_mm"],
                    metrics["peak_point_step"], metrics["saturated_steps"]
                ])

            candidates, best = search(starts,
                                      pickups,
                                      releases,
                                      simulate,
                                      record,
                                      peak_limit_mm=peak_limit_mm)
        with (stage / "candidates.csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow([
                "attach_step", "detach_step", "status", "tested_pairs",
                "observed_peak_mm", "attach_delay_steps", "detach_delay_steps"
            ])
            for item in candidates:
                status = "saturated" if item.saturated else (
                    "complete" if item.tested == count else "pruned")
                rows.writerow([
                    item.start, item.start + duration, status, item.tested,
                    item.peak, *item.pair
                ])
        choice = None
        if best:
            choice = dict(attach_step=best.start,
                          detach_step=best.start + duration,
                          worst_attach_delay_steps=best.pair[0],
                          worst_detach_delay_steps=best.pair[1],
                          worst_peak_mm=best.peak)
        report = dict(robot=name,
                      model=model,
                      controller="full",
                      steps=experiment.cycle.steps,
                      timestep_s=experiment.cycle.timestep,
                      reference_sha256=experiment.reference_sha256,
                      first_attach_step=first,
                      last_attach_step=last,
                      attach_stride=stride,
                      duration_steps=duration,
                      max_attach_delay_steps=max_attach,
                      max_detach_delay_steps=max_detach,
                      delay_stride=delay_stride,
                      candidates=len(starts),
                      pairs_per_candidate=count,
                      evaluated=sum(c.tested for c in candidates),
                      choice=choice)
        if peak_limit_mm is not None:
            ranges = []
            for c in candidates:
                if c.saturated or c.peak > peak_limit_mm:
                    continue
                if ranges and ranges[-1][1] + stride == c.start:
                    ranges[-1][1] = c.start
                else:
                    ranges.append([c.start, c.start])
            report.update(peak_limit_mm=peak_limit_mm, acceptable_ranges=ranges)
        (stage / "report.json"
        ).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--robot", choices=tuple(ARMS), required=True)
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--executable", type=Path, default=DEFAULT_EXECUTABLE)
    parser.add_argument("--first-attach-step", type=int, required=True)
    parser.add_argument("--last-attach-step", type=int, required=True)
    parser.add_argument("--attach-stride", type=int, default=1)
    parser.add_argument("--duration-steps", type=int, required=True)
    parser.add_argument("--max-attach-delay-steps", type=int, required=True)
    parser.add_argument("--max-detach-delay-steps", type=int, required=True)
    parser.add_argument("--delay-stride", type=int, default=1)
    parser.add_argument("--peak-limit-mm",
                        type=float,
                        help="also find every pickup meeting this peak limit")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = optimize(args.directory,
                          args.output,
                          args.executable,
                          args.robot,
                          args.first_attach_step,
                          args.last_attach_step,
                          args.attach_stride,
                          args.duration_steps,
                          args.max_attach_delay_steps,
                          args.max_detach_delay_steps,
                          args.delay_stride,
                          model=args.model,
                          peak_limit_mm=args.peak_limit_mm)
    except (OSError, ValueError, RuntimeError, KeyError,
            subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    if report["choice"]:
        print(json.dumps(report["choice"]))
    else:
        print("All candidates saturated")


if __name__ == "__main__":
    main()
