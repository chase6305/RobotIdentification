"""Sweep attachment times and delayed model switches during full feedforward."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

from capture_io import output_directory
from compare_tracking import DEFAULT_EXECUTABLE, MODELS, prepare
from reference_plan import ARMS


def sweep(directory,
          output,
          executable,
          name,
          first,
          last,
          stride,
          duration,
          max_delay,
          delay_stride=1,
          *,
          model=MODELS[0]):
    if not 0 < first <= last or min(stride, duration,
                                    delay_stride) < 1 or max_delay < 0:
        raise ValueError("invalid attachment or delay grid")
    experiment = prepare(directory,
                         executable,
                         name,
                         first,
                         first + duration,
                         event_steps=True,
                         model=model)
    cycle = experiment.cycle
    experiment.with_events(last, last + duration).cycle.check_delay(max_delay)
    starts = range(first, last + 1, stride)
    delays = range(0, max_delay + 1, delay_stride)
    report = dict(robot=name,
                  model=model,
                  controller="full",
                  steps=cycle.steps,
                  timestep_s=cycle.timestep,
                  reference_sha256=experiment.reference_sha256,
                  first_attach_step=first,
                  last_attach_step=last,
                  attach_stride=stride,
                  duration_steps=duration,
                  max_delay_steps=max_delay,
                  delay_stride=delay_stride,
                  trials=len(starts) * len(delays))
    with output_directory(output, staging_prefix=".tracking-sweep-") as stage:
        with (stage / "trials.csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            for start in starts:
                run = experiment.with_events(start, start + duration)
                for delay, metrics in zip(delays,
                                          run.sweep("full", delays),
                                          strict=True):
                    if start == first and delay == 0:
                        rows.writerow([
                            "attach_step", "detach_step", "delay_steps",
                            *metrics
                        ])
                    rows.writerow(
                        [start, start + duration, delay, *metrics.values()])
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
    parser.add_argument("--max-delay-steps", type=int, default=0)
    parser.add_argument("--delay-stride", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = sweep(args.directory,
                       args.output,
                       args.executable,
                       args.robot,
                       args.first_attach_step,
                       args.last_attach_step,
                       args.attach_stride,
                       args.duration_steps,
                       args.max_delay_steps,
                       args.delay_stride,
                       model=args.model)
    except (OSError, ValueError, RuntimeError, KeyError,
            subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    print(f"{report['trials']} tracking trials for {args.robot}")


if __name__ == "__main__":
    main()
