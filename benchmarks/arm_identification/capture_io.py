"""Read and write the processed and recorder-format arm CSV files."""

from contextlib import contextmanager, suppress
import csv
from itertools import chain, compress, islice, zip_longest
from pathlib import Path
import tempfile
import warnings

import numpy as np

_CSV_BLOCK_ROWS = 256
_CSV_FLOAT_FORMAT = "%.17g"


@contextmanager
def output_directory(path, *, staging_prefix=None):
    """Reserve a new path and optionally publish all arms together on success."""
    path.mkdir(parents=True, exist_ok=False)
    if staging_prefix is None:
        yield path
        return
    try:
        with tempfile.TemporaryDirectory(prefix=staging_prefix,
                                         dir=path.parent) as temporary:
            staged = Path(temporary) / "capture"
            staged.mkdir()
            yield staged
            staged.rename(path)
    except BaseException:
        # Only remove the empty reservation if a concurrent writer left it untouched.
        with suppress(OSError):
            path.rmdir()
        raise


def known_drive_parameters(robot):
    """Known armature and viscous priors in capture order, if simulated."""
    drive = robot.get("actuators")
    if not drive:
        return None
    return np.asarray(
        [[drive[joint]["armature_kg_m2"], drive[joint]["viscous_nm_s_per_rad"]]
         for joint in robot["joint_names"]],
        dtype=float)


def dataset_header(joints, fields=("q", "dq", "ddq", "tau")):
    return ["time_s"
           ] + [f"{name}/{joint}" for name in fields for joint in joints]


def _check_header(stream, path, expected):
    rows = csv.reader(iter(stream.readline, ""))
    if next(rows, None) != expected:
        raise ValueError(f"unexpected dataset header in {path}")


def _motion_blocks(path, joints, block_rows):
    header = dataset_header(joints)
    with path.open(newline="", encoding="utf-8") as stream:
        _check_header(stream, path, header)
        previous_time = -np.inf
        for first in stream:
            # Start each block with a data row to avoid empty-input warnings.
            # Let loadtxt handle comments and blank lines in the rest.
            if not first.partition("#")[0].strip():
                continue
            lines = chain((first,), islice(stream, block_rows - 1))
            block = np.loadtxt(lines, delimiter=",", ndmin=2)
            if block.shape[1] != len(header) or not np.isfinite(block).all():
                raise ValueError(f"invalid motion samples in {path}")
            check_time_order(path, block[:, 0], previous_time)
            previous_time = block[-1, 0]
            yield block


def reference_blocks(path, joints, count, period, *, motion=None):
    """Pair saved points with slices of the expected inclusive time grid."""
    block_rows = 4096
    if motion is None:
        blocks = _motion_blocks(path, joints, block_rows)
    else:
        # Acquisition already needs the full array. Reuse it without reparsing.
        blocks = (
            motion[i:i + block_rows] for i in range(0, len(motion), block_rows))
    start = 0
    for block in blocks:
        stop = start + len(block)
        if stop > count:
            raise ValueError(f"wrong number of generated points in {path}")
        expected = np.arange(start, stop, dtype=float) * (period / (count - 1))
        if stop == count:
            expected[-1] = period
        yield block, expected
        start = stop
    if start != count:
        raise ValueError(f"wrong number of generated points in {path}")


def read_motion(path, joints, *, max_rows=None):
    header = dataset_header(joints)
    with path.open(newline="", encoding="utf-8") as stream:
        _check_header(stream, path, header)
        motion = np.loadtxt(stream, delimiter=",", ndmin=2, max_rows=max_rows)
    if (motion.shape[0] < 3 or motion.shape[1] != len(header) or
            not np.isfinite(motion).all() or
            not np.all(np.diff(motion[:, 0]) > 0)):
        raise ValueError(f"invalid motion samples in {path}")
    return motion


def replay_slices(time, window_count, window_seconds):
    """Return the same inclusive endpoints as the native holdout replay."""
    if len(time) < 3 or not np.isfinite(time).all() or time[1] <= time[0]:
        raise ValueError("invalid dense holdout timestamps")
    dt = time[1] - time[0]
    steps = np.diff(time)
    if np.any(steps <= 0.) or not np.allclose(steps, dt, rtol=0.0, atol=1e-12):
        raise ValueError("MuJoCo replay requires a uniform integration grid")
    last_start = int(np.searchsorted(time, time[-1] - window_seconds)) - 1
    if (window_seconds <= 0.0 or last_start < 0 or
            not 1 <= window_count <= last_start + 1):
        raise ValueError(
            "dense holdout cannot provide the requested replay windows")
    spans = []
    for window in range(window_count):
        start = window * last_start // max(1, window_count - 1)
        end = int(np.searchsorted(time, time[start] + window_seconds))
        if end <= start or end >= len(time):
            raise ValueError(
                "dense holdout does not cover the requested window")
        spans.append(slice(start, end + 1))
    return spans


def read_replay_windows(path, joints, window_count, window_seconds):
    """Reload replay rows after the native fit has validated the entire CSV."""
    header = dataset_header(joints)
    with path.open(newline="", encoding="utf-8") as stream:
        _check_header(stream, path, header)
        position = stream.tell()
        time = np.fromiter((float(line.partition(",")[0])
                            for line in stream
                            if not line.isspace()),
                           dtype=float)
        spans = replay_slices(time, window_count, window_seconds)
        # Short captures can share samples between adjacent windows.
        keep = np.zeros(len(time), dtype=bool)
        for span in spans:
            keep[span] = True
        stream.seek(position)
        rows = compress((line for line in stream if not line.isspace()), keep)
        samples = np.loadtxt(rows, delimiter=",", ndmin=2)
    if (samples.shape[1] != len(header) or not np.isfinite(samples).all() or
            not np.array_equal(samples[:, 0], time[keep])):
        raise ValueError(f"invalid replay samples in {path}")
    windows = []
    for span in spans:
        start = np.searchsorted(samples[:, 0], time[span.start])
        windows.append(samples[start:start + span.stop - span.start])
    return windows


def _write_rows(output, rows):
    row_format = ",".join([_CSV_FLOAT_FORMAT] * rows.shape[1]) + "\n"
    for start in range(0, len(rows), _CSV_BLOCK_ROWS):
        block = rows[start:start + _CSV_BLOCK_ROWS]
        output.write("".join(row_format % tuple(row) for row in block.tolist()))


def write_dataset(path, labels, header):
    with path.open("w", newline="", encoding="utf-8") as output:
        output.write(",".join(header) + "\n")
        _write_rows(output, labels)


def _read_csv_block(stream):
    # NumPy skips blank rows and comments and reports an empty block at EOF.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",
                                r"loadtxt: input contained no data:",
                                category=UserWarning)
        warnings.filterwarnings(
            "ignore",
            r"Input line [0-9]+ contained no data and will not be counted",
            category=UserWarning)
        return np.loadtxt(iter(stream.readline, ""),
                          delimiter=",",
                          ndmin=2,
                          max_rows=_CSV_BLOCK_ROWS)


def read_raw_blocks(path, header):
    position = None
    rows_read = 0
    while True:
        # Close each file between blocks so the descriptor count stays fixed.
        with path.open(newline="", encoding="utf-8") as stream:
            if position is None:
                _check_header(stream, path, header)
            else:
                stream.seek(position)
            try:
                samples = _read_csv_block(stream)
            except ValueError as error:
                raise ValueError(
                    f"invalid motion samples in {path} after {rows_read} data rows. {error}"
                ) from error
            position = stream.tell()
        if not len(samples):
            return
        if samples.shape[1] != len(header) or not np.isfinite(samples).all():
            raise ValueError(f"invalid motion samples in {path}")
        rows_read += len(samples)
        yield samples


def check_time_order(path, timestamps, previous_time):
    if timestamps[0] <= previous_time or np.any(
            timestamps[1:] <= timestamps[:-1]):
        raise ValueError(
            f"invalid motion samples in {path}: timestamps must increase")


def _check_repeat_timestamps(path, rows, timestamps, rows_written):
    if rows is None:
        raise ValueError(
            f"repeat capture {path} ended after {rows_written} data rows")
    repeat_timestamps = rows[:, 0]
    if np.array_equal(repeat_timestamps, timestamps):
        return
    shared_rows = min(len(timestamps), len(repeat_timestamps))
    mismatches = np.flatnonzero(
        repeat_timestamps[:shared_rows] != timestamps[:shared_rows])
    if mismatches.size:
        offset = int(mismatches[0])
        row = rows_written + offset + 1
        raise ValueError(
            f"repeat capture timestamps differ in {path} at data row {row}. "
            f"Expected {timestamps[offset]:.17g} s, got {repeat_timestamps[offset]:.17g} s."
        )
    raise ValueError(
        f"repeat capture length differs in {path} after {rows_written + shared_rows} data rows"
    )


def write_median_raw(path, inputs, joints):
    """Write median joint positions and torques at matching timestamps."""
    primary_path, *repeat_paths = inputs
    header = dataset_header(joints, ("q", "tau"))
    capture_blocks = [
        read_raw_blocks(capture_path, header) for capture_path in inputs
    ]
    rows_written = 0
    previous_time = -np.inf
    with path.open("w", newline="", encoding="utf-8") as output:
        output.write(",".join(header) + "\n")
        for primary_rows, *repeat_rows in zip_longest(*capture_blocks):
            if primary_rows is None:
                longer_path = next(
                    repeat_path
                    for repeat_path, rows in zip(repeat_paths, repeat_rows)
                    if rows is not None)
                raise ValueError(
                    f"repeat capture {longer_path} has more samples than {primary_path} "
                    f"({rows_written} data rows)")
            timestamps = primary_rows[:, 0]
            check_time_order(primary_path, timestamps, previous_time)
            for repeat_path, samples in zip(repeat_paths, repeat_rows):
                _check_repeat_timestamps(repeat_path, samples, timestamps,
                                         rows_written)

            if len(repeat_rows) == 1:
                # Both samples are central, so no partition is needed.
                np.mean((primary_rows[:, 1:], repeat_rows[0][:, 1:]),
                        axis=0,
                        out=primary_rows[:, 1:])
            else:
                channels = np.stack(
                    [rows[:, 1:] for rows in (primary_rows, *repeat_rows)])
                primary_rows[:, 1:] = np.median(channels,
                                                axis=0,
                                                overwrite_input=True)
            _write_rows(output, primary_rows)
            previous_time = timestamps[-1]
            rows_written += len(primary_rows)
        if rows_written < 3:
            raise ValueError(f"invalid motion samples in {primary_path}")


def write_raw(path, labels, joints, encoder_noise, encoder_resolution=0.0):
    dof = len(joints)
    positions = labels[:, 1:1 + dof] + encoder_noise
    if encoder_resolution:
        positions = encoder_resolution * np.rint(positions / encoder_resolution)
    observations = np.column_stack((labels[:, 0], positions, labels[:, -dof:]))
    write_dataset(path, observations, dataset_header(joints, ("q", "tau")))
