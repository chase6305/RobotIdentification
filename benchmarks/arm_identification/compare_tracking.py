"""Track a dense holdout in MuJoCo with reference torques from C++ Pinocchio."""

import argparse
from dataclasses import dataclass, replace
import hashlib
import io
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from capture_io import (dataset_header, known_drive_parameters,
                        output_directory, read_motion, write_dataset)
from check_dynamics import drive_parameters
from load_cycle import LoadCycle, load_cycle
from reference_plan import ARMS

MODELS = ("identified_arm", "identified_payload")
DEFAULT_EXECUTABLE = Path("build/arm-identification/benchmark/arm_feedforward")


def feedforward(executable, urdf, joints, drive, states):
    """Compute all terms outside the time stepping loop, in reference order."""
    stream = io.StringIO()
    np.savetxt(stream, drive, fmt="%.17g")
    np.savetxt(stream, states, fmt="%.17g")
    result = subprocess.run([executable.resolve(), urdf, *joints],
                            input=stream.getvalue(),
                            timeout=60,
                            capture_output=True,
                            text=True)
    if result.returncode:
        raise ValueError(
            f"feedforward failed for {urdf}: {result.stderr.strip()}")
    values = np.loadtxt(io.StringIO(result.stdout), ndmin=2)
    if values.shape != states.shape or not np.isfinite(values).all():
        raise ValueError("invalid feedforward result")
    gravity, friction, full = np.split(values, 3, axis=1)
    return dict(gravity=gravity, gravity_friction=gravity + friction, full=full)


def reference_points(plant, positions, parent, center):
    data = mujoco.MjData(plant.model)
    body = data.body(parent)
    points = np.empty((len(positions), 3))
    for i, q in enumerate(positions):
        data.qpos[plant.positions] = q
        mujoco.mj_kinematics(plant.model, data)
        points[i] = body.xpos + body.xmat.reshape(3, 3) @ center
    return points


@dataclass(frozen=True)
class TrackingExperiment:
    cycle: LoadCycle
    q: np.ndarray
    v: np.ndarray
    points: np.ndarray
    loaded: dict
    empty: dict
    reference_sha256: str

    def with_events(self, on, off):
        """Move the two plant switches without rebuilding either model."""
        if (self.cycle.attach_step is None or self.cycle.detach_step is None or
                not 0 < on < off < self.cycle.steps):
            raise ValueError(
                "expected two interior steps and an unloaded model")
        loaded = self.cycle.plants[self.cycle.attach_step]
        empty = self.cycle.plants[0]
        cycle = replace(self.cycle,
                        plants={
                            0: empty,
                            on: loaded,
                            off: empty
                        },
                        attach_step=on,
                        detach_step=off)
        return replace(self, cycle=cycle)

    def terms(self, strategy, delay, *, detach_delay=None):
        on, off = self.cycle.attach_step, self.cycle.detach_step
        if detach_delay is None:
            detach_delay = delay
        else:
            if on is None or off is None:
                raise ValueError("separate delays require both load events")
            if delay < 0 or on + delay >= off + detach_delay:
                raise ValueError("invalid controller switch order")
        self.cycle.check_delay(detach_delay)
        if strategy == "feedback":
            return np.zeros_like(self.q)
        if not self.empty:
            return self.loaded[strategy]
        start = on + delay if on is not None else 0
        stop = off + detach_delay if off is not None else len(self.q)
        terms = self.empty[strategy].copy()
        terms[start:stop] = self.loaded[strategy][start:stop]
        return terms

    def run(self, strategy, delay, *, detach_delay=None):
        return next(self._trials(strategy, [delay], detach_delay=detach_delay))

    def pickup_simulator(self, starts, duration):
        """Integrate the common empty motion once, saving states before pickup."""
        last = starts[-1]
        empty = self.with_events(last, last + duration)
        prefix = self._trace()
        initial = self.q[0], self.v[0], 0
        checkpoints = dict.fromkeys(starts)
        checkpoints[last] = empty._integrate("full", prefix, self.empty["full"],
                                             range(last), initial, checkpoints)

        def simulate(start, pairs):
            experiment = self.with_events(start, start + duration)
            trace = self._trace()
            trace[:start] = prefix[:start]
            return experiment._independent(pairs, trace, checkpoints[start])

        return simulate

    def _independent(self, pairs, trace, before):
        """Keep the most recent release state across successive delay pairs."""
        on, off = self.cycle.attach_step, self.cycle.detach_step
        previous = None
        for attach, detach in pairs:
            if not 0 <= attach < off - on:
                raise ValueError(
                    "attachment delay must be shorter than the carry interval")
            ff = self.terms("full", attach, detach_delay=detach)
            if attach != previous:
                # All controller pickups occur before release, so this
                # interval is independent of the later release signal.
                release = self._integrate("full", trace, ff, range(on, off),
                                          before)
                previous = attach
            _, _, saturated = self._integrate("full", trace, ff,
                                              range(off, len(self.q)), release)
            yield self._metrics(trace, saturated)

    def sweep(self, strategy, delays):
        if self.cycle.attach_step is None or self.cycle.detach_step is None:
            raise ValueError("sweep requires attachment and detachment")
        for trace, metrics in self._trials(strategy, delays):
            errors = trace[:, -1]
            off = self.cycle.detach_step
            yield dict(**metrics,
                       loaded_peak_mm=float(
                           errors[self.cycle.attach_step:off].max()),
                       released_peak_mm=float(errors[off:].max()))

    def _trace(self):
        n = self.q.shape[1]
        trace = np.empty((len(self.q), 2 * n + 2))
        trace[:, 0] = np.arange(len(self.q)) * self.cycle.timestep
        return trace

    def _trials(self, strategy, delays, *, detach_delay=None):
        """Reuse the pre-attachment states. Each trace is valid until next yield."""
        trace = self._trace()
        start = self.cycle.attach_step or 0
        state = self.q[0], self.v[0], 0
        if start:
            prefix = self.empty[
                strategy] if strategy != "feedback" else np.zeros_like(self.q)
            state = self._integrate(strategy, trace, prefix, range(start),
                                    state)
        for delay in delays:
            terms = self.terms(strategy, delay, detach_delay=detach_delay)
            _, _, saturation = self._integrate(strategy, trace, terms,
                                               range(start, len(self.q)), state)
            yield trace, self._metrics(trace, saturation)

    def _integrate(self, strategy, trace, ff, steps, state, checkpoints=None):
        # Each interval starts exactly at a plant change. Its first MjData
        # owns a new copy of q and v, leaving the prefix state untouched.
        cycle = self.cycle
        q, v, saturation = state
        n = len(q)
        positions = trace[:, 1:n + 1]
        torques = trace[:, n + 1:-1]
        lower = -cycle.effort
        # Record the pre-step tool frames. Distances to the
        # reference are diagnostics, so evaluate them together after stepping.
        origins = np.empty((len(steps), 3))
        rotations = np.empty((len(steps), 3, 3))
        for j, i in enumerate(steps):
            if checkpoints is not None and i in checkpoints:
                # Natural-order q/v may alias the live MuJoCo buffers.
                checkpoints[i] = q.copy(), v.copy(), saturation
            if i in cycle.plants:
                plant = cycle.plants[i]
                data = mujoco.MjData(plant.model)
                data.qpos[plant.positions] = q
                data.qvel[plant.dofs] = v
                body = data.body(cycle.parent)
                origin, rotation = body.xpos, body.xmat.reshape(3, 3)
                warnings = data.warning.number
            positions[i] = q
            command = ff[i] + 30. * (self.q[i] - q) + 1.8 * (self.v[i] - v)
            if not (np.abs(command) <= cycle.effort).all():
                if not np.isfinite(command).all():
                    raise ValueError("invalid tracking torque")
                np.clip(command, lower, cycle.effort, out=command)
                saturation += int(i < cycle.steps)
            torques[i] = command
            data.qfrc_applied[plant.dofs] = command
            if i < cycle.steps:
                mujoco.mj_step(plant.model, data)
            else:
                mujoco.mj_forward(plant.model, data)
            if data.nefc or warnings.any():
                raise ValueError(
                    f"{strategy}: constraint or warning at step {i}")
            # mj_step leaves the body frames at the pre-integration pose.
            origins[j] = origin
            rotations[j] = rotation
            q, v = data.qpos[plant.positions], data.qvel[plant.dofs]
        rows = slice(steps.start, steps.stop)
        delta = origins + rotations @ cycle.center - self.points[rows]
        squared = np.vecdot(delta, delta)
        trace[rows, -1] = 1000. * np.sqrt(squared)
        return q, v, saturation

    def _metrics(self, trace, saturation):
        if not np.isfinite(trace).all():
            raise ValueError("non-finite tracking trace")
        n = self.q.shape[1]
        errors = trace[:, 1:n + 1] - self.q
        torques = trace[:-1, n + 1:-1]
        distance = trace[:, -1]
        return dict(joint_rmse_rad=float(np.sqrt(np.mean(errors**2))),
                    peak_joint_error_rad=float(np.max(abs(errors))),
                    peak_effort_nm=float(np.max(abs(torques))),
                    saturated_steps=saturation,
                    point_rmse_mm=float(np.sqrt(np.mean(distance**2))),
                    peak_point_error_mm=float(np.max(distance)),
                    peak_point_step=int(np.argmax(distance)))


def prepare(directory,
            executable,
            name,
            attach,
            detach,
            *,
            event_steps=False,
            model=MODELS[0]):
    joints = ARMS[name].joints
    root = directory / name
    robot = json.loads((directory / "report.json").read_text())["robots"][name]
    # Allow one extra row to detect an oversized trace without truncating it.
    motion = read_motion(root / "holdout_dense.csv", joints, max_rows=100002)
    times = motion[:, 0]
    cycle = load_cycle(root,
                       joints,
                       robot,
                       times[-1],
                       attach,
                       detach,
                       event_steps=event_steps)
    if (len(times) != cycle.steps + 1 or not np.allclose(
            times, np.arange(len(times)) * cycle.timestep, atol=1e-12, rtol=0)):
        raise ValueError("expected dense samples on the plant integration grid")
    states = motion[:, 1:1 + 3 * len(joints)]
    q, v, _ = np.split(states, 3, axis=1)
    if model == "identified_arm":
        drive = drive_parameters(robot)
    elif model == "identified_payload":
        prior = known_drive_parameters(robot)
        drive = prior.T if prior is not None else np.zeros((2, len(joints)))
    else:
        raise ValueError("unknown fitted model")
    loaded = feedforward(executable, root / (model + ".urdf"), joints, drive,
                         states)
    empty = {}
    if len(cycle.plants) > 1:
        empty = feedforward(executable, root / "nominal.urdf", joints, drive,
                            states)
    points = reference_points(cycle.plants[0], q, cycle.parent, cycle.center)
    digest = hashlib.sha256(states.astype("<f8",
                                          copy=False).tobytes()).hexdigest()
    return TrackingExperiment(cycle, q, v, points, loaded, empty, digest)


def compare(directory,
            output,
            executable,
            name,
            attach=None,
            detach=None,
            switch_delay=0.,
            *,
            detach_delay=None,
            model=MODELS[0]):
    experiment = prepare(directory,
                         executable,
                         name,
                         attach,
                         detach,
                         model=model)
    cycle = experiment.cycle
    if detach_delay is None:
        delay = cycle.delay_steps(switch_delay)
        release = None
    else:
        if not 0 <= switch_delay < cycle.steps * cycle.timestep:
            raise ValueError(
                "expected an attachment delay within the trajectory")
        delay = round(switch_delay / cycle.timestep)
        release = cycle.delay_steps(detach_delay)
    results = {}
    header = dataset_header(ARMS[name].joints,
                            ("q", "tau")) + ["point_error_mm"]
    with output_directory(output, staging_prefix=".tracking-") as stage:
        for strategy in ("feedback", *experiment.loaded):
            trace, results[strategy] = experiment.run(strategy,
                                                      delay,
                                                      detach_delay=release)
            write_dataset(stage / (strategy + ".csv"), trace, header)
        report = dict(robot=name,
                      model=model,
                      reference="holdout_dense.csv",
                      reference_sha256=experiment.reference_sha256,
                      steps=cycle.steps,
                      timestep_s=cycle.timestep,
                      attach_step=cycle.attach_step,
                      detach_step=cycle.detach_step,
                      switch_delay_steps=delay,
                      results=results)
        if release is not None:
            report["detach_delay_steps"] = release
        (stage / "comparison.json"
        ).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--robot", choices=tuple(ARMS), required=True)
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--executable", type=Path, default=DEFAULT_EXECUTABLE)
    parser.add_argument("--attach-at",
                        type=float,
                        help="attachment time in seconds")
    parser.add_argument("--detach-at",
                        type=float,
                        help="detachment time in seconds")
    parser.add_argument("--switch-delay",
                        type=float,
                        default=0.,
                        help="delay the controller model change in seconds")
    parser.add_argument(
        "--detach-delay",
        type=float,
        help="override --switch-delay for release only, in seconds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        results = compare(args.directory,
                          args.output,
                          args.executable,
                          args.robot,
                          args.attach_at,
                          args.detach_at,
                          args.switch_delay,
                          detach_delay=args.detach_delay,
                          model=args.model)
    except (OSError, ValueError, RuntimeError, KeyError,
            subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    for key, metrics in results.items():
        print(f"{key}  joint RMSE {metrics['joint_rmse_rad']:.5g} rad  "
              f"peak point error {metrics['peak_point_error_mm']:.5g} mm")


if __name__ == "__main__":
    main()
