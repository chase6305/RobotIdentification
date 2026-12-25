"""Compare static pose holding with identical feedback on a simulated plant."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np

from capture_io import dataset_header, output_directory, read_motion, write_dataset
from gravity_compensation import Gravity
from reference_plan import ARMS
from simulation import ArmDynamics, configure_integrator


def simulate(plants, controllers, target, steps, effort, parent, center):
    """Each schedule entry starts at a step and retains q and v at switches."""
    n = len(target)
    trace = np.empty((steps + 1, 2 * n + 2))
    trace[:, 0] = np.arange(steps + 1) * plants[0].model.opt.timestep
    positions = trace[:, 1:1 + n]
    applied = trace[:, 1 + n:-1]
    q, v = target, np.zeros_like(target)
    lower = -effort
    saturation = 0
    for step in range(steps + 1):
        if step in plants:
            plant = plants[step]
            model = plant.model
            data = mujoco.MjData(model)
            data.qpos[plant.positions] = q
            data.qvel[plant.dofs] = v
            body = data.body(parent)
            z, axis = body.xpos, body.xmat[6:]
            warnings = data.warning.number
        if step in controllers:
            controller = controllers[step]
            gravity = Gravity(controller) if controller is not None else None
        # Save the state before stepping, since q and v can alias the plant.
        positions[step] = q
        command = 30. * (target - q) - 1.8 * v
        if gravity is not None:
            command += gravity.evaluate(q)
        if not (np.abs(command) <= effort).all():
            if not np.isfinite(command).all():
                raise ValueError("invalid holding torque")
            np.clip(command, lower, effort, out=command)
            saturation += int(step < steps)
        applied[step] = command
        data.qfrc_applied[plant.dofs] = command
        # Forward kinematics from mj_step describe the pre-integration pose.
        if step < steps:
            mujoco.mj_step(model, data)
        else:
            mujoco.mj_forward(model, data)
        if data.nefc or warnings.any():
            raise ValueError(f"constraint or simulation warning at step {step}")
        trace[step, -1] = z[2] + axis @ center
        # Non-contiguous selections gather a copy, so read after integration.
        q, v = data.qpos[plant.positions], data.qvel[plant.dofs]
    if not np.isfinite(trace).all():
        raise ValueError("non-finite simulation trace")
    errors = positions - target
    drop = (trace[0, -1] - trace[:, -1]) * 1000
    return trace, dict(peak_drop_mm=float(np.max(drop)),
                       peak_height_error_mm=float(np.max(abs(drop))),
                       final_drop_mm=float(drop[-1]),
                       joint_rmse_rad=float(np.sqrt(np.mean(errors**2))),
                       peak_joint_error_rad=float(np.max(np.abs(errors))),
                       saturated_steps=saturation)


@dataclass(frozen=True)
class HoldingExperiment:
    targets: np.ndarray
    plants: dict
    controllers: dict
    effort: np.ndarray
    parent: str
    center: np.ndarray
    steps: int
    timestep: float
    attach_step: int | None
    detach_step: int | None

    def schedules(self, delay):
        """Shift only fitted model changes. Keep the initial model at step 0."""
        if delay < 0:
            raise ValueError("switch delay cannot be negative")
        if delay and len(self.plants) == 1:
            raise ValueError("switch delay requires a payload change")
        if max(self.plants) + delay >= self.steps:
            raise ValueError(
                "delayed compensation must start before the final step")
        return {
            key: {
                (k + delay if k else 0): model for k, model in schedule.items()
            } for key, schedule in self.controllers.items()
        }

    def run(self, pose, schedule):
        return simulate(self.plants, schedule, self.targets[pose], self.steps,
                        self.effort, self.parent, self.center)


def prepare(directory, name, seconds, attach, detach):
    """Load the capture and assemble the zero-delay schedules once."""
    joints = ARMS[name].joints
    root = directory / name
    robot = json.loads((directory / "report.json").read_text())["robots"][name]
    if "payload_center_xyz_m" not in robot:
        raise ValueError("a simulated payload with a known center is required")
    if tuple(robot["joint_names"]) != joints:
        raise ValueError("unexpected joint order")
    motion = read_motion(root / "holdout.csv", joints)
    if not 0. < seconds <= 30.:
        raise ValueError("expected duration in (0, 30] seconds")
    targets = motion[:, 1:1 + len(joints)]
    loaded = ArmDynamics.from_mjb(root / "truth.mjb", joints)
    dt = loaded.model.opt.timestep
    if not np.isfinite(dt) or dt <= 0.:
        raise ValueError("invalid plant timestep")
    steps = round(seconds / dt)
    if not 1 <= steps <= 100000:
        raise ValueError("expected 1 to 100000 integration steps")
    effort = np.asarray(robot["joint_effort_limits_nm"], dtype=float)
    if (effort.shape != targets.shape[1:] or not np.isfinite(effort).all() or
            np.any(effort <= 0)):
        raise ValueError("invalid effort limits")
    nominal = ArmDynamics.from_urdf(root / "nominal.urdf", joints)
    plants = {0: loaded}
    modes = {"feedback": {0: None}, "nominal": {0: nominal}}

    def event_step(at):
        if at is None:
            return None
        if not 0. < at < seconds or not 0 < round(at / dt) < steps:
            raise ValueError("payload changes must occur at interior steps")
        return round(at / dt)

    on, off = event_step(attach), event_step(detach)
    if on is not None and off is not None and on >= off:
        raise ValueError("attachment must precede detachment")
    if on is not None or off is not None:
        drive = np.column_stack([
            loaded.model.dof_armature[loaded.dofs],
            loaded.model.dof_damping[loaded.dofs]
        ])
        empty = ArmDynamics.from_urdf(root / "nominal.urdf", joints, drive)
        configure_integrator(empty.model, dt)
        if on is not None:
            plants = {0: empty, on: loaded}
        if off is not None:
            plants[off] = empty
    for key in ("identified_arm", "identified_payload"):
        path = root / (key + ".xml")
        if path.exists():
            fitted = ArmDynamics.from_mjcf(path, joints)
            modes[key] = {
                k: fitted if plant is loaded else nominal
                for k, plant in plants.items()
            }
    if len(modes) == 2:
        raise ValueError("export a fitted arm or payload first")
    center = np.asarray(robot["payload_center_xyz_m"], dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("invalid payload center")
    return HoldingExperiment(targets, plants, modes, effort,
                             robot["payload_parent"], center, steps, dt, on,
                             off)


def compare(directory,
            output,
            name,
            seconds,
            pose,
            attach,
            detach=None,
            switch_delay=0.):
    experiment = prepare(directory, name, seconds, attach, detach)
    if not 0 <= pose < len(experiment.targets):
        raise ValueError("invalid pose index")
    if not 0. <= switch_delay < seconds:
        raise ValueError("switch delay must be in [0, duration)")
    if switch_delay and attach is None and detach is None:
        raise ValueError("switch delay requires attachment or detachment")
    delay = round(switch_delay / experiment.timestep)
    modes = experiment.schedules(delay)
    joints = ARMS[name].joints
    results = {}
    header = dataset_header(joints, ("q", "tau")) + ["height_m"]
    with output_directory(output, staging_prefix=".gravity-") as stage:
        for key, schedule in modes.items():
            trace, results[key] = experiment.run(pose, schedule)
            write_dataset(stage / (key + ".csv"), trace, header)
        report = dict(robot=name,
                      pose=pose,
                      timestep_s=experiment.timestep,
                      steps=experiment.steps,
                      attach_step=experiment.attach_step,
                      detach_step=experiment.detach_step,
                      results=results)
        if switch_delay:
            report["switch_delay_steps"] = delay
        (stage / "comparison.json"
        ).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--robot", choices=tuple(ARMS), required=True)
    parser.add_argument("--pose", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=2.)
    parser.add_argument("--attach-at",
                        type=float,
                        help="attach the fitted load at this time in seconds")
    parser.add_argument("--detach-at",
                        type=float,
                        help="remove the load at this time in seconds")
    parser.add_argument(
        "--switch-delay",
        type=float,
        default=0.,
        help="seconds to delay fitted compensation after each payload change")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        results = compare(args.directory, args.output, args.robot, args.seconds,
                          args.pose, args.attach_at, args.detach_at,
                          args.switch_delay)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    for key, result in results.items():
        print(
            f"{key}  peak height error {result['peak_height_error_mm']:.4g} mm  joint RMSE {result['joint_rmse_rad']:.4g} rad"
        )


if __name__ == "__main__":
    main()
