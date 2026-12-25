"""Compare static pose holding with identical feedback on a simulated plant."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from capture_io import dataset_header, output_directory, read_motion, write_dataset
from reference_plan import ARMS
from simulation import ArmDynamics, configure_integrator


def simulate(plants, controllers, target, steps, effort, parent, center):
    """Each schedule entry starts at a step and retains q and v at switches."""
    q = target.copy()
    v = np.zeros_like(q)
    rows = []
    saturation = 0
    for step in range(steps + 1):
        if step in plants:
            plant = plants[step]
            model = plant.model
            data = mujoco.MjData(model)
            body = data.body(parent)
        if step in controllers:
            controller = controllers[step]
            if controller is not None:
                bias = mujoco.MjData(controller.model)
        data.qpos[plant.positions] = q
        data.qvel[plant.dofs] = v
        # Common PD gains in N m/rad and N m s/rad.
        command = 30. * (target - q) - 1.8 * v
        if controller is not None:
            bias.qpos[controller.positions] = q
            mujoco.mj_forward(controller.model, bias)
            command += bias.qfrc_bias[controller.dofs]
        if not np.isfinite(command).all():
            raise ValueError("invalid holding torque")
        tau = np.clip(command, -effort, effort)
        data.qfrc_applied[plant.dofs] = tau
        # Forward kinematics from mj_step describe the pre-integration pose.
        if step < steps:
            saturation += int(np.any(tau != command))
            mujoco.mj_step(model, data)
        else:
            mujoco.mj_forward(model, data)
        if data.nefc or data.warning.number.any():
            raise ValueError(f"constraint or simulation warning at step {step}")
        height = body.xpos[2] + body.xmat[6:] @ center
        rows.append([step * model.opt.timestep, *q, *tau, height])
        q = data.qpos[plant.positions].copy()
        v = data.qvel[plant.dofs].copy()
    trace = np.asarray(rows)
    if not np.isfinite(trace).all():
        raise ValueError("non-finite simulation trace")
    errors = trace[:, 1:1 + len(q)] - target
    drop = (trace[0, -1] - trace[:, -1]) * 1000
    return trace, dict(peak_drop_mm=float(np.max(drop)),
                       peak_height_error_mm=float(np.max(abs(drop))),
                       final_drop_mm=float(drop[-1]),
                       joint_rmse_rad=float(np.sqrt(np.mean(errors**2))),
                       peak_joint_error_rad=float(np.max(np.abs(errors))),
                       saturated_steps=saturation)


def compare(directory,
            output,
            name,
            seconds,
            pose,
            attach,
            detach=None,
            switch_delay=0.):
    joints = ARMS[name].joints
    root = directory / name
    robot = json.loads((directory / "report.json").read_text())["robots"][name]
    if "payload_center_xyz_m" not in robot:
        raise ValueError("a simulated payload with a known center is required")
    if tuple(robot["joint_names"]) != joints:
        raise ValueError("unexpected joint order")
    motion = read_motion(root / "holdout.csv", joints)
    if not 0 <= pose < len(motion) or not 0. < seconds <= 30.:
        raise ValueError("invalid pose index or duration (0, 30] seconds")
    target = motion[pose, 1:1 + len(joints)]
    loaded = ArmDynamics.from_mjb(root / "truth.mjb", joints)
    dt = loaded.model.opt.timestep
    steps = round(seconds / dt)
    if not 1 <= steps <= 100000:
        raise ValueError("expected 1 to 100000 integration steps")
    effort = np.asarray(robot["joint_effort_limits_nm"])
    if effort.shape != target.shape or not np.isfinite(effort).all() or np.any(
            effort <= 0):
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
    if not 0. <= switch_delay < seconds:
        raise ValueError("switch delay must be in [0, duration)")
    delay = round(switch_delay / dt)
    if switch_delay and on is None and off is None:
        raise ValueError("switch delay requires attachment or detachment")
    if any(k is not None and k + delay >= steps for k in (on, off)):
        raise ValueError(
            "delayed compensation must start before the final step")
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
                (k + delay if k else 0): fitted if plant is loaded else nominal
                for k, plant in plants.items()
            }
    if len(modes) == 2:
        raise ValueError("export a fitted arm or payload first")
    results = {}
    header = dataset_header(joints, ("q", "tau")) + ["height_m"]
    with output_directory(output, staging_prefix=".gravity-") as stage:
        for key, schedule in modes.items():
            trace, results[key] = simulate(
                plants, schedule, target, steps,
                effort, robot["payload_parent"],
                np.array(robot["payload_center_xyz_m"]))
            write_dataset(stage / (key + ".csv"), trace, header)
        report = dict(robot=name,
                      pose=pose,
                      timestep_s=dt,
                      steps=steps,
                      attach_step=on,
                      detach_step=off,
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
