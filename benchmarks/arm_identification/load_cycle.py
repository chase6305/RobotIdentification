"""Shared contact-free plant schedule for static and moving references."""

from dataclasses import dataclass

import numpy as np

from simulation import ArmDynamics, configure_integrator


@dataclass(frozen=True)
class LoadCycle:
    plants: dict
    effort: np.ndarray
    parent: str
    center: np.ndarray
    steps: int
    timestep: float
    attach_step: int | None
    detach_step: int | None

    def check_delay(self, delay):
        if delay < 0:
            raise ValueError("switch delay cannot be negative")
        if delay and len(self.plants) == 1:
            raise ValueError("switch delay requires a payload change")
        if max(self.plants) + delay >= self.steps:
            raise ValueError(
                "delayed compensation must start before the final step")

    def delay_steps(self, seconds):
        if not np.isfinite(seconds) or seconds < 0.:
            raise ValueError("expected a nonnegative finite switch delay")
        if seconds and len(self.plants) == 1:
            raise ValueError("switch delay requires attachment or detachment")
        if seconds >= self.steps * self.timestep:
            raise ValueError("switch delay must be shorter than duration")
        delay = round(seconds / self.timestep)
        self.check_delay(delay)
        return delay


def load_cycle(root,
               joints,
               robot,
               seconds,
               attach,
               detach,
               *,
               event_steps=False):
    if "payload_center_xyz_m" not in robot:
        raise ValueError("a simulated payload with a known center is required")
    if tuple(robot["joint_names"]) != joints:
        raise ValueError("unexpected joint order")
    if not 0. < seconds <= 30.:
        raise ValueError("expected duration in (0, 30] seconds")
    loaded = ArmDynamics.from_mjb(root / "truth.mjb", joints)
    dt = loaded.model.opt.timestep
    if not np.isfinite(dt) or dt <= 0.:
        raise ValueError("invalid plant timestep")
    steps = round(seconds / dt)
    if not 1 <= steps <= 100000:
        raise ValueError("expected 1 to 100000 integration steps")
    effort = np.asarray(robot["joint_effort_limits_nm"], dtype=float)
    if (effort.shape != (len(joints),) or not np.isfinite(effort).all() or
            np.any(effort <= 0)):
        raise ValueError("invalid effort limits")
    plants = {0: loaded}

    def event_step(at):
        if at is None:
            return None
        if event_steps:
            if not isinstance(at, int) or not 0 < at < steps:
                raise ValueError("expected an interior integer event step")
            return at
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
    center = np.asarray(robot["payload_center_xyz_m"], dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("invalid payload center")
    return LoadCycle(plants, effort, robot["payload_parent"], center, steps, dt,
                     on, off)
