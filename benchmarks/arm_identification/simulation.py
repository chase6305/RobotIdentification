"""Collect named joint samples from contact-free MuJoCo arm models."""

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

MAX_STEP_SECONDS = 0.001
WARMUP_SECONDS = 3.0
REFERENCE_CHUNK_STEPS = 16384
POSITION_GAIN_S2 = 10000.0
VELOCITY_GAIN_S = 200.0


@dataclass(frozen=True)
class ArmDynamics:
    model: mujoco.MjModel
    positions: np.ndarray | slice
    dofs: np.ndarray | slice

    @classmethod
    def from_urdf(cls, urdf, joints, drive_parameters=None):
        if drive_parameters is None:
            model = mujoco.MjModel.from_xml_path(str(urdf))
        else:
            spec = mujoco.MjSpec.from_file(str(urdf))
            for name, (armature, damping) in zip(joints,
                                                 drive_parameters,
                                                 strict=True):
                joint = spec.joint(name)
                if joint is None:
                    raise ValueError(f"expected hinge joint {name} in {urdf}")
                joint.armature = armature
                joint.damping[0] = damping
            model = spec.compile()
        model.opt.gravity[:] = (0.0, 0.0, -9.81)
        return cls._named_model(model, joints, urdf)

    @classmethod
    def from_mjb(cls, filename, joints):
        return cls._named_model(mujoco.MjModel.from_binary_path(str(filename)),
                                joints, filename)

    @classmethod
    def from_mjcf(cls, filename, joints):
        return cls._named_model(mujoco.MjModel.from_xml_path(str(filename)),
                                joints, filename)

    @classmethod
    def _named_model(cls, model, joints, filename):
        joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in joints
        ]
        if (model.nq != len(joints) or model.nv != len(joints) or
                len(set(joint_ids)) != len(joints) or
                any(index < 0 for index in joint_ids) or np.any(
                    model.jnt_type[joint_ids] != mujoco.mjtJoint.mjJNT_HINGE)):
            raise ValueError(
                f"expected exactly the requested hinge joints in {filename}")
        # A full slice avoids gathering and scattering the same natural order
        # at every integration step. Keep explicit indices for permuted joints.
        natural_order = np.arange(len(joints))

        def selection(indices):
            return slice(None) if np.array_equal(indices,
                                                 natural_order) else indices

        return cls(model, selection(model.jnt_qposadr[joint_ids]),
                   selection(model.jnt_dofadr[joint_ids]))

    def inverse_torque(self, data, position, velocity, acceleration):
        data.qpos[self.positions] = position
        data.qvel[self.dofs] = velocity
        data.qacc[self.dofs] = acceleration
        mujoco.mj_inverse(self.model, data)
        # Array indexing already owns the result. Slices alias MuJoCo's data.
        torque = data.qfrc_inverse[self.dofs]
        return torque.copy() if isinstance(self.dofs, slice) else torque


def save_contact_free_mjcf(model, filename):

    def vector(values):
        return " ".join(map(str, values))

    xml = ET.Element("mujoco", model=filename.stem)
    ET.SubElement(xml, "compiler", angle="radian", inertiafromgeom="false")
    option = ET.SubElement(xml,
                           "option",
                           timestep=str(model.opt.timestep),
                           gravity=vector(model.opt.gravity),
                           integrator="Euler")
    if model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP):
        ET.SubElement(option, "flag", eulerdamp="disable")
    bodies = [ET.SubElement(xml, "worldbody")]
    for index in range(1, model.nbody):
        body = ET.SubElement(bodies[model.body_parentid[index]],
                             "body",
                             name=model.body(index).name,
                             pos=vector(model.body_pos[index]),
                             quat=vector(model.body_quat[index]))
        bodies.append(body)
        if model.body_mass[index] > 0.0:
            ET.SubElement(body,
                          "inertial",
                          mass=str(model.body_mass[index]),
                          pos=vector(model.body_ipos[index]),
                          quat=vector(model.body_iquat[index]),
                          diaginertia=vector(model.body_inertia[index]))
        first = model.body_jntadr[index]
        for joint in range(first, first + model.body_jntnum[index]):
            dof = model.jnt_dofadr[joint]
            element = ET.SubElement(body,
                                    "joint",
                                    name=model.joint(joint).name,
                                    type="hinge",
                                    pos=vector(model.jnt_pos[joint]),
                                    axis=vector(model.jnt_axis[joint]),
                                    armature=str(model.dof_armature[dof]),
                                    damping=str(model.dof_damping[dof]))
            if model.jnt_limited[joint]:
                element.set("range", vector(model.jnt_range[joint]))
            if model.jnt_actfrclimited[joint]:
                element.set("actuatorfrcrange",
                            vector(model.jnt_actfrcrange[joint]))
    # Preserve fitted double-precision values when round-tripping to text.
    ET.indent(xml, space="  ")
    ET.ElementTree(xml).write(filename, encoding="utf-8", xml_declaration=True)


def inverse_dynamics(plant, motions, effort_limits=None):
    data = mujoco.MjData(plant.model)
    result = {}
    for name, motion in motions.items():
        labels = motion.copy()
        joint_columns = np.split(labels[:, 1:], 4, axis=1)
        for seconds, position, velocity, acceleration, torque in zip(
                labels[:, 0], *joint_columns):
            torque[:] = plant.inverse_torque(data, position, velocity,
                                             acceleration)
            if data.nefc:
                raise ValueError(
                    f"active MuJoCo constraints in {name} at t={seconds:.6g} s")
        torques = joint_columns[-1]
        if not np.isfinite(torques).all():
            raise ValueError(
                f"{name} inverse dynamics produced nonfinite torque")
        if effort_limits is not None and np.any(
                np.abs(torques) > effort_limits):
            raise ValueError(
                f"{name} inverse dynamics exceeded a URDF joint effort limit")
        result[name] = labels
    return result


def validate_workspace(truth, nominal, identified, limits, effort_limits):
    """Compare models on independent, effort-feasible states across the joint workspace."""
    count = 1024
    seed = 61543
    random = np.random.default_rng(seed)
    shape = (count, len(effort_limits))
    minimum = np.asarray(limits["minimum_position_rad"])
    maximum = np.asarray(limits["maximum_position_rad"])
    center = (maximum + minimum) / 2
    radius = 0.85 * (maximum - minimum) / 2
    positions = center + radius * random.uniform(-1, 1, size=shape)
    velocities = 0.75 * np.asarray(
        limits["maximum_velocity_rad_s"]) * random.uniform(-1, 1, size=shape)
    acceleration_limit = np.minimum(18.0, limits["maximum_acceleration_rad_s2"])
    accelerations = acceleration_limit * random.uniform(-1, 1, size=shape)

    models = {"nominal": nominal, "identified": identified}
    data = {name: mujoco.MjData(model.model) for name, model in models.items()}
    truth_data = mujoco.MjData(truth.model)
    errors = {name: [] for name in models}
    mass = np.empty((identified.model.nv, identified.model.nv))
    minimum_eigenvalue = None
    for state in zip(positions, velocities, accelerations):
        target = truth.inverse_torque(truth_data, *state)
        if truth_data.nefc or not np.isfinite(target).all():
            raise ValueError("invalid workspace oracle state")
        if np.any(np.abs(target) > effort_limits):
            continue
        for name, model in models.items():
            torque = model.inverse_torque(data[name], *state)
            if data[name].nefc or not np.isfinite(torque).all():
                raise ValueError(f"{name}: invalid workspace torque prediction")
            errors[name].append(torque - target)
        mujoco.mj_fullM(identified.model, data["identified"], mass)
        eigenvalue = float(np.linalg.eigvalsh(mass)[0])
        if minimum_eigenvalue is None or eigenvalue < minimum_eigenvalue:
            minimum_eigenvalue = eigenvalue

    report = {
        "requested_samples": count,
        "effort_feasible_samples": len(errors["identified"]),
        "seed": seed,
        "minimum_mass_eigenvalue_kg_m2": minimum_eigenvalue
    }
    for name, residual in errors.items():
        report[f"{name}_torque_rmse_nm"] = float(
            np.sqrt(np.mean(np.square(residual)))) if residual else None
    return report


def configure_integrator(model, step_seconds):
    model.opt.timestep = step_seconds
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)


def replay_windows(plant, windows, window_seconds):
    """Re-integrate a reloaded model under the recorded holdout torques."""
    window_count = len(windows)
    dt = windows[0][1, 0] - windows[0][0, 0]
    model = plant.model
    configure_integrator(model, dt)
    limits = model.jnt_range[model.dof_jntid[plant.dofs]]
    data = mujoco.MjData(model)
    warning_counts = data.warning.number
    lower, upper = limits.T
    complete = 0
    squared_error = 0.0
    terms = 0
    maximum_final_error = 0.0
    for samples in windows:
        positions, velocities, _, torques = np.split(samples[:, 1:], 4, axis=1)
        mujoco.mj_resetData(model, data)
        data.qpos[plant.positions] = positions[0]
        data.qvel[plant.dofs] = velocities[0]
        window_error = 0.0
        for index in range(len(samples) - 1):
            data.qfrc_applied[plant.dofs] = torques[index]
            mujoco.mj_step(model, data)
            position = data.qpos[plant.positions]
            if (data.nefc or warning_counts.any() or
                    not (np.isfinite(position) & (position >= lower) &
                         (position <= upper)).all()):
                break
            error = position - positions[index + 1]
            window_error += np.dot(error, error)
        else:
            complete += 1
            squared_error += window_error
            terms += (len(samples) - 1) * positions.shape[1]
            maximum_final_error = max(maximum_final_error,
                                      float(np.max(np.abs(error))))
    all_complete = complete == window_count
    return {
        "window_seconds":
            window_seconds,
        "windows":
            window_count,
        "complete_windows":
            complete,
        "position_rmse_rad":
            math.sqrt(squared_error / terms) if all_complete else None,
        "maximum_final_position_error_rad":
            maximum_final_error if all_complete else None,
    }


def harmonic_states(coefficients, time):
    offset = np.asarray(coefficients["offset_rad"])
    sine = np.asarray(coefficients["sin_rad"])
    cosine = np.asarray(coefficients["cos_rad"])
    omega = 2.0 * np.pi * coefficients["frequency_hz"] * np.arange(
        1, sine.shape[1] + 1)
    angle = time[:, np.newaxis] * omega
    sin_angle, cos_angle = np.sin(angle), np.cos(angle)
    position = offset + sin_angle @ sine.T + cos_angle @ cosine.T
    velocity = cos_angle @ (omega * sine).T - sin_angle @ (omega * cosine).T
    acceleration = -sin_angle @ (omega**2 * sine).T - cos_angle @ (omega**2 *
                                                                   cosine).T
    return position, velocity, acceleration


def matches_reference_states(coefficients, points, dof):
    """Compare all recorded q, dq and ddq columns in blocks."""
    block_rows = 4096
    for start in range(0, len(points), block_rows):
        block = points[start:start + block_rows]
        state = np.hstack(harmonic_states(coefficients, block[:, 0]))
        recorded = block[:, 1:-dof]
        if state.shape != recorded.shape or not np.allclose(
                state, recorded, rtol=0.0, atol=1e-12):
            return False
    return True


def _reference_samples(coefficients, first, last, step_seconds):
    for start in range(first, last + 1, REFERENCE_CHUNK_STEPS):
        end = min(last + 1, start + REFERENCE_CHUNK_STEPS)
        time = np.arange(start, end) * step_seconds
        yield from zip(*harmonic_states(coefficients, time))


def rollout(plant,
            controller,
            motions,
            references,
            effort_limits,
            jitter_seconds=0.0,
            seed=0,
            replay=False,
            torque_delay_seconds=0.0):
    labels = {}
    diagnostics = {}
    dense_holdout = None
    for name, motion in motions.items():
        noise_seed = np.random.SeedSequence([seed, 2, int(name == "holdout")])
        labels[name], diagnostics[name], dense = _rollout_motion(
            plant, controller, motion, references[name], effort_limits, name,
            jitter_seconds, noise_seed, replay and name == "holdout",
            0.0 if name == "holdout" else torque_delay_seconds)
        if dense is not None:
            dense_holdout = dense
    return labels, diagnostics, dense_holdout


def _rollout_motion(plant,
                    controller,
                    motion,
                    reference,
                    effort_limits,
                    name,
                    jitter_seconds,
                    noise_seed,
                    save_dense,
                    torque_delay_seconds=0.0):
    sample_seconds = motion[:, 0]
    duration = sample_seconds[-1]
    interval = duration / (len(motion) - 1)
    if not np.allclose(
            sample_seconds, np.arange(len(motion)) * interval, rtol=0.0,
            atol=1e-12):
        raise ValueError(
            f"{name} requires uniformly sampled reference states starting at zero"
        )
    substeps = math.ceil(interval / MAX_STEP_SECONDS)
    step_count = substeps * (len(motion) - 1)
    step_seconds = duration / step_count
    if jitter_seconds >= 0.5 * interval:
        raise ValueError(
            f"{name} timestamp jitter must be below half the sampling interval")
    if torque_delay_seconds and abs(torque_delay_seconds) >= min(
            0.5 * duration, WARMUP_SECONDS):
        raise ValueError(
            f"{name} torque delay exceeds the valid capture interval")
    nominal_steps = np.arange(len(motion)) * substeps
    jitter_steps = math.floor(jitter_seconds / step_seconds)
    generator = np.random.default_rng(noise_seed)
    sample_steps = nominal_steps.copy()
    sample_steps[1:-1] += generator.integers(-jitter_steps,
                                             jitter_steps + 1,
                                             size=len(motion) - 2)
    measured_times = sample_seconds + step_seconds * (sample_steps -
                                                      nominal_steps)
    warmup_steps = math.ceil(WARMUP_SECONDS / step_seconds)
    final_step = step_count + max(
        0, math.ceil(-torque_delay_seconds / step_seconds))
    references = _reference_samples(reference, -warmup_steps, final_step,
                                    step_seconds)
    total_steps = warmup_steps + final_step
    # Repeated time additions accumulate roundoff on long trajectories.
    clock_tolerance = max(
        1e-9, 4 * np.finfo(float).eps * total_steps**2 * step_seconds)
    label_positions, label_velocities, label_accelerations, label_torques = np.split(
        np.empty_like(motion[:, 1:]), 4, axis=1)
    sampled_reference_positions = np.empty_like(label_positions)
    dense = np.empty((step_count + 1, motion.shape[1])) if save_dense else None
    if dense is not None:
        dense_q, dense_dq, dense_ddq, dense_torque = np.split(dense[:, 1:],
                                                              4,
                                                              axis=1)
    delayed_torque_steps = None
    torque_row = 0
    if torque_delay_seconds:
        indices = sample_steps + warmup_steps - torque_delay_seconds / step_seconds
        indices = np.clip(indices, 0, final_step + warmup_steps)
        delayed_torque_steps = np.ceil(indices).astype(np.int64)
        torque_fraction = indices - (delayed_torque_steps - 1)
        previous_torque = np.zeros_like(effort_limits)

    configure_integrator(plant.model, step_seconds)
    plant_data = mujoco.MjData(plant.model)
    control_data = mujoco.MjData(controller.model)
    warning_counts = plant_data.warning.number
    if not np.isfinite(effort_limits).all():
        raise ValueError(f"{name} requires finite effort limits")
    peak_command = np.zeros_like(effort_limits)
    negative_effort_limits = -effort_limits
    q_index, v_index = plant.positions, plant.dofs
    saturation_steps = 0
    row = 0
    for index, (q_ref, dq_ref, ddq_ref) in enumerate(references):
        if index == 0:
            plant_data.qpos[q_index] = q_ref
            plant_data.qvel[v_index] = dq_ref
        step = index - warmup_steps
        position = plant_data.qpos[q_index]
        velocity = plant_data.qvel[v_index]
        desired_acceleration = (ddq_ref + POSITION_GAIN_S2 *
                                (q_ref - position) + VELOCITY_GAIN_S *
                                (dq_ref - velocity))
        command = controller.inverse_torque(control_data, position, velocity,
                                            desired_acceleration)
        time = step * step_seconds
        magnitude = np.abs(command)
        # Only an out-of-bounds command can be nonfinite when limits are finite.
        saturated = not (magnitude <= effort_limits).all()
        if saturated and not np.isfinite(command).all():
            raise ValueError(
                f"{name} computed non-finite torque at t={time:.6g} s")
        if control_data.nefc:
            raise ValueError(
                f"{name} tracking reached a joint constraint at t={time:.6g} s")
        expected_time = index * step_seconds
        clock_error = abs(plant_data.time - expected_time)
        if not math.isfinite(clock_error) or clock_error > clock_tolerance:
            raise ValueError(
                f"{name} simulation time became invalid at t={time:.6g} s")
        np.maximum(peak_command, magnitude, out=peak_command)
        torque = command
        if saturated:
            torque = np.clip(command, negative_effort_limits, effort_limits)
            saturation_steps += 1
        if delayed_torque_steps is not None:
            if torque_row < len(
                    sample_steps) and index == delayed_torque_steps[torque_row]:
                fraction = torque_fraction[torque_row]
                if fraction == 1.0:
                    label_torques[torque_row] = torque
                else:
                    label_torques[torque_row] = previous_torque + fraction * (
                        torque - previous_torque)
                torque_row += 1
            previous_torque[:] = torque
        save_sample = row < len(sample_steps) and step == sample_steps[row]
        save_step = dense is not None and 0 <= step <= step_count
        # Save the state views before MuJoCo advances the integration step.
        if save_sample:
            label_positions[row] = position
            label_velocities[row] = velocity
            sampled_reference_positions[row] = q_ref
            if delayed_torque_steps is None:
                label_torques[row] = torque
        if save_step:
            dense[step, 0] = time
            dense_q[step] = position
            dense_dq[step] = velocity
            dense_torque[step] = torque

        plant_data.qfrc_applied[v_index] = torque
        if step < final_step:
            mujoco.mj_step(plant.model, plant_data)
        else:
            mujoco.mj_forward(plant.model, plant_data)
        if plant_data.nefc or warning_counts.any():
            raise ValueError(
                f"{name} MuJoCo constraint or integration warning at t={time:.6g} s"
            )
        # During Euler stepping qacc still describes the pre-update state.
        if save_sample or save_step:
            acceleration = plant_data.qacc[v_index]
            if save_sample:
                label_accelerations[row] = acceleration
                row += 1
            if save_step:
                dense_ddq[step] = acceleration
    if row != len(motion) or (delayed_torque_steps is not None and
                              torque_row != len(motion)):
        raise ValueError(f"{name} did not capture every requested sample")
    labels = np.column_stack((measured_times, label_positions, label_velocities,
                              label_accelerations, label_torques))
    if not np.isfinite(labels).all():
        raise ValueError(f"{name} generated non-finite joint samples")
    tracking_error = label_positions - sampled_reference_positions
    diagnostics = {
        "simulation_step_s":
            step_seconds,
        "integration_steps":
            step_count,
        "warmup_s":
            warmup_steps * step_seconds,
        "max_timestamp_jitter_s":
            float(np.max(np.abs(measured_times - sample_seconds))),
        "torque_channel_delay_s":
            torque_delay_seconds,
        "saturation_steps":
            saturation_steps,
        "peak_effort_fraction":
            float(
                (np.minimum(peak_command, effort_limits) / effort_limits).max()
            ),
        "position_tracking_rmse_rad":
            float(np.sqrt(np.mean(tracking_error**2))),
        "joint_position_tracking_rmse_rad":
            np.sqrt(np.mean(tracking_error**2, axis=0)).tolist(),
    }
    return labels, diagnostics, dense
