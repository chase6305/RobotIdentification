"""Extract and export the mesh-free arm models used by the benchmark."""

import copy
import math
import xml.etree.ElementTree as ET

import numpy as np

from capture_io import read_motion
from reference_plan import ARMS, Arm

PAYLOAD_SIZE_METERS = (0.06, 0.05, 0.04)


def _required(element, path, label):
    result = element.find(path)
    if result is None:
        raise ValueError(f"{label} is missing {path}")
    return result


def extract_arm(source, arm, name):
    """Copy the specified serial chain, keeping joint frames and inertias."""
    links = {link.attrib["name"]: link for link in source.findall("link")}
    joints = {joint.attrib["name"]: joint for joint in source.findall("joint")}
    robot = ET.Element("robot", name=name)
    ET.SubElement(ET.SubElement(robot, "mujoco"),
                  "compiler",
                  fusestatic="true",
                  inertiafromgeom="false",
                  balanceinertia="false")
    parent = arm.base
    if parent not in links:
        raise ValueError(f"source URDF has no base link {parent}")
    ET.SubElement(robot, "link", name=parent)
    effort_limits = []
    terminal = parent
    for joint_name in arm.joints + arm.fixed_joints:
        kind = "revolute" if joint_name in arm.joints else "fixed"
        joint = joints.get(joint_name)
        if joint is None or joint.get("type") != kind:
            raise ValueError(f"source URDF has no {kind} joint {joint_name}")
        if _required(joint, "parent", joint_name).get("link") != parent:
            raise ValueError(f"{joint_name} must be attached to {parent}")
        child = _required(joint, "child", joint_name).attrib["link"]
        if child not in links:
            raise ValueError(f"{joint_name} has unknown child {child}")
        link = ET.SubElement(robot, "link", name=child)
        link.append(copy.deepcopy(_required(links[child], "inertial", child)))
        kept_joint = ET.SubElement(robot, "joint", name=joint_name, type=kind)
        for tag in ("parent", "child", "origin"):
            kept_joint.append(copy.deepcopy(_required(joint, tag, joint_name)))
        if kind == "revolute":
            kept_joint.append(
                copy.deepcopy(_required(joint, "axis", joint_name)))
            limit = _required(joint, "limit", joint_name)
            lower, upper, velocity, effort = (float(limit.attrib[key])
                                              for key in ("lower", "upper",
                                                          "velocity", "effort"))
            if not all(map(math.isfinite,
                           (lower, upper, velocity, effort))) or not (
                               lower < upper and velocity > 0 and effort > 0):
                raise ValueError(f"invalid limits for {joint_name}")
            effort_limits.append(effort)
            kept_joint.append(copy.deepcopy(limit))
            terminal = child
        parent = child
    return robot, terminal, np.asarray(effort_limits)


def flange_box_pose(source, arm, terminal, depth):
    """Place one box face on the flange and return the pose in the terminal link."""
    import mujoco

    name = arm.flange_joint
    joint = _required(source, f"joint[@name='{name}']", "source URDF")
    parent = _required(joint, "parent", name).get("link")
    if joint.get("type") != "fixed" or parent != terminal:
        raise ValueError(f"{name} must be a fixed joint on {terminal}")
    origin = _required(joint, "origin", name)
    position = np.asarray(list(map(float, origin.get("xyz", "0 0 0").split())))
    rpy = np.asarray(list(map(float, origin.get("rpy", "0 0 0").split())))
    if not (position.shape == rpy.shape ==
            (3,) and np.isfinite(position).all() and np.isfinite(rpy).all()):
        raise ValueError(f"{name} must have a finite flange origin")

    quaternion = np.empty(4)
    rotation = np.empty((3, 3))
    # URDF roll, pitch, and yaw are rotations about the fixed parent axes.
    mujoco.mju_euler2Quat(quaternion, rpy, "XYZ")
    mujoco.mju_quat2Mat(rotation.ravel(), quaternion)
    center = position + rotation[:, 2] * (arm.flange_z_sign * depth / 2.0)
    return center, rotation


def add_payload(robot, terminal, mass, size, center, rotation=None):
    if mass == 0.0:
        return
    x, y, z = size
    diagonal = [
        mass * (y * y + z * z) / 12.0, mass * (x * x + z * z) / 12.0,
        mass * (x * x + y * y) / 12.0
    ]
    if not all(math.isfinite(value) and value > 0.0 for value in diagonal):
        raise ValueError("payload box inertia must be finite and positive")
    inertia = np.diag(diagonal)
    if rotation is not None:
        # The emitted payload frame shares the terminal link's orientation.
        inertia = rotation @ inertia @ rotation.T
    add_payload_inertia(robot, terminal, mass, center, inertia)


def add_payload_inertia(robot, terminal, mass, center, matrix):
    box = ET.SubElement(robot, "link", name="experiment_payload")
    set_link_inertia(box, mass, matrix)
    joint = ET.SubElement(robot,
                          "joint",
                          name="experiment_payload_mount",
                          type="fixed")
    ET.SubElement(joint, "parent", link=terminal)
    ET.SubElement(joint, "child", link="experiment_payload")
    ET.SubElement(joint, "origin", xyz=" ".join(map(str, center)), rpy="0 0 0")


def set_link_inertia(link, mass, matrix, center=None):
    inertia = ET.SubElement(link, "inertial")
    if center is not None:
        ET.SubElement(inertia,
                      "origin",
                      xyz=" ".join(map(str, center)),
                      rpy="0 0 0")
    ET.SubElement(inertia, "mass", value=str(mass))
    ET.SubElement(inertia,
                  "inertia",
                  ixx=str(matrix[0, 0]),
                  iyy=str(matrix[1, 1]),
                  izz=str(matrix[2, 2]),
                  ixy=str(matrix[0, 1]),
                  ixz=str(matrix[0, 2]),
                  iyz=str(matrix[1, 2]))


def write_urdf(robot, path):
    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)


def export_mujoco_model(urdf,
                        joints,
                        drive,
                        holdout,
                        dense_holdout,
                        candidate,
                        effort=None,
                        *,
                        principal_inertias=False):
    import mujoco
    from simulation import (ArmDynamics, configure_integrator, inverse_dynamics,
                            save_contact_free_mjcf)

    binary = urdf.with_suffix(".mjb")
    text = urdf.with_suffix(".xml")
    model = ArmDynamics.from_urdf(urdf,
                                  joints,
                                  drive,
                                  principal_inertias=principal_inertias)
    if dense_holdout is not None:
        configure_integrator(model.model,
                             dense_holdout[1, 0] - dense_holdout[0, 0])
    mujoco.mj_saveModel(model.model, str(binary))
    save_contact_free_mjcf(model.model, text)
    reloaded = ArmDynamics.from_mjb(binary, joints)
    text_model = ArmDynamics.from_mjcf(text, joints)
    motions = {"holdout": holdout}
    binary_torque = inverse_dynamics(reloaded, motions,
                                     effort)["holdout"][:, -len(joints):]
    text_torque = inverse_dynamics(text_model, motions,
                                   effort)["holdout"][:, -len(joints):]
    difference = float(np.max(np.abs(binary_torque - text_torque)))
    if difference > 1e-10:
        raise ValueError(f"{text} and {binary} disagree on holdout torque")
    candidate["mjcf_binary_max_difference_nm"] = difference
    return reloaded, binary_torque


def export_payload(candidate, nominal, terminal, directory, joints,
                   drive_parameters, holdout, dense_holdout, effort):
    estimated = copy.deepcopy(nominal)
    add_payload_inertia(estimated, terminal, candidate["mass_kg"],
                        candidate["center_m"],
                        np.asarray(candidate["inertia_at_center_kg_m2"]))
    urdf = directory / "identified_payload.urdf"
    write_urdf(estimated, urdf)
    _, predicted = export_mujoco_model(urdf, joints, drive_parameters, holdout,
                                       dense_holdout, candidate, effort)
    torque_error = predicted - holdout[:, -len(joints):]
    candidate["reloaded_mujoco_holdout_rmse_nm"] = float(
        np.sqrt(np.mean(torque_error**2)))
    if abs(candidate["reloaded_mujoco_holdout_rmse_nm"] -
           candidate["holdout_rmse_nm"]) > 1e-7:
        raise ValueError(
            "exported payload disagrees with the native holdout prediction")


def payload_reference_errors(fit, truth_path):
    model = ET.parse(truth_path).getroot()
    payload = model.find("./link[@name='experiment_payload']/inertial")
    mass = float(
        payload.find("mass").attrib["value"]) if payload is not None else 0.0
    errors = {"mass_absolute_error_kg": abs(fit["estimated_mass_kg"] - mass)}
    candidate = fit["physical_candidate"]
    if payload is not None and candidate is not None:
        mount = model.find("./joint[@name='experiment_payload_mount']/origin")
        center = np.asarray(
            [float(value) for value in mount.attrib["xyz"].split()])
        tensor = payload.find("inertia").attrib
        ixx, ixy, ixz, iyy, iyz, izz = (float(tensor[key])
                                        for key in ("ixx", "ixy", "ixz", "iyy",
                                                    "iyz", "izz"))
        inertia = np.asarray([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz,
                                                                 izz]])
        errors["center_distance_error_m"] = float(
            np.linalg.norm(np.asarray(candidate["center_m"]) - center))
        errors["inertia_frobenius_error_kg_m2"] = float(
            np.linalg.norm(
                np.asarray(candidate["inertia_at_center_kg_m2"]) - inertia))
    return errors


def export_identified_arm(fit,
                          nominal,
                          directory,
                          joints,
                          holdout,
                          windows,
                          *,
                          principal_inertias=False):
    candidate = fit["physical_arm_fit"]
    estimated = copy.deepcopy(nominal)
    links = {link.attrib["name"]: link for link in estimated.findall("link")}
    moving_links = {
        joint.attrib["name"]: joint.find("child").attrib["link"]
        for joint in estimated.findall("joint")
        if joint.get("type") == "revolute"
    }
    for link in links.values():
        inertia = link.find("inertial")
        if inertia is not None:
            link.remove(inertia)
    dof = len(joints)
    parameters = np.asarray(candidate["full_parameters"])
    for name, body in zip(joints,
                          parameters[:10 * dof].reshape(dof, 10),
                          strict=True):
        mass, hx, hy, hz, ixx, ixy, iyy, ixz, iyz, izz = body
        center = np.array([hx, hy, hz]) / mass
        origin = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        centered = origin - mass * (np.dot(center, center) * np.eye(3) -
                                    np.outer(center, center))
        # The estimated joint-frame inertia already includes fixed descendants.
        set_link_inertia(links[moving_links[name]], mass, centered, center)

    drive = parameters[10 * dof:]
    drive = drive.reshape(dof, 2) if drive.size else None
    urdf = directory / "identified_arm.urdf"
    write_urdf(estimated, urdf)
    native = read_motion(directory / "holdout_predicted_physical_arm.csv",
                         joints)[:, -dof:]
    attempts = (True,) if principal_inertias else (False, True)
    for use_principal in attempts:
        reloaded, predicted = export_mujoco_model(
            urdf,
            joints,
            drive,
            holdout,
            windows[0] if windows else None,
            candidate,
            principal_inertias=use_principal)
        difference = float(np.max(np.abs(predicted - native)))
        if difference <= 1e-7:
            break
        # MuJoCo's URDF diagonalization can lose precision for a full
        # inertia. Retry the same tensor in principal coordinates, keeping
        # the original torque and replay tolerances.
        if not use_principal:
            candidate["urdf_import_max_difference_nm"] = difference
    else:
        raise ValueError(
            "exported arm disagrees with the native holdout prediction")
    candidate["reloaded_mujoco_holdout_rmse_nm"] = float(
        np.sqrt(np.mean((predicted - holdout[:, -dof:])**2)))
    candidate["reloaded_max_difference_nm"] = difference
    if windows is not None:
        native_replay = fit["replay"]["physical_arm"]
        from simulation import replay_windows
        replay = replay_windows(reloaded, windows,
                                native_replay["window_seconds"])
        candidate["reloaded_mujoco_replay"] = replay
        if replay["complete_windows"] != native_replay["complete_windows"]:
            raise ValueError(
                "exported arm disagrees with the native replay completion")
        if (replay["position_rmse_rad"] is not None and
                native_replay["position_rmse_rad"] is not None and
                abs(replay["position_rmse_rad"] -
                    native_replay["position_rmse_rad"]) > 1e-7):
            raise ValueError(
                "exported arm disagrees with the native replay position error")
    return reloaded
