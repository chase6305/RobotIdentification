"""Rebuild exported hinge chains in Isaac Sim and verify free-space dynamics."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def chain(stage, path, name, joints):
    """Translate the benchmark's contact-free MJCF subset to a USD articulation."""
    from pxr import Gf, UsdGeom, UsdPhysics

    def vector(node, key):
        return Gf.Vec3f(*map(float, node.attrib[key].split()))

    def quat(node):
        return Gf.Quatf(
            *map(float, node.attrib["quat"].split())).GetNormalized()

    root = "/World/" + name
    UsdGeom.Xform.Define(stage, root)
    base = UsdGeom.Xform.Define(stage, root + "/base")
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    # The welded root needs a valid inertia for PhysX. It cannot move and
    # therefore contributes no generalized force on the moving joints.
    base_mass = UsdPhysics.MassAPI.Apply(base.GetPrim())
    base_mass.CreateMassAttr(1.)
    base_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.01))
    fixed = UsdPhysics.FixedJoint.Define(stage, root + "/mount")
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
    parent = base.GetPath()
    position = Gf.Vec3f(0.)
    rotation = Gf.Quatf(1.)
    source = ET.parse(path)
    if list(map(
            float,
            source.find("option").get("gravity").split())) != [0., 0., -9.81]:
        raise ValueError("unexpected gravity vector")
    node = source.find("worldbody")
    drive = []
    for key in joints:
        node, = node.findall("body")
        hinge, = node.findall("joint")
        if hinge.get("type") != "hinge" or hinge.get("name") != key or vector(
                hinge, "pos").GetLength() != 0:
            raise ValueError("expected ordered hinges at the link origins")
        origin = vector(node, "pos")
        local = quat(node)
        position += rotation.Transform(origin)
        rotation = (rotation * local).GetNormalized()
        link = UsdGeom.Xform.Define(stage, root + "/" + node.get("name"))
        link.AddTranslateOp().Set(Gf.Vec3d(position))
        link.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(rotation)
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        inertia = UsdPhysics.MassAPI.Apply(link.GetPrim())
        tensor = node.find("inertial")
        inertia.CreateMassAttr(float(tensor.get("mass")))
        inertia.CreateCenterOfMassAttr(vector(tensor, "pos"))
        inertia.CreatePrincipalAxesAttr(quat(tensor))
        inertia.CreateDiagonalInertiaAttr(vector(tensor, "diaginertia"))
        axis = Gf.Vec3d(vector(hinge, "axis")).GetNormalized()
        align = Gf.Quatf(Gf.Rotation(Gf.Vec3d.ZAxis(), axis).GetQuat())
        joint = UsdPhysics.RevoluteJoint.Define(stage, root + "/" + key)
        joint.CreateAxisAttr("Z")
        joint.CreateBody0Rel().SetTargets([parent])
        joint.CreateBody1Rel().SetTargets([link.GetPath()])
        joint.CreateLocalPos0Attr(origin)
        joint.CreateLocalRot0Attr(local * align)
        joint.CreateLocalRot1Attr(align)
        parent = link.GetPath()
        drive.append((float(hinge.get("armature",
                                      "0")), float(hinge.get("damping", "0"))))
    if node.findall("body"):
        raise ValueError("unexpected additional child body")
    return drive


def verify(sim, directory, name, robot, drive, output):
    import numpy as np
    from capture_io import check_time_order, dataset_header, read_raw_blocks
    joints = robot["joint_names"]
    view = sim.create_articulation_view("/World/" + name + "/base")
    if (view.count != 1 or not view.shared_metatype.fixed_base or
            list(view.shared_metatype.dof_names) != joints):
        raise ValueError(f"{name} invalid PhysX articulation or joint order")
    indices = np.array([0], dtype=np.uint32)
    rotor, damping = np.asarray(drive).T
    header = dataset_header(joints)
    path = directory / name / "holdout.csv"
    measured = read_raw_blocks(path, header)
    native = read_raw_blocks(
        directory / name / "holdout_predicted_physical_arm.csv", header)
    count = 0
    previous = -np.inf
    result = {"max_difference_nm": -1.}
    with (output / (name + ".csv")).open("x", newline="",
                                         encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(dataset_header(joints, ("tau_gravity_nm",)))
        for rows, prediction in zip(measured, native, strict=True):
            if not np.array_equal(rows[:, :-len(joints)],
                                  prediction[:, :-len(joints)]):
                raise ValueError("different holdout states")
            check_time_order(path, rows[:, 0], previous)
            previous = rows[-1, 0]
            for row in prediction:
                q, v, a, tau = np.split(row[1:], 4)
                view.set_dof_positions(q[None].astype(np.float32), indices)
                view.set_dof_velocities(v[None].astype(np.float32), indices)
                sim.update_articulations_kinematic()
                g = view.get_gravity_compensation_forces()[0].copy()
                c = view.get_coriolis_and_centrifugal_compensation_forces()[0]
                m = view.get_generalized_mass_matrices()[0]
                predicted = m @ a + c + g + rotor * a + damping * v
                errors = abs(predicted - tau)
                if not np.isfinite(errors).all():
                    raise ValueError("nonfinite PhysX torque")
                j = int(errors.argmax())
                if errors[j] > result["max_difference_nm"]:
                    result.update(max_difference_nm=float(errors[j]),
                                  worst_joint=joints[j],
                                  worst_time_s=float(row[0]))
                writer.writerow([row[0], *g])
                count += 1
    if count < 3 or count != robot["samples"]["holdout"]:
        raise ValueError(f"{name} unexpected holdout sample count")
    if result["max_difference_nm"] > 1.e-4:
        raise ValueError(f"{name} excessive PhysX torque difference {result}")
    print(name,
          count,
          "maximum torque difference",
          result["max_difference_nm"],
          flush=True)
    result["samples"] = count
    return result


def run(directory, output):
    from reference_plan import ARMS
    import omni.physx
    import omni.physics.tensors as tensors
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema, UsdUtils
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    physx = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx.CreateEnableGPUDynamicsAttr(False)
    physx.CreateBroadphaseTypeAttr("MBP")
    robots = json.loads((directory / "report.json").read_text())["robots"]
    if not robots or set(robots) - ARMS.keys():
        raise ValueError("expected PM01 or OpenArm")
    terms = {}
    for name, r in robots.items():
        if tuple(r["joint_names"]) != ARMS[name].joints:
            raise ValueError("unexpected joint order")
        terms[name] = chain(stage, directory / name / "identified_arm.xml",
                            name, r["joint_names"])
    interface = omni.physx.get_physx_simulation_interface()
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    interface.attach_stage(stage_id.ToLongInt())
    try:
        # PhysX inserts articulations on the first step. Every check below
        # resets q and v to the recorded state without integrating it.
        interface.simulate(1. / 240., 0.)
        interface.fetch_results()
        sim = tensors.create_simulation_view("numpy", stage_id.ToLongInt())
        results = {
            name: verify(sim, directory, name, r, terms[name], output)
            for name, r in robots.items()
        }
        del sim
    finally:
        interface.detach_stage()
        cache.Erase(stage_id)
    (output / "report.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    root = Path(os.environ["ISAAC_PATH"])
    kit_args = ["--/app/useFabricSceneDelegate=false"]
    for folder in ("exts", "extscache"):
        kit_args.extend(["--ext-folder", str(root / folder)])
    for extension in ("omni.kit.loop", "omni.kit.usd.layers",
                      "omni.kit.usd.mdl", "omni.materialx.libs", "omni.usd",
                      "omni.physx", "omni.physx.tensors"):
        kit_args.extend(["--enable", extension])
    app = SimulationApp(
        {
            "headless": True,
            "limit_cpu_threads": 2,
            "extra_args": kit_args
        },
        experience=None)
    try:
        from capture_io import output_directory
        with output_directory(args.output, staging_prefix=".physx-") as stage:
            run(args.directory, stage)
    except Exception:
        # Fast Kit shutdown can otherwise mask an active Python exception.
        import traceback
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()
