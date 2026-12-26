"""Optional rigid-body dynamics backends for exported arm checks."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

import numpy as np


@contextmanager
def drake(path, arm):
    from pydrake.multibody.parsing import Parser
    from pydrake.multibody.plant import MultibodyPlant
    from pydrake.multibody.tree import MultibodyForces

    plant = MultibodyPlant(time_step=0.)
    instance, = Parser(plant).AddModels(str(path))
    plant.WeldFrames(plant.world_frame(),
                     plant.GetFrameByName(arm.base, instance))
    plant.Finalize()
    joints = [plant.GetJointByName(j, instance) for j in arm.joints]
    if (plant.num_positions() != len(joints) or
            plant.num_velocities() != len(joints) or
            any(j.position_start() != i or j.velocity_start() != i
                for i, j in enumerate(joints))):
        raise ValueError("unexpected Drake joint order")
    context = plant.CreateDefaultContext()
    forces = MultibodyForces(plant)

    def inverse(q, v, a):
        plant.SetPositions(context, q)
        plant.SetVelocities(context, v)
        plant.CalcForceElementsContribution(context, forces)
        return plant.CalcInverseDynamics(context, a, forces)

    def mass(q):
        plant.SetPositions(context, q)
        return plant.CalcMassMatrix(context)

    yield inverse, mass


def fixed_base_model(path, arm):
    """Omit inertia-free fixed end frames that would otherwise gain 1 kg."""
    root = ET.parse(path).getroot()
    links = {link.attrib["name"]: link for link in root.findall("link")}

    def link_name(joint, role):
        element = joint.find(role)
        name = element.get("link") if element is not None else None
        if name not in links:
            raise ValueError(
                f"{joint.get('name')}: invalid {role} link {name!r}")
        return name

    joints = root.findall("joint")
    parents = {link_name(joint, "parent") for joint in joints}
    for joint in joints:
        name = link_name(joint, "child")
        link = links[name]
        if link.find("inertial") is not None:
            continue
        # The exporter folds fixed descendants into the moving inertia.
        # Only discard known terminal frames, never an intermediate link.
        if (joint.get("type") != "fixed" or
                joint.get("name") not in arm.fixed_joints or name in parents):
            raise ValueError(f"missing inertia on {name}")
        root.remove(joint)
        root.remove(link)
    return root


@contextmanager
def dart(path, arm):
    from dartpy.utils import DartLoader

    loader = DartLoader()
    loader.setOptions(
        DartLoader.Options(defaultRootJointType=DartLoader.RootJointType.FIXED))
    urdf = ET.tostring(fixed_base_model(path, arm), encoding="unicode")
    model = loader.parseSkeletonString(urdf, str(path.resolve()))
    if model is None:
        raise ValueError("DART could not parse the arm")
    if tuple(model.getDof(i).getName()
             for i in range(model.getNumDofs())) != arm.joints:
        raise ValueError("unexpected DART joint order")
    model.setGravity(np.array([0., 0., -9.81]))

    def inverse(q, v, a):
        model.setPositions(q)
        model.setVelocities(v)
        model.setAccelerations(a)
        model.computeInverseDynamics(False, False, False)
        return model.getForces().copy()

    def mass(q):
        model.setPositions(q)
        return model.getMassMatrix().copy()

    yield inverse, mass


@contextmanager
def pybullet(path, arm):
    import pybullet as bullet
    client = bullet.connect(bullet.DIRECT)
    if client < 0:
        raise RuntimeError("could not start PyBullet DIRECT")
    try:
        bullet.setGravity(0., 0., -9.81, physicsClientId=client)
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "arm.urdf"
            root = fixed_base_model(path, arm)
            # A fixed base contributes no joint torque. Explicit zeros
            # suppress Bullet's default inertia warning for that link.
            base = root.find(f"link[@name='{arm.base}']")
            if base is None:
                raise ValueError("missing fixed base")
            if base.find("inertial") is None:
                base.append(
                    ET.fromstring(
                        '<inertial><mass value="0"/><inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/></inertial>'
                    ))
            # Match Bullet's axis normalization before it builds its
            # inverse dynamics model from rounded URDF axis coordinates.
            for axis in root.findall("joint/axis"):
                xyz = np.asarray(axis.attrib["xyz"].split(), dtype=float)
                length = np.linalg.norm(xyz)
                if xyz.shape != (3,) or not np.isfinite(length) or length == 0.:
                    raise ValueError("invalid joint axis")
                axis.set("xyz", " ".join(map(str, xyz / length)))
            ET.ElementTree(root).write(model, encoding="utf-8")
            body = bullet.loadURDF(str(model),
                                   useFixedBase=True,
                                   flags=bullet.URDF_USE_INERTIA_FROM_FILE,
                                   physicsClientId=client)
        joints = [
            bullet.getJointInfo(body, i, physicsClientId=client)
            for i in range(bullet.getNumJoints(body, physicsClientId=client))
        ]
        if tuple(j[1].decode()
                 for j in joints
                 if j[2] != bullet.JOINT_FIXED) != arm.joints:
            raise ValueError("unexpected PyBullet joint order")

        def inverse(q, v, a):
            return np.asarray(
                bullet.calculateInverseDynamics(body,
                                                q.tolist(),
                                                v.tolist(),
                                                a.tolist(),
                                                physicsClientId=client))

        def mass(q):
            return np.asarray(
                bullet.calculateMassMatrix(body,
                                           q.tolist(),
                                           physicsClientId=client))

        yield inverse, mass
    except bullet.error as exc:
        raise ValueError(f"PyBullet: {exc}") from exc
    finally:
        bullet.disconnect(physicsClientId=client)
