"""Blender background renderer for recorded fixed-base arm trajectories."""

import argparse
import bisect
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import bpy
from mathutils import Euler, Matrix, Vector


def xyz(tag, attr):
    return Vector(tuple(map(float, tag.get(attr, "0 0 0").split())))


def pose(tag):
    origin = tag.find("origin")
    if origin is None:
        return Matrix.Identity(4)
    return Matrix.Translation(xyz(origin, "xyz")) @ Euler(
        xyz(origin, "rpy"), "XYZ").to_matrix().to_4x4()


def frame(name, parent=None, transform=None):
    obj = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
    if transform is not None:
        obj.matrix_basis = transform
    return obj


def visual_parts(folder, link, parent):
    for visual in link.findall("visual"):
        mesh = visual.find("geometry/mesh")
        if mesh is None:
            raise ValueError("expected a visual mesh")
        path = (folder / mesh.get("filename")).resolve()
        if path.suffix.lower() != ".glb" or not path.is_file():
            raise ValueError(f"missing GLB visual {path}")
        previous = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(path))
        imported = set(bpy.data.objects) - previous
        # The asset library stores URDF coordinates directly in GLB.
        # Undo Blender's glTF Y-up conversion before applying visual origin.
        scale = Vector(tuple(map(float, mesh.get("scale", "1 1 1").split())))
        local = pose(visual) @ Matrix.Diagonal(
            (*scale, 1.)) @ Matrix.Rotation(-math.pi / 2, 4, "X")
        pieces = [(obj, local @ obj.matrix_world)
                  for obj in imported
                  if obj.type == "MESH"]
        if not pieces:
            raise ValueError(f"empty visual {path}")
        for obj, transform in pieces:
            obj.parent = parent
            obj.matrix_basis = transform
            if not obj.data.has_custom_normals:
                obj.data.polygons.foreach_set("use_smooth",
                                              [True] * len(obj.data.polygons))
        for obj in imported:
            if obj.type != "MESH":
                bpy.data.objects.remove(obj, do_unlink=True)


def material(name, color, roughness=.35, metallic=.0):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def payload(info, source, parent, size):
    bpy.ops.mesh.primitive_cube_add(size=1.)
    box = bpy.context.object
    box.name = "Fitted load"
    box.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    box.parent = parent
    box.location = info["payload_center_xyz_m"]
    if "payload_flange_joint" in info:
        flange = source.find(f"joint[@name='{info['payload_flange_joint']}']")
        box.rotation_euler = pose(flange).to_euler()
    box.data.materials.append(material("Amber", (.95, .24, .025), .26, .22))
    bevel = box.modifiers.new("Machined edges", "BEVEL")
    bevel.width, bevel.segments = min(size) * .08, 4
    return box


def rig(args, report, name, offset):
    info = report["robots"][name]
    path = args.assets_root / info["urdf"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["urdf_sha256"]:
        raise ValueError(f"source URDF differs from capture for {name}")
    source = ET.parse(path)
    model = ET.parse(args.directory / name / "nominal.urdf")
    base = info["fixed_base"]
    root = frame(name)
    root.location = offset
    links = {base: root}
    motors = {}
    for joint in model.findall("joint"):
        key = joint.get("name")
        parent = links[joint.find("parent").get("link")]
        child = joint.find("child").get("link")
        pivot = frame(key, parent, pose(joint))
        links[child] = frame(child, pivot)
        if joint.get("type") == "revolute":
            axis = xyz(joint.find("axis"), "xyz").normalized()
            links[child].rotation_mode = "AXIS_ANGLE"
            links[child].rotation_axis_angle = (0., *axis)
            motors[key] = links[child]
    for link, obj in links.items():
        visual_parts(path.parent, source.find(f"link[@name='{link}']"), obj)
    box = None
    if report["payload_kg"] > 0:
        box = payload(info, source, links[info["payload_parent"]],
                      report["payload_box_size_m"])
    return root, [motors[j] for j in info["joint_names"]], box


def read_trace(path, names):
    times, rows = [], []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if header[:len(names) + 1] != ["time_s"] + ["q/" + k for k in names]:
            raise ValueError(f"wrong joint order in {path}")
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"wrong column count in {path}")
            t, *q = map(float, row[:len(names) + 1])
            if (times and
                    t <= times[-1]) or not all(map(math.isfinite, [t, *q])):
                raise ValueError(f"invalid sample in {path}")
            times.append(t)
            rows.append(q)
    if len(times) < 2 or times[0] != 0.:
        raise ValueError("expected a trajectory starting at zero")
    return times, rows


def animate(motors, box, trace, fps, attach, detach, changes):
    times, rows = trace
    count = max(1, round(times[-1] * fps))
    previous = None
    for i in range(count):
        t = i / fps
        right = min(len(times) - 1, bisect.bisect_right(times, t))
        left = right - 1
        weight = (t - times[left]) / (times[right] - times[left])
        angles = tuple(a + weight * (b - a)
                       for a, b in zip(rows[left], rows[right], strict=True))
        visible = visible_at(t, attach, detach)
        if changes is not None:
            # Union across rigs: even one moving joint or load event must render.
            state = (angles, visible)
            if state != previous:
                changes.add(i + 1)
            previous = state
        for motor, angle in zip(motors, angles, strict=True):
            motor.rotation_axis_angle[0] = angle
            motor.keyframe_insert(data_path="rotation_axis_angle",
                                  index=0,
                                  frame=i + 1)
        if box is not None and (attach is not None or detach is not None):
            box.hide_render = not visible
            box.keyframe_insert(data_path="hide_render", frame=i + 1)
    return count


FLOOR = -.42


def mount(root):
    """Add a display stand up to the bottom of the fixed base visual."""
    bpy.context.view_layer.update()
    verts = [
        obj.matrix_world @ Vector(corner) for obj in root.children
        if obj.type == "MESH" for corner in obj.bound_box
    ]
    if not verts:
        return
    top = min(v.z for v in verts) + .003
    x, y, _ = root.location
    dark = material("Anodized steel", (.035, .055, .085), .28, .7)
    trim = material("Machined alloy", (.36, .44, .55), .25, .72)
    accent = material("Index stripe", (.99, .23, .025), .28, .3)

    def disc(z1, z2, radius, mat):
        bpy.ops.mesh.primitive_cylinder_add(vertices=96,
                                            radius=radius,
                                            depth=z2 - z1,
                                            location=(x, y, .5 * (z1 + z2)))
        part = bpy.context.object
        part.name = "Stand"
        part.data.materials.append(mat)
        for poly in part.data.polygons:
            poly.use_smooth = abs(poly.normal.z) < .1
        bevel = part.modifiers.new("Edge radius", "BEVEL")
        bevel.width, bevel.segments = min(.003, .2 * (z2 - z1)), 3

    disc(FLOOR, FLOOR + .022, .165, dark)
    disc(FLOOR + .022, FLOOR + .027, .156, trim)
    disc(FLOOR + .027, FLOOR + .045, .138, dark)
    disc(FLOOR + .045, top - .021, .054, dark)
    disc(top - .021, top - .016, .062, accent)
    disc(top - .016, top, .078, trim)
    for i in range(8):
        angle = i * math.pi / 4
        disc(FLOOR + .045, FLOOR + .047, .006, trim)
        bpy.context.object.location.xy = (x + .117 * math.cos(angle),
                                          y + .117 * math.sin(angle))


def fit_camera(scene, count):
    # One fixed framing for the complete trajectory, including partial renders.
    camera = scene.camera
    view = camera.rotation_euler.to_matrix().transposed()
    parts = [(obj, [Vector(c)
                    for c in obj.bound_box])
             for obj in scene.objects
             if obj.type == "MESH" and obj.name != "Ground"]
    lo, hi = Vector((1e6, 1e6, 1e6)), Vector((-1e6, -1e6, -1e6))
    for i in range(1, count + 1):
        scene.frame_set(i)
        for obj, corners in parts:
            world = obj.matrix_world
            for c in corners:
                p = view @ (world @ c)
                lo.x, lo.y = min(lo.x, p.x), min(lo.y, p.y)
                hi.x, hi.y = max(hi.x, p.x), max(hi.y, p.y)
    camera.location = view.transposed() @ Vector(
        ((hi.x + lo.x) / 2, (hi.y + lo.y) / 2, 3.))
    camera.data.ortho_scale = 1.13 * max(hi.x - lo.x, (hi.y - lo.y) * 16 / 9)
    print("Full trajectory width", camera.data.ortho_scale, flush=True)


def studio(scene):
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (.34, .40, .51)
    bpy.ops.mesh.primitive_plane_add(size=200., location=(0., 0., FLOOR))
    floor = bpy.context.object
    floor.name = "Ground"
    floor.data.materials.append(material("Slate", (.055, .084, .12), .5))
    for pos, watts, color, width in [
        ((1.7, -1.3, 2.1), 115, (1., .92, .83), 1.6),
        ((.8, 1.9, 1.4), 75, (.78, .89, 1.), 1.3),
        ((-1.6, 0., 1.7), 170, (.82, .92, 1.), 1.4)
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        lamp = bpy.context.object
        lamp.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        lamp.data.energy, lamp.data.size, lamp.data.color = watts, width, color
    bpy.ops.object.camera_add(location=(3., .45, .75))
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.rotation_euler = (-camera.location).to_track_quat("-Z",
                                                             "Y").to_euler()
    scene.camera = camera


def visible_at(t, attach, detach):
    return (attach is None or t >= attach) and (detach is None or t < detach)


def animate_usd_loads(path, fps, schedules):
    # Blender may omit a visibility change when a render starts hidden.
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(path))
    loads = [
        p for p in stage.Traverse()
        if p.IsA(UsdGeom.Xform) and p.GetName().startswith("Fitted_load")
    ]
    # Export order need not match the order of --columns. Resolve the
    # load through its owning display base, keeping the three clocks distinct.
    world = stage.GetPrimAtPath("/World")
    remaining = dict(schedules)
    for prim in loads:
        base = prim
        while base and base.GetParent() != world:
            base = base.GetParent()
        if not base or base.GetName() not in remaining:
            raise ValueError("unexpected or repeated payload in USD scene")
        attach, detach = remaining.pop(base.GetName())
        visibility = UsdGeom.Imageable(prim).CreateVisibilityAttr()
        last = None
        for index in range(int(stage.GetStartTimeCode()),
                           int(stage.GetEndTimeCode()) + 1):
            shown = visible_at((index - 1) / fps, attach, detach)
            if shown != last:
                visibility.Set(
                    UsdGeom.Tokens.inherited
                    if shown else UsdGeom.Tokens.invisible, Usd.TimeCode(index))
                last = shown
    if remaining:
        raise ValueError("missing payload in USD scene")
    stage.GetRootLayer().Save()


def render_stills(scene, changes):
    """Render contiguous moving spans and copy exact repeats in a fresh folder."""
    first, last = scene.frame_start, scene.frame_end
    reused = 0
    while first <= last:
        end = first
        while end < last and end + 1 in changes:
            end += 1
        scene.frame_end = end
        scene.frame_start = first
        if "FINISHED" not in bpy.ops.render.render(animation=True):
            raise RuntimeError("animation render failed")
        source = Path(scene.render.frame_path(frame=end))
        first = end + 1
        while first <= last and first not in changes:
            target = Path(scene.render.frame_path(frame=first))
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            first += 1
            reused += 1
    print(f"Reused {reused} still frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--assets-root",
                        type=Path,
                        default=Path("../HumanoidAssets"))
    parser.add_argument("--robot",
                        choices=("both", "pm01", "openarm"),
                        default="both")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--comparison",
        type=Path,
        help=
        "render three columns from compare_gravity.py or compare_tracking.py")
    choice.add_argument(
        "--columns",
        type=Path,
        nargs=3,
        help="three synchronized comparison CSVs, left to right")
    parser.add_argument(
        "--vary-load-times",
        action="store_true",
        help=
        "allow --columns to compare different pickup times for the same carry duration"
    )
    choice.add_argument("--trace",
                        type=Path,
                        help="comparison CSV for one robot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--usd",
        action="store_true",
        help=
        "export an animated OpenUSD stage to a new directory and skip PNG rendering"
    )
    parser.add_argument(
        "--reuse-stills",
        action="store_true",
        help="copy unchanged adjacent PNGs in a new output directory")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not 1 <= args.fps <= 120 or not 320 <= args.width <= 7680 or not 1 <= args.samples <= 1024:
        parser.error("invalid output settings")
    if args.reuse_stills and (args.usd or args.output.exists()):
        parser.error("--reuse-stills requires a new PNG output directory")
    report = json.loads((args.directory / "report.json").read_text())
    names = ("pm01", "openarm") if args.robot == "both" else (args.robot,)
    columns = args.columns
    if args.vary_load_times and not columns:
        parser.error("--vary-load-times requires --columns")
    if (args.trace or args.comparison or columns) and len(names) != 1:
        parser.error("select one robot for a comparison")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.max_bounces = 5
    scene.cycles.use_denoising = True
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = args.width
    scene.render.resolution_y = round(args.width * 9 / 16)
    scene.render.fps = args.fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_overwrite = False
    scene.render.filepath = str(args.output.resolve() / "frame_")
    runs = []
    attach = detach = None
    events = []
    if args.trace or args.comparison or columns:
        folder = args.comparison or (args.trace or columns[0]).parent
        meta = json.loads((folder / "comparison.json").read_text())
        if meta["robot"] != args.robot:
            parser.error("comparison robot does not match selection")
        if columns:
            reference = "reference_sha256" if "full" in meta[
                "results"] else "pose"
            fields = ("robot", reference, "steps", "timestep_s")
            if not args.vary_load_times:
                fields += ("attach_step", "detach_step")
            elif reference != "reference_sha256":
                parser.error("--vary-load-times requires moving references")
            for path in columns:
                info = json.loads((path.parent / "comparison.json").read_text())
                if any(k not in info or info[k] != meta.get(k) for k in fields):
                    parser.error(
                        "columns must share the same robot, reference, grid and load events"
                    )
                if args.vary_load_times:
                    on, off = info.get("attach_step"), info.get("detach_step")
                    if not (type(on) is int and type(off) is int and
                            0 < on < off < info["steps"]):
                        parser.error(
                            "each column needs interior pickup and release steps"
                        )
                    if off - on != meta["detach_step"] - meta["attach_step"]:
                        parser.error(
                            "columns must share the same carry duration")
                    events.append(
                        (on * info["timestep_s"], off * info["timestep_s"]))
                if path.stem not in info["results"]:
                    parser.error(f"missing comparison result for {path}")
        if meta["attach_step"] is not None:
            attach = meta["timestep_s"] * meta["attach_step"]
        if meta.get("detach_step") is not None:
            detach = meta["timestep_s"] * meta["detach_step"]
    if args.comparison:
        if "full" in meta["results"]:
            modes = ("feedback", "gravity", "full")
        else:
            fitted = "identified_payload" if "identified_payload" in meta[
                "results"] else "identified_arm"
            modes = ("feedback", "nominal", fitted)
        columns = [args.comparison / (mode + ".csv") for mode in modes]
    if columns:
        for index, path in enumerate(columns):
            y = .82 * (index - 1)
            offset = (0., y - .19,
                      .015) if args.robot == "pm01" else (0., y + .09, -.23)
            runs.append((args.robot, offset, path))
    else:
        for name in names:
            offset = (0., -.72, .015) if name == "pm01" else (0., .68, -.27)
            if len(names) == 1:
                offset = (0., -.22, .06) if name == "pm01" else (0., .09, -.30)
            runs.append((name, offset, args.trace or
                         args.directory / name / "holdout_dense.csv"))
    counts = []
    schedules = {}
    changes = set() if args.reuse_stills else None
    for index, (name, offset, trace) in enumerate(runs):
        root, motors, box = rig(args, report, name, offset)
        if args.columns:
            root.name = f"{name}_{index+1}_{trace.stem}"
        elif args.comparison:
            root.name = name + "_" + trace.stem
        mount(root)
        data = read_trace(trace, report["robots"][name]["joint_names"])
        if args.columns:
            times, poses = data
            if (len(times) != meta["steps"] + 1 or any(
                    t != i * meta["timestep_s"] for i, t in enumerate(times))):
                parser.error(f"unexpected time grid in {trace}")
            if index == 0:
                initial = poses[0]
            elif poses[0] != initial:
                parser.error("columns must start at the same joint positions")
        if events:
            attach, detach = events[index]
        schedules[root.name] = (attach, detach)
        counts.append(
            animate(motors, None if args.usd else box, data, args.fps, attach,
                    detach, changes))
    studio(scene)
    scene.frame_start, scene.frame_end = args.first, args.last or counts[0]
    if len(set(counts)
          ) != 1 or not 1 <= scene.frame_start <= scene.frame_end <= counts[0]:
        parser.error("invalid range or mismatched durations")
    if columns:
        scene.camera.location = (3., 0., .66)
        scene.camera.rotation_euler = (-scene.camera.location).to_track_quat(
            "-Z", "Y").to_euler()
    fit_camera(scene, counts[0])
    if columns:
        scene.camera.data.ortho_scale = max(scene.camera.data.ortho_scale, 2.46)
        scene.camera.location.y = 0.
    scene.frame_set(scene.frame_start)
    if args.usd:
        args.output.mkdir(parents=True, exist_ok=False)
        target = args.output.resolve() / "arms.usdc"
        status = bpy.ops.wm.usd_export(filepath=str(target),
                                       export_animation=True,
                                       root_prim_path="/World",
                                       relative_paths=True,
                                       export_materials=True,
                                       generate_preview_surface=True,
                                       export_lights=True,
                                       export_cameras=True)
        if "FINISHED" not in status or not target.is_file():
            raise RuntimeError("Blender could not export the animated scene")
        if any(pair != (None, None) for pair in schedules.values()):
            animate_usd_loads(target, args.fps, schedules)
        return
    args.output.mkdir(parents=True, exist_ok=not args.reuse_stills)
    if args.reuse_stills:
        render_stills(scene, changes)
    else:
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
