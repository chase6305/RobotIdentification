"""Play the recorded, kinematic arm twin using Isaac Sim's Python runtime."""

import argparse
import csv
import math
from pathlib import Path
import sys


def sample_stage(stage, output):
    """Record base-relative link positions at authored times, in meters."""
    from pxr import Usd, UsdGeom
    if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(
            stage) != 1.:
        raise ValueError("expected a Z-up stage in meters")
    start, end = int(stage.GetStartTimeCode()), int(stage.GetEndTimeCode())
    fps = stage.GetTimeCodesPerSecond()
    world = stage.GetPrimAtPath("/World")
    if not world:
        raise ValueError("expected /World in the Blender stage")
    bases = [
        p for p in world.GetChildren()
        if p.GetName().split("_")[0] in ("pm01", "openarm")
    ]
    frames = []
    # USD loaders can enumerate sibling display bases in a different order.
    for base in sorted(bases, key=lambda prim: prim.GetName()):
        for prim in Usd.PrimRange(base):
            if prim.IsA(UsdGeom.Xform) and prim != base and UsdGeom.Xformable(
                    prim).TransformMightBeTimeVarying():
                frames.append((base, prim))
    if not frames or end <= start or fps <= 0:
        raise ValueError("expected animated PM01 or OpenArm links")
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "robot", "link", "x_m", "y_m", "z_m"])
        for frame in range(start, end + 1):
            cache = UsdGeom.XformCache(Usd.TimeCode(frame))
            for base, prim in frames:
                relative = cache.GetLocalToWorldTransform(
                    prim) * cache.GetLocalToWorldTransform(base).GetInverse()
                writer.writerow([(frame - 1) / fps,
                                 base.GetName(),
                                 prim.GetName(),
                                 *relative.ExtractTranslation()])
    print(f"Sampled {len(frames)} animated links over {end-start+1} frames",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--positions",
                        type=Path,
                        help="new CSV for base-relative positions")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    path = args.stage.resolve(strict=True)
    if args.positions and args.positions.exists():
        parser.error("choose a new positions file")
    # Kit also reads argv. Keep the replay options local to this script.
    sys.argv = sys.argv[:1]
    if args.headless:
        from isaac_runtime import headless_app
        app = headless_app(args.threads, "omni.timeline")
    else:
        from isaacsim import SimulationApp
        app = SimulationApp({
            "headless": False,
            "multi_gpu": False,
            "limit_cpu_threads": args.threads
        })
    try:
        import omni.usd
        import omni.timeline
        context = omni.usd.get_context()
        if not context.open_stage(str(path)):
            raise RuntimeError(f"cannot open {path}")
        app.update()
        stage = context.get_stage()
        if args.positions:
            sample_stage(stage, args.positions)
        timeline = omni.timeline.get_timeline_interface()
        fps = stage.GetTimeCodesPerSecond()
        first, last = int(stage.GetStartTimeCode()), int(stage.GetEndTimeCode())
        if args.headless:
            for index in range(first, last + 1):
                timeline.set_current_time(index / fps)
                app.update()
                if not math.isclose(timeline.get_current_time(),
                                    index / fps,
                                    rel_tol=0.,
                                    abs_tol=1e-6):
                    raise RuntimeError(f"timeline missed frame {index}")
            print(f"Replayed {last-first+1} frames", flush=True)
        else:
            from omni.kit.viewport.utility import get_active_viewport
            viewport = get_active_viewport()
            cameras = [
                prim for prim in stage.Traverse()
                if prim.GetTypeName() == "Camera"
            ]
            if viewport and cameras:
                viewport.camera_path = cameras[0].GetPath()
            timeline.set_looping(True)
            timeline.play()
            while app.is_running():
                app.update()
    except Exception:
        # Fast Kit shutdown can otherwise mask an active Python exception.
        import traceback
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()


if __name__ == "__main__":
    main()
