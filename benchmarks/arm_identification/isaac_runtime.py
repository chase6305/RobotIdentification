"""Start a standalone Isaac Sim session for non-rendering USD work."""

import os
from pathlib import Path


def headless_app(threads, *extensions):
    # The default experience can compile RTX shaders even with the viewport
    # disabled. Load only the USD runtime and the requested simulation APIs.
    from isaacsim import SimulationApp
    root = Path(os.environ["ISAAC_PATH"])
    kit_args = ["--/app/useFabricSceneDelegate=false"]
    for folder in ("exts", "extscache"):
        kit_args.extend(["--ext-folder", str(root / folder)])
    for extension in ("omni.kit.loop", "omni.kit.usd.layers",
                      "omni.kit.usd.mdl", "omni.materialx.libs", "omni.usd",
                      *extensions):
        kit_args.extend(["--enable", extension])
    return SimulationApp(
        {
            "headless": True,
            "limit_cpu_threads": threads,
            "extra_args": kit_args
        },
        experience=None)
