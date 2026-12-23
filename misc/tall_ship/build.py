"""Build GALE in Blender and save the scene as `build/gale.blend`. A full build
also writes `gale.glb` and the simulation data in `ship.json`.

Run `blender --background --python build.py` from this folder. Append `-- --draft`
to skip baked shadows and both exports, or `-- --paint hull,gilt` to refresh
selected textures."""

import os
import sys
import time

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from shipkit import export, materials, ship, textures  # noqa: E402

BUILD = os.path.join(HERE, "build")


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    start = time.time()
    folder = os.path.join(BUILD, "textures")
    if "--paint" in args:
        textures.paint_all(folder, args[args.index("--paint") + 1].split(","))
    textures.paint_all(folder)
    if "--paint-only" in args:
        return

    # Start with an empty scene so the export contains only the ship.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    built = ship.build(materials.make(folder))
    export.keep_records(built)
    print(f"built in {time.time() - start:.0f} s")
    if "--draft" not in args:
        export.shade(built)
        export.write_json(built, os.path.join(HERE, "ship.json"))
        export.write_glb(built, os.path.join(HERE, "gale.glb"))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BUILD, "gale.blend"), check_existing=False)
    export.report(built)
    print(f"finished in {time.time() - start:.0f} s")


main()
