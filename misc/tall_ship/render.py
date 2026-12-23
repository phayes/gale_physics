"""Render named views of GALE with Cycles on four CPU threads.

    blender --background build/gale.blend --python render.py -- --view bow,stern

Use `--glb` to inspect the export or `--sea` to add water and a low sun. Set the
width in pixels with `--width`, the sample limit with `--samples` and the output
folder with `--out`. Use `--flipped` to highlight reversed faces in red."""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from shipkit import materials  # noqa: E402

# Each view gives the camera and target in metres (forward, port, up), the focal length
# in millimetres and the image height divided by its width.
VIEWS = {
    "side": ((3, 120, 14), (5.5, 0, 21.5), 50, .80),
    "bow": ((60, 38, 9), (4, 0, 17.5), 42, .80),
    "bow_low": ((44, 20, 3.0), (10, 0, 12.5), 32, 1.2),
    "stern": ((-58, 34, 12), (-3, 0, 17.5), 42, .80),
    "stern_close": ((-40, 9, 9.5), (-22, 0, 7.0), 50, .8),
    "gallery": ((-33.5, 14, 8.5), (-22, 2.5, 7.0), 45, .8),
    "figurehead": ((33.5, 9.5, 5.5), (25.2, 0, 5.3), 50, .8),
    "figure_side": ((25.6, 11.0, 6.3), (25.6, 0, 5.9), 65, .9),
    "figure_front": ((33.5, 6.5, 6.0), (25.8, 0, 5.8), 65, .9),
    "figure_head": ((29.3, 3.6, 6.9), (26.6, 0, 6.7), 65, .75),
    "head": ((36, 15, 4.5), (22, 0, 5), 45, .7),
    "deck": ((-12.3, 2.4, 9.3), (8, -.4, 6.0), 24, .66),
    "deck_fore": ((20.5, 2.6, 9.0), (2, -1, 5.5), 24, .66),
    "waist": ((3.0, 4.2, 8.6), (9.5, -2.0, 3.6), 24, .66),
    "poop": ((-23.0, 2.6, 12.2), (-9, -.5, 7.6), 24, .66),
    "aloft": ((8.5, 5.0, 7.5), (-1.5, -1.0, 30.0), 20, 1.4),
    "top": ((12, 14, 26), (-3, 0, 21), 45, .8),
    "broadside": ((-2, 32, 5.5), (-2, 0, 5.0), 40, .5),
    "ports": ((-2, 17, 5.5), (-6, 5, 3.8), 40, .7),
    "above": ((-32, 34, 62), (1, 0, 12), 45, .85),
    "hull_bow": ((44, 24, 4), (14, 0, 3), 50, .5),
    "hull_stern": ((-46, 24, 3), (-14, 0, 3), 50, .5),
    "wheel": ((-9.0, 2.6, 8.6), (-13.2, -.3, 7.0), 30, .66),
    "north_wind": ((-31, 1.2, 10.6), (-25.5, 0, 10.4), 50, .6),
    "anchor": ((30, 13, 7), (18.5, 4.5, 5.6), 45, .66),
    "trees": ((9, 9, 38), (-2, 0, 36.5), 50, .8),
    "stern_below": ((-34, 8, 1.2), (-22.5, 1, 4.2), 40, .7),
    "port": ((-10.5, 11.5, 5.2), (-12.4, 4.5, 4.9), 60, .7),
    "bottom": ((25, 40, -14), (2, 0, 0), 40, .5),
    "flag": ((-25.0, -20.5, 16.6), (-26.9, -4.6, 18.0), 50, .72),
    "hero": ((78, -50, 4.6), (4.5, 0, 21.5), 42, .72),
    "hero_port": ((66, 58, 4.6), (7.5, 0, 21.8), 33, .72),
    "hero_stern": ((-62, 44, 7.5), (-1, 0, 20.5), 36, .80),
}


def option(name, default=None):
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--" + name not in args:
        return default
    i = args.index("--" + name)
    return args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else True


def place(p):
    return Vector((p[1], -p[0], p[2]))


def camera(view):
    pos, target, lens, _ = VIEWS[view]
    cam = bpy.data.cameras.new(view)
    ob = bpy.data.objects.new(view, cam)
    bpy.context.scene.collection.objects.link(ob)
    cam.lens, cam.clip_start, cam.clip_end = lens, .05, 4000
    ob.location = place(pos)
    ob.rotation_euler = (place(target) - place(pos)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = ob


def light(sea):
    """Light the ship with sky and sun. Set `--azimuth` in degrees from the bow
    towards port and `--sun` in degrees above the horizon."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Sky")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    sky = nodes.new("ShaderNodeTexSky")
    azimuth = float(option("azimuth", 62 if not sea else 128))
    height = float(option("sun", 38 if not sea else 7.0))
    kinds = [e.identifier for e in sky.bl_rna.properties["sky_type"].enum_items]
    sky.sky_type = "MULTIPLE_SCATTERING" if "MULTIPLE_SCATTERING" in kinds else "NISHITA"
    sky.sun_elevation, sky.sun_rotation = math.radians(height), 0
    sky.sun_disc = False
    links.new(sky.outputs[0], nodes["Background"].inputs[0])
    nodes["Background"].inputs[1].default_value = float(option("sky", .16 if not sea else .30))

    # A separate sun lamp lets `--power` adjust direct light independently of the sky.
    a, e = math.radians(azimuth), math.radians(height)
    direction = Vector(place((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))))
    sky.sun_rotation = math.atan2(direction.x, direction.y)
    lamp = bpy.data.lights.new("Sun", "SUN")
    lamp.energy = float(option("power", 3.6 if not sea else 4.2))
    lamp.angle = math.radians(.6 if not sea else 1.2)
    lamp.color = (1, .93, .82) if not sea else (1, .60, .26)
    ob = bpy.data.objects.new("Sun", lamp)
    ob.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(ob)


def flipped():
    """Show the backs of faces in red to help spot reversed surfaces. Cloth keeps its
    usual materials because both sides are visible."""
    mat = bpy.data.materials.new("check")
    mat.use_nodes = True
    n, l = mat.node_tree.nodes, mat.node_tree.links
    geo, glow, body, blend = (n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeEmission"),
                              n.new("ShaderNodeBsdfDiffuse"), n.new("ShaderNodeMixShader"))
    glow.inputs[0].default_value, glow.inputs[1].default_value = (1, 0, 0, 1), 3
    l.new(geo.outputs["Backfacing"], blend.inputs[0])
    l.new(body.outputs[0], blend.inputs[1])
    l.new(glow.outputs[0], blend.inputs[2])
    l.new(blend.outputs[0], n["Material Output"].inputs[0])
    for me in bpy.data.meshes:
        for i, m in enumerate(me.materials):
            if m and m.name.split(".")[0] not in materials.CLOTH:
                me.materials[i] = mat


def drop_comments(path):
    """Remove comments from the JPEG header in place without recompressing the image."""
    with open(path, "rb") as f:
        data = f.read()
    kept, i = data[:2], 2

    # Skip comments (0xFE) and copy the first scan (0xDA) and all that follows.
    while data[i + 1] != 0xDA:
        if data[i + 1] == 0xFF:
            i += 1
            continue
        end = i + 2 + int.from_bytes(data[i + 2:i + 4], "big")
        if data[i + 1] != 0xFE:
            kept += data[i:end]
        i = end
    with open(path, "wb") as f:
        f.write(kept + data[i:])


def main():
    scene = bpy.context.scene
    if option("glb"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        bpy.ops.import_scene.gltf(filepath=os.path.join(HERE, "gale.glb"))
    sea = option("sea")
    materials.let_light_through()
    if option("flipped"):
        flipped()
    light(sea)
    if sea:
        from shipkit import sea as water
        water.add(int(option("detail", 1)))

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode, scene.render.threads = "FIXED", 4
    scene.cycles.samples = int(option("samples", 24))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.use_auto_tile = False
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = float(option("exposure", 0))

    # Turn off Blender's stamps so file paths, dates and render settings stay off the image.
    for name in scene.render.bl_rna.properties.keys():
        if name.startswith("use_stamp"):
            setattr(scene.render, name, False)

    out = str(option("out", os.path.join(HERE, "build", "drafts")))
    os.makedirs(out, exist_ok=True)
    width = int(option("width", 1000))
    for view in str(option("view", "bow")).split(","):
        camera(view)
        scene.render.resolution_x, scene.render.resolution_y = width, int(width * VIEWS[view][3])
        scene.render.image_settings.file_format = "JPEG" if option("jpeg") else "PNG"
        scene.render.filepath = os.path.join(out, view + str(option("suffix", "")))
        bpy.ops.render.render(write_still=True)
        if option("jpeg"):
            drop_comments(scene.render.filepath + ".jpg")
        print("rendered", view, flush=True)


main()
