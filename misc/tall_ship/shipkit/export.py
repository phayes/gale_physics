"""Save the visible ship in `gale.glb` and the matching simulation data in
`ship.json`. The export includes shadows on fixed surfaces and a flat pose for
each sail and flag."""

import json
import os

import bpy
import numpy as np
from mathutils import Vector

from . import design as d, hull
from .kit import to_blender

WATER, SEA_DENSITY = 0.0, 1025.0
CENTRE_OF_MASS_Z = -.95  # Estimated centre of mass in metres relative to the waterline.


# -- records for the physics ---------------------------------------------------------

def gltf(p):
    """Convert (forward, port, up) to glTF (port, up, forward), rounding to four
    decimal places."""
    p = np.asarray(p, float)
    return np.round(np.stack([p[..., 1], p[..., 2], p[..., 0]], -1), 4).tolist()


def local(name, p):
    """Express a ship point relative to the named part's pivot and axes in glTF
    coordinates. Return `None` if the part is missing."""
    ob = bpy.data.objects.get(name)
    if ob is None:
        return None
    q = ob.matrix_world.inverted() @ Vector(to_blender(np.asarray(p, float)).tolist())
    return [round(q.x, 4), round(q.z, 4), round(-q.y, 4)]


def tie(name, p):
    return dict(object=name, position=gltf(p), local_position=local(name, p))


def records(b):
    """Collect the hull measurements, wind and moving parts for `ship.json` in the
    same coordinates as the exported model."""
    bpy.context.view_layer.update()
    sails = []
    for s in b.sails + b.flags:
        pts, cut = s["points"], s["as_cut"]
        corners = {k: dict(grid=c["grid"], object=c["object"], position=gltf(pts[tuple(c["grid"])]),
                           local_position=local(c["object"], pts[tuple(c["grid"])]) if c["object"] else None) for k, c in s["corners"].items()}
        sails.append(dict(object=s["object"], kind=s["kind"], grid=s["grid"], layout=s["layout"],
                          vertex_order="vertex = i * grid[1] + j", area=round(s["area"], 2), corners=corners, edges=s["edges"],
                          held_points=s["held"], points=gltf(pts.reshape(-1, 3)), as_cut=np.round(cut.reshape(-1, 2), 4).tolist()))
    ropes = [dict(object=r["object"], kind=r["kind"], radius=r["radius"], length=round(float(np.linalg.norm(np.diff(r["points"], axis=0), axis=1).sum()), 3),
                  start=tie(r["start"], r["points"][0]), end=tie(r["end"], r["points"][-1]),
                  via=[dict(v, position=gltf(r["points"][v["point"]])) for v in r["via"]], points=gltf(r["points"])) for r in b.ropes]
    hinges = [dict(object=h["object"], pivot=gltf(h["pivot"]), axis=gltf(h["axis"]), limits_degrees=h["limits"], angle_as_modelled=h["angle_as_modelled"])
              for h in b.hinges]
    cannons = [dict(object=c["object"], carriage=c["carriage"], deck=c["deck"], muzzle=gltf(c["muzzle"]), direction=gltf(c["direction"]),
                    trunnions=gltf(c["trunnions"]), bore_radius=c["bore_radius"], elevation_limits_degrees=c["elevation_limits"], recoil=c["recoil"]) for c in b.cannons]
    lanterns = [dict(object=q["object"], light_position=gltf(q["light"]), radius=round(q["radius"], 3), colour=q["colour"]) for q in b.lanterns]
    ratlines = [dict(object=r["object"], radius=r["radius"], shrouds=r["shrouds"], lines=[gltf(q) for q in r["lines"]]) for r in b.ratlines]

    # Set the ship's mass equal to the mass of seawater it displaces at the design
    # waterline.
    w = hull.hydrostatics()
    verts, faces = hull.buoyancy_hull()
    mass = w["volume"] * SEA_DENSITY
    centre = np.array([w["centre"][0], 0.0, CENTRE_OF_MASS_Z])
    height = w["centre"][2] + w["metacentric_radius"] - centre[2]
    jib = d.JIBBOOM["start"] + d.JIBBOOM["length"]
    from .spars import bowsprit_point
    return dict(
        name=d.NAME, units="metres, kilograms, degrees",
        axes="glTF: +Y up, +Z towards the bow, +X to port; origin amidships at the waterline",
        hull=dict(length_on_waterline=round(float(d.stem_f(0) - d.stern_f(0)), 2), length_of_hull=round(float(d.stem_f(6) - d.stern_f(9.9)), 2),
                  length_overall=round(float(bowsprit_point(jib)[0] - d.stern_f(9.9) + .4), 2), beam=round(2 * float(d.half(2.0, 1.0)), 2), draught=d.DRAUGHT,
                  height_of_main_truck=d.MASTS["Main"]["sections"][2][1] + .16, waterline_y=WATER,
                  displaced_volume=round(w["volume"], 1), mass=round(mass), centre_of_mass=gltf(centre), centre_of_buoyancy=gltf(w["centre"]),
                  waterplane_area=round(w["waterplane"], 1), metacentric_height=round(float(height), 2),
                  notes="mass follows from the displaced water; the centre of mass is an estimate placed directly above the centre of buoyancy"),
        buoyancy_hull=dict(vertices=gltf(verts), faces=faces, notes="closed surface, faces wound outwards, two sides symmetric"),
        wind=dict(direction=gltf(d.WIND), flags=gltf(d.FLAG_WIND), notes="direction the wind blows towards in the modelled pose"),
        sails=[s for s in sails if s["kind"] != "flag"], flags=[s for s in sails if s["kind"] == "flag"],
        ropes=ropes, ratlines=ratlines, hinges=hinges, cannons=cannons, lanterns=lanterns)


def write_json(b, path):
    """Save the simulation data at `path`, keeping each list entry on its own line
    for inspection."""
    data = records(b)
    out = []
    for key, value in data.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            body = ",\n".join("  " + json.dumps(v, separators=(",", ":")) for v in value)
            out.append(f'"{key}": [\n{body}\n]')
        else:
            out.append(f'"{key}": ' + json.dumps(value, separators=(", ", ": ") if key != "buoyancy_hull" else (",", ":")))
    with open(path, "w") as f:
        f.write("{\n" + ",\n".join(out) + "\n}\n")
    print("ship.json", round(os.path.getsize(path) / 1e6, 2), "MB")


def keep_records(b):
    """Keep rope paths and cloth attachments in the Blender scene so `check.py` can
    inspect them."""
    plain = lambda x: x.tolist() if isinstance(x, np.ndarray) else x
    data = dict(
        sails=[dict(object=s["object"], grid=s["grid"], held=s["held"], edges=s["edges"]) for s in b.sails],
        flags=[dict(object=s["object"], grid=s["grid"], held=s["held"], edges=s["edges"]) for s in b.flags],
        ropes=[dict(object=r["object"], start=r["start"], end=r["end"], via=r["via"], points=plain(r["points"])) for r in b.ropes])
    bpy.context.scene["ship_records"] = json.dumps(data)


# -- baked shading and glTF -------------------------------------------------------------------

STILL = ("Hull", "Masts")  # Bake shadows onto these fixed groups.


def shade(b, reach=2.6, samples=48):
    """Store soft shadows in the vertex colours of fixed parts. Set `reach` in metres
    to control how far nearby surfaces can cast shade."""
    scene = bpy.context.scene
    still = [o for o in bpy.data.objects if o.type == "MESH" and o.parent and o.parent.name in STILL]
    hidden = [o for o in bpy.data.objects if o.type == "MESH" and o not in still and o.parent.name != "Guns"]
    for o in hidden:
        o.hide_render = True

    # Use the CPU to calculate the shade at each vertex.
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples = "CPU", samples
    scene.render.threads_mode, scene.render.threads = "FIXED", 4
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.light_settings.distance = reach
    scene.render.bake.target = "VERTEX_COLORS"
    bpy.ops.object.select_all(action="DESELECT")
    for o in still:
        o.select_set(True)
    bpy.context.view_layer.objects.active = still[0]
    bpy.ops.object.bake(type="AO")

    # Retain some light even in the deepest recesses.
    for o in still:
        data = o.data.color_attributes["shade"].data
        c = np.empty(4 * len(data), np.float32)
        data.foreach_get("color", c)
        c = c.reshape(-1, 4)
        open_sky = np.clip(c[:, :1], 0, 1)
        c[:, :3] = .30 + .70 * open_sky ** .85
        c[:, 3] = 1
        data.foreach_set("color", c.ravel())
        o.data.update()
    for o in hidden:
        o.hide_render = False


def write_glb(b, path):
    """Write a binary glTF file with an `as_cut` morph target that lays each sail and
    flag flat."""
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", export_yup=True, export_apply=False, export_animations=False, export_morph=True, export_morph_normal=False,
        export_tangents=False, export_extras=False, export_cameras=False, export_lights=False, export_image_format="JPEG", export_jpeg_quality=86,
        export_vertex_color="MATERIAL")
    print("gale.glb", round(os.path.getsize(path) / 1e6, 1), "MB")


# -- counting ----------------------------------------------------------------------------

def report(b):
    """Report triangles drawn by group and the storage cost in triangles when
    repeated parts share a mesh."""
    total, stored = {}, set()
    unique = 0
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            t = sum(len(p.vertices) - 2 for p in ob.data.polygons)
            k = ob.parent.name if ob.parent else "-"
            total[k] = total.get(k, 0) + t
            if ob.data.name not in stored:
                stored.add(ob.data.name)
                unique += t
    print("triangles drawn", sum(total.values()), "stored", unique, total)
    print("sails", len(b.sails), "flags", len(b.flags), "ropes", len(b.ropes), "cannons", len(b.cannons), "hinges", len(b.hinges), "fittings", b.fittings,
          "objects", len(bpy.data.objects))
