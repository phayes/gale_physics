"""Inspect the saved Blender scene for intersecting sails, flags and ropes, missing
rope attachments and loose ends.

    blender --background build/gale.blend --python check.py

Each report gives the parts involved and the location in metres forward, to port
and above the waterline."""

import json
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

NEAR = .55   # Ignore rope crossings within this many metres of a tie or guide.
GAP = .16   # Maximum gap in metres from a rope end to its named part.


def tree(ob):
    """Index the mesh faces in world coordinates for distance and overlap checks."""
    m = ob.matrix_world
    v = [m @ p.co for p in ob.data.vertices]
    return BVHTree.FromPolygons(v, [tuple(p.vertices) for p in ob.data.polygons])


def main():
    """Check the open scene against its saved attachment records and print the problem count."""
    data = json.loads(bpy.context.scene["ship_records"])
    obs = bpy.data.objects
    place = lambda p: Vector((p[1], -p[0], p[2]))
    trees = {o.name: tree(o) for o in obs if o.type == "MESH" and not o.name.startswith(("Rope_", "Ratlines_", "Coil", "Block", "Carriage"))}
    solids = [n for n in trees if n.startswith(("Mast", "Yard", "Top", "Cross", "Bow", "Jib", "Gaff", "Boom", "Hull", "Deck", "Stern", "Chan", "Cat",
                                                "Boat", "Fig", "Lantern", "Anchor", "Dolphin", "Gun"))]
    cloth = [s["object"] for s in data["sails"] + data["flags"]]
    edged = {s["object"]: [e["object"] for e in s["edges"].values()] for s in data["sails"] + data["flags"]}
    problems = 0

    def report(kind, a, c, where, count=1):
        nonlocal problems
        problems += 1
        print(f"{kind:14s} {a:38s} {c:32s} at f={-where.y:6.1f} p={where.x:5.1f} z={where.z:5.1f}  x{count}")

    # Ignore overlaps near tied points when checking cloth against the ship and other
    # cloth.
    for s in data["sails"] + data["flags"]:
        ob = obs[s["object"]]
        held = [ob.matrix_world @ ob.data.vertices[i * s["grid"][1] + j].co for i, j in s["held"]]
        for other in solids + [c for c in cloth if c > s["object"]]:
            hits = trees[s["object"]].overlap(trees[other])
            far = []
            for a, _ in hits:
                c = ob.matrix_world @ ob.data.polygons[a].center
                if min((c - h).length for h in held) > NEAR * 1.6:
                    far.append(c)
            if far:
                report("canvas", s["object"], other, sum(far, Vector()) / len(far), len(far))

    for r in data["ropes"]:
        pts = [place(p) for p in r["points"]]
        joints = [pts[0], pts[-1]] + [pts[v["point"]] for v in r["via"]]

        # Measure each end's distance to the surface of its named part.
        for end, p in (("start", pts[0]), ("end", pts[-1])):
            name = r[end]
            if name not in obs:
                report("no such part", r["object"], str(name), p)
                continue
            t = trees.get(name) or tree(obs[name])
            d = t.find_nearest(p)[3]
            if d > GAP:
                report(f"gap {d:.2f} m", r["object"], name, p)

        # Check each span for crossings, skipping the stay that a sail's edge is laced to.
        for a, c in zip(pts[:-1], pts[1:]):
            run = c - a
            for other in cloth + solids:
                if other in cloth and r["object"] in edged[other]:
                    continue
                # Step past each allowed crossing near a joint to look for later ones.
                start, step = 0.0, 1e-3
                while start < run.length:
                    hit = trees[other].ray_cast(a + run.normalized() * start, run.normalized(), run.length - start)
                    if not hit[0]:
                        break
                    if min((hit[0] - j).length for j in joints) > NEAR:
                        report("rope", r["object"], other, hit[0])
                        break
                    start += hit[3] + step
    print("problems:", problems)


main()
