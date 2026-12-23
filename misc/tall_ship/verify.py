"""Compare the meshes in `gale.glb` with the simulation data in `ship.json` and
check the file size and triangle count.

With NumPy installed, run `python3 verify.py`.
In Blender, run `blender --background --python verify.py`."""

import json
import os
import struct
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
failures = []


def check(ok, what):
    print("ok  " if ok else "FAIL", what)
    if not ok:
        failures.append(what)


def load(path):
    with open(path, "rb") as f:
        raw = f.read()
    size = struct.unpack("<I", raw[12:16])[0]
    return json.loads(raw[20:20 + size]), raw[28 + size:]


def array(g, blob, i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    assert "sparse" not in a and v.get("byteStride") in (None, np.dtype(KINDS[a["componentType"]]).itemsize * WIDTH[a["type"]])
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(blob, KINDS[a["componentType"]], a["count"] * WIDTH[a["type"]], start).reshape(a["count"], -1)


def matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    m = np.eye(4)
    x, y, z, w = n.get("rotation", (0, 0, 0, 1))
    m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * n.get("scale", (1, 1, 1))
    m[:3, 3] = n.get("translation", (0, 0, 0))
    return m


def main():
    """Print the export checks and return 0 on success or 1 if any check fails."""
    path = os.path.join(HERE, "gale.glb")
    g, blob = load(path)
    with open(os.path.join(HERE, "ship.json")) as f:
        ship = json.load(f)

    # Include parent transforms when locating parts on the ship.
    world, names = {}, {}

    def walk(i, parent):
        m = parent @ matrix(g["nodes"][i])
        world[i] = m
        names[g["nodes"][i]["name"]] = i
        for c in g["nodes"][i].get("children", []):
            walk(c, m)

    for i in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(i, np.eye(4))
    at = lambda name, p: (world[names[name]] @ np.append(p, 1.0))[:3]

    def corners(name):
        mesh = g["meshes"][g["nodes"][names[name]]["mesh"]]
        return np.vstack([array(g, blob, p["attributes"]["POSITION"]) for p in mesh["primitives"]]), mesh

    # Count shared meshes once for storage and once per copy for drawing.
    drawn, stored = 0, 0
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    per_mesh = [sum(g["accessors"][p["indices"]]["count"] // 3 for p in m["primitives"]) for m in g["meshes"]]
    uses = Counter(n["mesh"] for n in g["nodes"] if "mesh" in n)
    stored, drawn = sum(per_mesh), sum(per_mesh[m] * k for m, k in uses.items())
    calls = sum(len(g["meshes"][m]["primitives"]) * k for m, k in uses.items())
    for name, i in names.items():
        if "mesh" in g["nodes"][i]:
            v, _ = corners(name)
            v = v @ world[i][:3, :3].T + world[i][:3, 3]
            lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    size = os.path.getsize(path) / 1e6
    print(f"{size:.1f} MB, {drawn} triangles drawn, {stored} stored, {len(g['nodes'])} nodes, {calls} draw calls without instancing")
    print("extent x", lo[0].round(2), hi[0].round(2), " y", lo[1].round(2), hi[1].round(2), " z", lo[2].round(2), hi[2].round(2))
    print("extensions:", g.get("extensionsUsed", []), "required:", g.get("extensionsRequired", []))
    check(size < 40, "file is under 40 MB")
    check(drawn <= 305000, "about 300,000 triangles")
    check(not g.get("extensionsRequired"), "needs no glTF extensions")
    check(hi[2] > -lo[2] and at("Figurehead", (0, 0, 0))[2] >= 0, "bow points towards +Z")
    check(abs(lo[1] + ship["hull"]["draught"]) < .15, "keel is at the stated draught below the waterline")
    check(len(names) == len(g["nodes"]), "every node name is unique")
    for m in g["materials"]:
        if m["name"] not in ("glass", "lantern_glass", "dark"):
            pbr = m["pbrMetallicRoughness"]
            check("baseColorTexture" in pbr and "normalTexture" in m, f"material {m['name']} has its textures") if "baseColorTexture" not in pbr or "normalTexture" not in m else None

    # Check that each cloth grid fits the simulation limit and keeps its vertex order
    # and flat pattern.
    worst, worst_flat = 0, 0
    for s in ship["sails"] + ship["flags"]:
        v, mesh = corners(s["object"])
        n, m = s["grid"]
        if len(v) != n * m or n * m > 512:
            check(False, f"{s['object']} has {len(v)} points for a grid of {n} x {m}")
            continue
        p = v @ world[names[s["object"]]][:3, :3].T + world[names[s["object"]]][:3, 3]
        worst = max(worst, np.abs(p - np.array(s["points"])).max())
        flat = v + array(g, blob, mesh["primitives"][0]["targets"][0]["POSITION"])
        flat = flat.reshape(n, m, 3)
        cut = np.array(s["as_cut"]).reshape(n, m, 2)
        for a, b in ((flat[1:] - flat[:-1], cut[1:] - cut[:-1]), (flat[:, 1:] - flat[:, :-1], cut[:, 1:] - cut[:, :-1])):
            worst_flat = max(worst_flat, np.abs(np.linalg.norm(a, axis=-1) - np.linalg.norm(b, axis=-1)).max())
        # Compare neighbouring points in both grid directions to measure how much the
        # wind stretches the cloth.
        blown = np.array(s["points"]).reshape(n, m, 3)
        stretch = np.concatenate([(np.linalg.norm(np.diff(blown, axis=k), axis=-1) / np.linalg.norm(np.diff(cut, axis=k), axis=-1)).ravel() for k in (0, 1)])
        if stretch.max() > 1.05 or stretch.min() < .90:
            check(False, f"{s['object']} is stretched between {stretch.min():.2f} and {stretch.max():.2f}")

        # Compare the stated area with the area enclosed by the outline.
        x, y = np.concatenate([cut[:-1, 0], cut[-1, :-1], cut[:0:-1, -1], cut[0, :0:-1]]).T
        outline = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
        if abs(s["area"] - outline) > .02:
            check(False, f"{s['object']} has {outline:.2f} square metres of cloth, not {s['area']:.2f}")
    check(worst < 2e-3, f"sail and flag points match the JSON in order (worst {worst * 1000:.2f} mm)")
    check(worst_flat < 2e-3, f"morph targets have the shape as cut (worst {worst_flat * 1000:.2f} mm)")

    # Look up the parts named in the simulation and check rope ends and hinge pivots in
    # ship coordinates.
    wanted = [r["object"] for k in ("sails", "flags", "ropes", "ratlines", "hinges", "cannons", "lanterns") for r in ship[k]]
    wanted += [e["object"] for r in ship["ropes"] for e in (r["start"], r["end"])] + [v["object"] for r in ship["ropes"] for v in r["via"]]
    wanted += [c["object"] for s in ship["sails"] + ship["flags"] for c in list(s["corners"].values()) + list(s["edges"].values()) if c["object"]]
    missing = sorted(set(wanted) - set(names))
    check(not missing, f"all {len(set(wanted))} parts named in the JSON are in the file {missing[:5]}")
    gap = max(np.abs(at(e["object"], e["local_position"]) - e["position"]).max() for r in ship["ropes"] for e in (r["start"], r["end"]))
    check(gap < 2e-3, f"rope ends agree in local and world coordinates (worst {gap * 1000:.2f} mm)")
    check(all(np.allclose(at(h["object"], (0, 0, 0)), h["pivot"], atol=2e-3) for h in ship["hinges"]), "hinged parts have their pivot at the hinge")
    check(all(abs(np.linalg.norm(h["axis"]) - 1) < 1e-3 for h in ship["hinges"]), "hinge axes have unit length")

    # Check that the muzzle lies on the line of fire at the far end of the barrel.
    off = 0
    for c in ship["cannons"]:
        v, _ = corners(c["object"])
        i = names[c["object"]]
        v = v @ world[i][:3, :3].T + world[i][:3, 3]
        d = np.array(c["direction"])
        off = max(off, abs((v @ d).max() - np.array(c["muzzle"]) @ d), np.linalg.norm(np.cross(np.array(c["muzzle"]) - c["trunnions"], d)))
    check(off < .03, f"muzzles match the barrels (worst {off * 1000:.0f} mm)")

    # Check for open seams and compare the water displaced by the two hulls.
    h = ship["buoyancy_hull"]
    v = np.array(h["vertices"])
    edges = Counter((f[i], f[(i + 1) % len(f)]) for f in h["faces"] for i in range(len(f)))
    check(all(edges[b, a] == k == 1 for (a, b), k in edges.items()), "buoyancy hull is closed")
    volume = 0
    for f in h["faces"]:
        p = v[f] * [1, 1, 1]
        p[:, 1] = np.minimum(p[:, 1], 0)
        for i in range(1, len(f) - 1):
            volume += p[0] @ np.cross(p[i], p[i + 1]) / 6
    stated = ship["hull"]["displaced_volume"]
    check(abs(volume / stated - 1) < .05, f"it displaces {volume:.0f} cubic metres, the fine hull {stated:.0f}")
    longest = {n: round(float(np.linalg.norm(np.diff(np.array(s["as_cut"]).reshape(*s["grid"], 2), axis=0), axis=-1).max()), 2)
               for s in ship["sails"] for n in [s["object"]]}
    print("widest grid cells:", dict(sorted(longest.items(), key=lambda q: -q[1])[:3]))
    check(.8 < ship["hull"]["metacentric_height"] < 3, f"the ship floats upright: metacentric height {ship['hull']['metacentric_height']} m")
    print({k: len(ship[k]) for k in ("sails", "flags", "ropes", "ratlines", "hinges", "cannons", "lanterns")})
    print(json.dumps(ship["hull"]))
    print("FAILED" if failures else "all checks passed", failures)
    return 1 if failures else 0


sys.exit(main())
