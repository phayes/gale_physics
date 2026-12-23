"""Build the tall ship demo assets in `demo/ship/`.

    python3 misc/tall_ship/pack_demo.py [FOLDER] [--no-textures]

Install NumPy and Pillow first. Put `gale.glb` and `ship.json` in FOLDER or
beside this script. The script writes the GPU buffers to `ship.bin.gz` and
their layout and drawing information to `ship.json`. Use `--no-textures`
to leave existing WebP images untouched.

Measure positions in metres from the ship's centre of mass. +X points to
port (left when facing the bow), +Y up and +Z towards the bow. Parts attached
to a spar use that spar's axes and centre of mass.
"""

import gzip
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "demo" / "ship"

# Match the body IDs in `ship_state.wesl`. IDs from `CLOTH` up to but excluding `HULL_MIRRORED`
# identify cloth points.
HULL = 0xFFFFFFFF
HULL_MIRRORED = 0xFFFFFFFE
CLOTH = 0x10000
RUDDER, WHEEL = 26, 27
CLOTH_POINTS = 512
SAILS, SHEETS = 20, 24
MOST_ROPES, PASSES = 128, 32

# Match `rod_words` in `ship_sails.wesl`.
MOST_RODS = 8 * 32

PINE_DENSITY = 600.0
# Set resistance to spinning around a spar's length as a fraction of its resistance to turning
# end over end.
LEAST_ROLL = 0.03
PINE_STIFFNESS = 1e10
PINE_BREAKING_STRETCH = 0.007
# Multiply mast or yard strength in N/m² by radius squared to get the force that tears a
# damaged joint free. For the torque limit, multiply the twist coefficient by radius squared
# and yard length, then add `LEAST_TWIST`.
MAST_STRENGTH = 1.5e7
YARD_STRENGTH = 5e6
YARD_TWIST_STRENGTH = 2e5
# Base torque limit in N m for a yard joint.
LEAST_TWIST = 8e3
# Force in newtons that tears a sail free at one attachment.
SAIL_STRENGTH = 4.5e4
# Rope stiffness in N/m². Stays support the masts and stretch less than ropes that run through
# pulleys.
ROPE_STIFFNESS = 6e8
STAY_STIFFNESS = 1.5e9
# Yard angles in radians. The first is the trim control's limit. The second is the
# reference angle used in `ship_float.wesl` to scale each yard's turn.
WIDEST_TRIM, MODELLED_TRIM = 0.663, 0.5585

MASTS = [f"Mast_{mast}_{part}" for mast in ("Fore", "Main", "Mizzen") for part in ("Lower", "Topmast", "Topgallant")]
YARDS = [
    "Yard_Fore_Course", "Yard_Fore_Topsail", "Yard_Fore_Topgallant", "Yard_Fore_Royal",
    "Yard_Main_Course", "Yard_Main_Topsail", "Yard_Main_Topgallant", "Yard_Main_Royal",
    "Yard_Mizzen_Crossjack", "Yard_Mizzen_Topsail", "Yard_Mizzen_Topgallant", "Yard_Mizzen_Royal",
]
BODIES = MASTS + ["Bowsprit", "Jibboom"] + YARDS + ["Yard_Spritsail", "Gaff_Spanker", "Boom_Spanker"]
BODY = {name: i for i, name in enumerate(BODIES)}
assert len(BODIES) == RUDDER

# Sail and flag types in the order used by `ship_state.wesl` to decide how each folds.
KINDS = ["flag", "square", "triangular", "gaff"]

# Height in metres where the deck supports each lower mast, before shifting the origin to the
# centre of mass.
PARTNERS = {"Fore": 8.0, "Main": 7.0, "Mizzen": 9.0}


# ---- glTF ----

class Model:
    def __init__(self, path):
        data = path.read_bytes()
        size = struct.unpack("<I", data[12:16])[0]
        self.json = json.loads(data[20:20 + size])
        self.binary = data[28 + size:]
        self.nodes = {node["name"]: node for node in self.json["nodes"] if "mesh" in node}
        self.materials = [material["name"] for material in self.json["materials"]]

    def view(self, index):
        view = self.json["bufferViews"][index]
        start = view.get("byteOffset", 0)
        return self.binary[start:start + view["byteLength"]]

    def array(self, index):
        accessor = self.json["accessors"][index]
        kind = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[accessor["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
        start = accessor.get("byteOffset", 0)
        array = np.frombuffer(self.view(accessor["bufferView"]), kind, accessor["count"] * width, start)
        return array.reshape(-1, width)

    def image(self, texture):
        source = self.json["images"][self.json["textures"][texture["index"]]["source"]]
        return Image.open(io.BytesIO(self.view(source["bufferView"]))).convert("RGB")

    def matrix(self, name):
        """Return the node's combined rotation and scale matrix and its translation."""
        node = self.nodes[name]
        turn = rotation(node.get("rotation", [0, 0, 0, 1])) * np.array(node.get("scale", [1, 1, 1]))
        return turn, np.array(node.get("translation", [0, 0, 0]), float)

    def parts(self, mesh):
        """Yield positions, normals, texture coordinates, shade, triangles and material."""
        for part in self.json["meshes"][mesh]["primitives"]:
            read = {name: self.array(index) for name, index in part["attributes"].items()}
            shade = read["COLOR_0"][:, 0].astype(float) if "COLOR_0" in read else np.ones(len(read["POSITION"]))
            if shade.max() > 1.0:
                shade = shade / 255.0
            yield (
                read["POSITION"].astype(float), read["NORMAL"].astype(float), read["TEXCOORD_0"].astype(float),
                shade, self.array(part["indices"]).reshape(-1, 3).astype(np.uint32), self.materials[part["material"]],
            )


def rotation(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quaternion(m):
    """Return the quaternion of a rotation matrix, as x, y, z, w."""
    w = 0.5 * np.sqrt(max(1 + m[0, 0] + m[1, 1] + m[2, 2], 0))
    if w > 1e-3:
        return np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], 4 * w * w]) / (4 * w)
    raise ValueError("half-turns are not needed here")


# ---- Spars ----

class Spar:
    """A rigid pole such as a mast section or yard.

    The columns of `axes` give the local directions in ship coordinates.
    A yard runs along local x, a mast along y and other spars along z.
    """

    def __init__(self, model, name, origin):
        turn, place = model.matrix(name)
        solids = [(p @ turn.T + place - origin, t) for p, _, _, _, t, _ in model.parts(model.nodes[name]["mesh"])]
        points = np.concatenate([p for p, _ in solids])
        near = points.mean(0)
        corners = np.concatenate([p[t] for p, t in solids]) - near

        # Treat each mesh triangle and the origin as a tetrahedron. Sum their contributions to
        # the spar's mass, centre of mass and resistance to rotation.
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
        volume = volumes.sum()
        self.mass = PINE_DENSITY * volume
        self.centre = (volumes[:, None] * (a + b + c)).sum(0) / 4 / volume
        total = a + b + c
        moments = sum(np.einsum("i,ij,ik->jk", volumes, p, p) for p in (a, b, c, total)) / 20
        spread = PINE_DENSITY * (moments - volume * np.outer(self.centre, self.centre))
        self.centre += near

        # Find the longest axis from the spread of the vertices. Keep mast axes aligned with
        # the ship and project each yard's long axis onto the horizontal plane.
        _, vectors = np.linalg.eigh(spread)
        along = vectors[:, 2]
        if name.startswith("Mast"):
            self.axes = np.eye(3)
        elif name.startswith("Yard"):
            along = np.array([along[0], 0, along[2]]) * np.sign(along[0])
            along /= np.linalg.norm(along)
            self.axes = np.column_stack([along, [0, 1, 0], np.cross(along, [0, 1, 0])])
        else:
            side = np.cross([0, 1, 0], along)
            side /= np.linalg.norm(side)
            if along[2] < 0:
                along, side = -along, -side
            self.axes = np.column_stack([side, np.cross(along, side), along])
        self.rest = quaternion(self.axes)
        self.points = points
        self.length = np.ptp((points - self.centre) @ along)
        self.radius = np.sqrt(volume / (np.pi * self.length))

        # Ropes pulling off-centre can spin a broken spar too fast for the simulation. Allow
        # for the mass of surrounding fittings by increasing its resistance to rolling.
        own = self.axes.T @ spread @ self.axes
        self.inertia = np.trace(own) - np.diag(own)
        self.inertia[self.inertia.argmin()] = LEAST_ROLL * self.inertia.max()

    def own(self, point):
        return (np.asarray(point, float) - self.centre) @ self.axes


# ---- Attachments ----

def add_backstays(ropes):
    """Add the missing ropes that brace the upper masts against the wind.

    These backstays run from the sides of the ship to the upper masts.
    """
    named = {rope["object"]: rope for rope in ropes}
    for mast, last, part_names in (("Fore", 1, ("Topgallant", "Royal")), ("Main", 3, ("Royal",)), ("Mizzen", 2, ("Topgallant", "Royal"))):
        for side, sign in (("Port", 1), ("Starboard", -1)):
            foot = np.array(named[f"Rope_Backstay_{mast}_{side}_{last}"]["points"][0])
            for number, part in enumerate(part_names, 1):
                stay = named[f"Rope_{mast}_{part}_Stay"]
                top = np.array(stay["points"][0]) + [0.08 * sign, 0.3, -0.3]
                line = [(foot + [0, 0, -0.7 * number]).tolist(), top.tolist()]
                ropes.append({
                    "object": f"Rope_Backstay_{mast}_{side}_{last + number}",
                    "kind": "standing",
                    "radius": 0.018 if part == "Topgallant" else 0.014,
                    "length": float(np.linalg.norm(top - line[0])),
                    "start": {"object": "Hull_Planking", "position": line[0]},
                    "end": {"object": f"Mast_{mast}_Topgallant", "position": line[1]},
                    "via": [],
                    "points": line,
                })

class Ship:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.origin = np.array(data["hull"]["centre_of_mass"])
        self.spars = [Spar(model, name, self.origin) for name in BODIES]
        self.sheets = data["sails"] + data["flags"]
        assert len(data["sails"]) == SAILS and len(self.sheets) == SHEETS
        assert all(columns * rows <= CLOTH_POINTS for columns, rows in (sheet["grid"] for sheet in self.sheets))
        self.sheet_index = {sheet["object"]: i for i, sheet in enumerate(self.sheets)}
        self.sheet_points = [self.reorder(sheet, sheet["points"]) for sheet in self.sheets]
        add_backstays(data["ropes"])
        self.ropes = {rope["object"]: rope for rope in data["ropes"]}
        # `pack_tethers` maps rope names to buffer indices for mast support and sail
        # collisions.
        self.tethers, self.solid_ropes = {}, {}
        # Map each held cloth point's body ID to the pin that secures it.
        self.pins = {}
        self.deadeye_bodies = {}
        for rope in data["ropes"]:
            if rope["start"]["object"].startswith("Deadeyes"):
                aloft = "Topmast_Shroud" in rope["object"]
                self.deadeye_bodies[rope["start"]["object"]] = (
                    BODY["Mast_" + rope["object"].split("_")[3] + "_Lower"] if aloft else HULL
                )

    def reorder(self, sheet, points):
        """Return points in row order. Measure 3D positions from the ship's centre of mass."""
        columns, rows = sheet["grid"]
        points = np.array(points, float).reshape(columns, rows, -1).transpose(1, 0, 2).reshape(columns * rows, -1)
        return points - self.origin if points.shape[1] == 3 else points

    def body_of(self, name, point):
        """Return the body that carries an object, or the hull."""
        if name in BODY:
            return BODY[name]
        kind, _, rest = name.partition("_")
        if kind == "Top":
            return BODY[f"Mast_{rest}_Lower"]
        if kind == "Crosstrees":
            return BODY[f"Mast_{rest}_Topmast"]
        if name == "Dolphin_Striker":
            return BODY["Bowsprit"]
        if name in self.deadeye_bodies:
            return self.deadeye_bodies[name]
        if name in self.ropes:
            rope = self.ropes[name]
            ends = [rope["start"], rope["end"]]
            near = min(ends, key=lambda end: np.linalg.norm(np.array(end["position"]) - self.origin - point))
            return self.body_of(near["object"], point)
        return HULL

    def mount(self, name, point):
        """Return the local offset and ID of the body or cloth point carrying this attachment."""
        if name in self.sheet_index:
            sheet = self.sheet_index[name]
            gaps = np.linalg.norm(self.sheet_points[sheet] - point, axis=1)
            nearest = int(gaps.argmin())
            return point - self.sheet_points[sheet][nearest], CLOTH + CLOTH_POINTS * sheet + nearest
        return self.on_body(self.body_of(name, point), point)

    def on_body(self, body, point):
        return (self.spars[body].own(point) if body < CLOTH else np.asarray(point, float)), body


def order_passes(held):
    """Use each moving body at most once per pass, as in `examples/build_rigging.rs`."""
    held = [frozenset(body for body in bodies if body < CLOTH) for bodies in held]
    uses = {body: sum(body in bodies for bodies in held) for body in range(len(BODIES))}
    order = sorted(range(len(held)), key=lambda i: -max((uses[body] for body in held[i]), default=0))
    passes = []
    for i in order:
        free = next((p for p in passes if not p[0] & held[i]), None)
        if free is None:
            free = [set(), []]
            passes.append(free)
        free[0] |= held[i]
        free[1].append(i)
    return [members for _, members in passes]


# ---- Buffers ----

class Pack:
    def __init__(self):
        self.sections, self.data = {}, bytearray()

    def add(self, name, data, stride):
        """Append a buffer whose elements take `stride` bytes."""
        data = bytes(data)
        assert len(data) % stride == 0, name
        self.sections[name] = {"offset": len(self.data), "size": len(data), "count": len(data) // stride}
        self.data += data + bytes(-len(data) % 4)


def point_words(point, last):
    """Pack a vector and an integer into 16 bytes."""
    return struct.pack("<3fI", *point, last)


def canvas_on(ship, body):
    """Count the full mass in kg of each sail or flag attached to this spar, even if shared."""
    total = 0.0
    for index, sheet in enumerate(ship.sheets):
        columns, _ = sheet["grid"]
        mounts = [
            unpack for i, j in sheet["held_points"]
            for unpack in struct.unpack("<12xI12xI", pack_pin(ship, sheet, i + columns * j, ship.sheet_points[index][i + columns * j])[:32])
        ]
        if body in mounts:
            grid = ship.sheet_points[index].reshape(*reversed(sheet["grid"]), 3)
            across, up = grid[:-1, 1:] - grid[:-1, :-1], grid[1:, :-1] - grid[:-1, :-1]
            total += sheet_weight(sheet) * np.linalg.norm(np.cross(across, up), axis=2).sum()
    return total


def sheet_weight(sheet):
    """Return fabric mass in kg/m². Flags use lighter cloth than sails."""
    return 0.25 if sheet["kind"] == "flag" else 0.8


def pack_bodies(pack, ship, joints):
    out = bytearray()
    for name, spar in zip(BODIES, ship.spars):
        # Match the movement types in `Body` in `ship_state.wesl`. The yard below the bowsprit
        # keeps the default type 0.
        kind, modelled = 0, 0.0
        snap = LEAST_TWIST + YARD_TWIST_STRENGTH * spar.length * spar.radius**2
        tear = YARD_STRENGTH * spar.radius**2
        if name not in YARDS:
            # Allow more torque for fittings that also keep the spar level.
            snap *= 4
        if name in YARDS:
            kind = 1 if "Fore" in name else 2
            modelled = np.arctan2(-spar.axes[2, 0], spar.axes[0, 0])
        elif name in ("Gaff_Spanker", "Boom_Spanker"):
            kind = 3
            aft = -spar.axes[:, 2]
            modelled = np.arctan2(-aft[0], -aft[2])
        elif not name.startswith("Yard"):
            # Convert the wood's breaking strain to the bend angle at the joint, using the same
            # beam model as `join_spars`.
            kind = 5
            snap, tear = PINE_BREAKING_STRETCH * spar.length / (3 * spar.radius), MAST_STRENGTH * spar.radius**2
        out += 2 * (point_words(spar.centre, 0) + struct.pack("<4f", *spar.rest) + bytes(32))
        out += struct.pack("<4f", *(1 / spar.inertia), 1 / spar.mass)
        out += struct.pack("<I3f", kind, modelled, snap, tear)

        # Sails collide with a rod of the spar's length and average thickness.
        reach = (spar.points - spar.centre) @ spar.axes
        axis = np.ptp(reach, axis=0).argmax()
        for along, last in ((reach[:, axis].min(), spar.radius), (reach[:, axis].max(), 0.0)):
            end = np.zeros(3)
            end[axis] = along
            out += struct.pack("<4f", *end, last)
        below = next(a for a, b, *_ in joints if b == BODY[name])
        out += bytes(32) + struct.pack("<2fIf", 0.0, 0.0, below, canvas_on(ship, BODY[name]) / spar.mass)
        out += point_words(spar.centre, 0)

    # The rudder and wheel rotate for display without contributing mass.
    for name, axis in (("Rudder", [0.0, 0.9961, -0.0878]), ("Wheel", [0.0, 0.0, 1.0])):
        place = ship.model.matrix(name)[1] - ship.origin
        out += 2 * (point_words(place, 0) + struct.pack("<4f", 0, 0, 0, 1) + bytes(32)) + bytes(16)
        out += struct.pack("<I3f", 4, 0.0, 0.0, 0.0) + bytes(16) + point_words(axis, 0) + bytes(32)
        out += struct.pack("<2f2I", 0.0, 0.0, HULL, 0) + point_words(place, 0)
    pack.add("bodies", out, 256)


def join_spars(ship):
    """Return each joint's two bodies, attachment position and flexibility in bending and twisting."""
    spars = ship.spars
    joints = []

    def join(a, b, point, bend, twist):
        joints.append((a, b, np.asarray(point, float), bend, twist))

    # Join overlapping mast sections at the midpoint of the overlap. Let each joint bend enough
    # to approximate a wooden beam loaded at its tip.
    def give(spar):
        return spar.length / (3 * PINE_STIFFNESS * np.pi * spar.radius**4 / 4)

    def overlap(lower, upper):
        along = spars[lower].centre - spars[upper].centre
        axis = np.argmax(abs(along))
        span = [spars[upper].points[:, axis], spars[lower].points[:, axis]]
        middle = 0.5 * (span[0].min() + span[1].max())
        share = (middle - spars[upper].centre[axis]) / along[axis]
        return spars[upper].centre + share * along

    for mast, height in PARTNERS.items():
        lower, topmast, topgallant = (BODY[f"Mast_{mast}_{part}"] for part in ("Lower", "Topmast", "Topgallant"))
        foot = spars[lower].centre.copy()
        foot[1] = height - ship.origin[1]
        join(HULL, lower, foot, give(spars[lower]), 1e-8)
        join(lower, topmast, overlap(lower, topmast), give(spars[topmast]), 1e-7)
        join(topmast, topgallant, overlap(topmast, topgallant), give(spars[topgallant]), 1e-6)
    bowsprit, jibboom = BODY["Bowsprit"], BODY["Jibboom"]
    root = spars[bowsprit].centre - 0.12 * spars[bowsprit].length * spars[bowsprit].axes[:, 2]
    join(HULL, bowsprit, root, give(spars[bowsprit]), 1e-8)
    join(bowsprit, jibboom, overlap(bowsprit, jibboom), give(spars[jibboom]), 1e-6)

    # Estimate how far a yard can turn as the ropes at its two ends stretch.
    hinges = {hinge["object"]: np.array(hinge["pivot"]) - ship.origin for hinge in ship.data["hinges"]}
    parts = {"Course": "Lower", "Crossjack": "Lower", "Topsail": "Topmast", "Topgallant": "Topgallant", "Royal": "Topgallant"}
    for name in YARDS:
        _, mast, part = name.split("_")
        brace = ship.ropes[f"Rope_Brace_{mast}_{part}_Port"]
        arm = 0.5 * spars[BODY[name]].length
        spring = 2 * ROPE_STIFFNESS * np.pi * brace["radius"] ** 2 / brace["length"]
        join(BODY[f"Mast_{mast}_{parts[part]}"], BODY[name], hinges[name], 1e-8, 1 / (spring * arm * arm))
    join(bowsprit, BODY["Yard_Spritsail"], hinges["Yard_Spritsail"], 1e-7, 1e-6)
    for name in ("Gaff_Spanker", "Boom_Spanker"):
        join(BODY["Mast_Mizzen_Lower"], BODY[name], hinges[name], 1e-7, 1e-6)
    return joints


def pack_joints(pack, ship, joints):
    spars = ship.spars
    out, passes = bytearray(), []
    first = 0
    for members in order_passes([(a, b) for a, b, *_ in joints]):
        passes.append((0, 0, first, len(members)))
        first += len(members)
        for a, b, point, bend, twist in (joints[i] for i in members):
            out += point_words(*ship.on_body(a, point)) + point_words(*ship.on_body(b, point))
            axes = np.eye(3) if a == HULL else spars[a].axes
            axis = axes.T @ [0.0, 1.0, 0.0]
            rest = quaternion(axes.T @ spars[b].axes)
            out += struct.pack("<4f", *axis, 1e-9) + struct.pack("<4f", *rest)
            out += struct.pack("<5f", 0.0, 0.0, 0.0, bend, twist) + bytes(12)
    pack.add("joints", out, 96)
    return passes


def path_length(points):
    return sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:]))


def longest_brace(ship, joints, yard, points):
    """Estimate the length in metres a brace needs for the yard to turn its full range.

    A brace is a rope that turns a yard, the pole that carries a square sail. List its
    attachments in `points` in ship coordinates, starting at the yard. Only the first
    point moves as the yard turns.
    """
    pivot = next(point for _, b, point, *_ in joints if b == yard)
    axes = ship.spars[yard].axes
    turned = np.arctan2(-axes[2, 0], axes[0, 0])
    widest = WIDEST_TRIM * abs(turned) / MODELLED_TRIM
    longest = 0.0
    for angle in np.linspace(-widest, widest, 33) - turned:
        across, along = np.cos(angle), np.sin(angle)
        turn = np.array([[across, 0, along], [0, 1, 0], [-along, 0, across]])
        longest = max(longest, path_length([pivot + turn @ (points[0] - pivot), *points[1:]]))
    return longest


def mast_ahead(name):
    """Return the index of the mast supported by a shroud or backstay.

    Shrouds support a mast from the sides and backstays from behind. Its square
    sails should stay in front of both. Count masts from zero at the front of
    the ship. Return `HULL` for other ropes.
    """
    if "Shroud" not in name and "Backstay" not in name:
        return HULL
    return next(i for i, mast in enumerate(("Fore", "Main", "Mizzen")) if f"_{mast}_" in name)


def pack_tethers(pack, ship, joints):
    """Pack the ropes that support the masts and the braces that turn the yards.

    Braces have enough slack for the yards to turn freely. If a yard breaks away and
    drifts far enough to pull a brace tight, the ship can tow it.

    Several parallel ropes can share the load as one simulated rope. Keep separate
    paths for the ropes that sails can touch.
    """
    ropes, shrouds, solid = [], {}, []
    for rope in ship.data["ropes"]:
        ends = [rope["start"]] + rope["via"] + [rope["end"]]
        points = [np.array(end["position"]) - ship.origin for end in ends]
        mounts = [ship.mount(end["object"], point) for end, point in zip(ends, points)]
        if "Brace" in rope["object"]:
            # Leave 5% extra slack so the masts can lean without pulling the brace tight.
            rest = 1.05 * longest_brace(ship, joints, mounts[0][1], points)
            ropes.append((mounts, rest, rope["radius"], [rope["object"]]))
            continue
        if rope["kind"] != "standing" or len({body for _, body in mounts}) < 2 or "Slings" in rope["object"]:
            continue
        if "Shroud" in rope["object"] or "Backstay" in rope["object"]:
            key = tuple(body for _, body in mounts) + (points[0][0] > 0,)
            shrouds.setdefault(key, []).append((points, rope["radius"], rope["object"]))
        else:
            ropes.append((mounts, 0.999 * path_length(points), rope["radius"], [rope["object"]]))

        # Keep separate collision shapes for individual ropes within reach of a sail, even when
        # several ropes share the load in the simulation.
        if len(mounts) == 2 and not any(word in rope["object"] for word in ("Bobstay", "Bowsprit", "Martingale", "Futtock")):
            solid.append((rope["object"], mounts))
    for (first, second, _), group in shrouds.items():
        half = (len(group) + 1) // 2
        for part in filter(None, (group[:half], group[half:])):
            middle = [np.mean([points[end] for points, *_ in part], axis=0) for end in (0, 1)]
            mounts = [ship.on_body(body, point) for body, point in zip((first, second), middle)]
            ropes.append((mounts, 0.999 * path_length(middle), np.sqrt(sum(radius**2 for _, radius, _ in part)), [name for *_, name in part]))

    out, passes = bytearray(), []
    first = 0
    for members in order_passes([[body for _, body in mounts] for mounts, *_ in ropes]):
        passes.append((first, len(members), 0, 0))
        for number, member in enumerate(members, first):
            mounts, rest, radius, names = ropes[member]
            ship.tethers.update((name, number) for name in names)
            for point, body in mounts + [(np.zeros(3), HULL)] * (5 - len(mounts)):
                out += point_words(point, body)
            out += struct.pack("<I2fI", len(mounts), rest, rest / (STAY_STIFFNESS * np.pi * radius**2), 0)
        first += len(members)
    assert first <= MOST_ROPES
    pack.add("tethers", out, 96)

    assert len(BODIES) + len(solid) <= MOST_RODS
    ship.solid_ropes = {name: number for number, (name, _) in enumerate(solid)}
    pack.add("solid_ropes", b"".join(
        point_words(*start) + point_words(*end) + struct.pack("<4I", ship.tethers[name], mast_ahead(name), 0, 0)
        for name, (start, end) in solid
    ), 48)
    return passes


def pack_sheets(pack, ship):
    """Pack sail and flag grids, initial point positions and attachments."""
    sheets, starts, pins = bytearray(), bytearray(), bytearray()
    pin_count = 0
    for index, sheet in enumerate(ship.sheets):
        columns, rows = sheet["grid"]
        points = ship.sheet_points[index]
        cut = ship.reorder(sheet, sheet["as_cut"])
        corners = [cut[0], cut[columns - 1], cut[(rows - 1) * columns], cut[-1]]
        bulge = np.zeros(2)
        if sheet["kind"] == "square":
            bulge = cut[(rows - 1) * columns + columns // 2] - 0.5 * (corners[2] + corners[3])
        origin = points.mean(0)

        held = sorted(i + columns * j for i, j in sheet["held_points"])
        first = pin_count
        pin_of = {point: first + number for number, point in enumerate(held)}
        ship.pins.update((CLOTH + CLOTH_POINTS * index + point, pin) for point, pin in pin_of.items())
        pin_count += len(held)
        for point in held:
            # Choose where each point gathers when the sail folds up to a yard, down to a
            # corner or in towards a mast.
            i, j = point % columns, point // columns
            gathered = {"square": i, "triangular": 0, "gaff": columns * j}.get(sheet["kind"], point)
            stay = HULL
            if sheet["kind"] == "triangular" and i == 0:
                stay = ship.tethers[sheet["edges"]["luff"]["object"]]
            pins += pack_pin(ship, sheet, point, points[point])
            pins += struct.pack("<2IfI", pin_of[gathered], index, SAIL_STRENGTH, stay) + bytes(4)
        for number in range(CLOTH_POINTS):
            place = points[number] - origin if number < len(points) else np.zeros(3)
            starts += point_words(place, pin_of.get(number, HULL)) + struct.pack("<3fI3fI", 0, 0, 0, HULL, 0, 0, 0, 0)

        weight, bend = sheet_weight(sheet), 3e-1 if sheet["kind"] == "flag" else 3e-2
        sheets += struct.pack("<8f", *np.concatenate(corners)) + struct.pack("<8f", 0, 0, *bulge, 0, 0, 0, 0)
        sheets += struct.pack("<3fI", *origin, columns)
        sheets += struct.pack("<3I2f2I", rows, first, len(held), weight, bend, cloth_layer(ship, sheet), KINDS.index(sheet["kind"]))
        grid = points.reshape(rows, columns, 3)
        spacing = np.mean([np.linalg.norm(np.diff(grid, axis=axis), axis=2).mean() for axis in (0, 1)])
        stay = ship.solid_ropes[sheet["edges"]["luff"]["object"]] if sheet["kind"] == "triangular" else HULL
        sheets += struct.pack("<fI", spacing, stay) + bytes(12)
    pack.add("sheets", sheets, 128)
    pack.add("cloth", starts, 48)
    pack.add("pins", pins, 64)


def pack_pin(ship, sheet, point, place):
    """Pack the attachments a cloth point follows and where it transfers its load."""
    columns, rows = sheet["grid"]
    i, j = point % columns, point // columns
    name, corners, edges = sheet["object"], sheet["corners"], sheet.get("edges", {})
    load = 0
    share = 0.0

    # Measure rope stretch in metres per newton along the full path to the deck. Points tied
    # directly to a yard have zero stretch.
    def stretch(rope_name, more=0.0):
        rope = ship.ropes[rope_name]
        return (rope["length"] + more) / (ROPE_STIFFNESS * np.pi * rope["radius"] ** 2)

    give = 0.0
    if sheet["kind"] == "square":
        yard = BODY[name.replace("Sail", "Yard")]
        if j == 0:
            ends = [ship.on_body(yard, place)] * 2
        else:
            # Attach lower corners to the yard below when present. On the lowest sail they move
            # with their own yard but pull on the hull.
            corner = corners["clew_port" if i == 0 else "clew_starboard"]["object"]
            load = int(corner not in BODY)
            give = stretch(name.replace("Sail", "Rope_Sheet") + ("_Port" if i == 0 else "_Starboard"))
            ends = [ship.on_body(BODY.get(corner, yard), place)] * 2
    elif sheet["kind"] == "triangular":
        if i == 0:
            stay = ship.ropes[edges["luff"]["object"]]
            high, low = (np.array(stay[end]["position"]) - ship.origin for end in ("start", "end"))
            line = low - high
            share = float(np.clip((place - high) @ line / (line @ line), 0, 1))
            ends = [
                ship.on_body(ship.body_of(stay[end]["object"], place), point)
                for end, point in (("start", high), ("end", low))
            ]

            # Model sideways deflection of the supporting rope under 30 kN of tension. Its top
            # attachment also allows for the length of the lifting rope down to the deck.
            give = rows * np.linalg.norm(line) / (8 * 3e4)
            if j == rows - 1:
                give = stretch(name.replace("Sail", "Rope_Halyard"), more=high[1] - 6.0)
            elif j == 0:
                give = 2e-5
        else:
            # Mirror the corner attachment when the sail moves across the ship.
            ends = [(place, HULL_MIRRORED)] * 2
            give = stretch(name.replace("Sail", "Rope_Sheet") + "_Starboard")
    elif sheet["kind"] == "gaff":
        body = "Boom_Spanker" if (i, j) == (columns - 1, 0) else "Gaff_Spanker" if j == rows - 1 else "Mast_Mizzen_Lower"
        ends = [ship.on_body(BODY[body], place)] * 2
        give = 3e-5
    elif name == "Flag_Ensign":
        # The edge of the flag lies along the rope from the gaff to the boom.
        rope = ship.ropes["Rope_Halyard_Ensign"]
        high, low = (np.array(rope[end]["position"]) - ship.origin for end in ("start", "end"))
        share = np.linalg.norm(place - high) / np.linalg.norm(low - high)
        ends = [ship.on_body(BODY["Gaff_Spanker"], high), ship.on_body(BODY["Boom_Spanker"], low)]
        give = 1e-3
    else:
        ends = [ship.on_body(BODY[corners["hoist_top"]["object"]], place)] * 2
        give = 1e-3
    return point_words(*ends[0]) + point_words(*ends[1]) + struct.pack("<fIf", share, load, give)


# ---- Ropes to draw ----

def pack_ropes(pack, ship):
    """Pack the points used to draw ropes as their attachments move."""
    points, segments = bytearray(), bytearray()
    count = 0

    def add(ends, share, deviation, tether, length, pin=HULL):
        nonlocal points, count
        points += point_words(*ends[0]) + point_words(*ends[1]) + struct.pack("<4f", *deviation, share)
        points += struct.pack("<2IfI", tether, pin, length, 0)
        count += 1

    def link(radius, colour):
        nonlocal segments
        segments += struct.pack("<2IfI", count - 2, count - 1, radius, colour)

    luffs = {sheet["edges"]["luff"]["object"]: i for i, sheet in enumerate(ship.sheets) if sheet["kind"] == "triangular"}
    for rope in ship.data["ropes"]:
        line = np.array(rope["points"], float) - ship.origin
        colour = int(rope["kind"] == "standing")
        tether = ship.tethers.get(rope["object"], HULL)

        # A stay bends with the sail that slides on it. Follow the sail's edge from the top down.
        if rope["object"] in luffs:
            index = luffs[rope["object"]]
            columns, rows = ship.sheets[index]["grid"]
            ends = [ship.mount(rope[end]["object"], line[i]) for end, i in (("start", 0), ("end", -1))]
            edge = [(np.zeros(3), CLOTH + CLOTH_POINTS * index + columns * row) for row in reversed(range(rows))]
            for number, held in enumerate([ends[0], *edge, ends[1]]):
                # Where the sail tears off, `place_ropes` puts the point back on the rope's own line.
                pin = ship.pins.get(held[1], HULL)
                add([held, held], float(number > len(edge)), np.zeros(3), tether, path_length(line), pin)
                if number:
                    link(rope["radius"], colour)
            continue

        fixed = [(0, rope["start"])] + [(via["point"], via) for via in rope["via"]] + [(len(line) - 1, rope["end"])]
        for (first, start), (last, end) in zip(fixed, fixed[1:]):
            span = line[first:last + 1]
            if len(span) == 2:
                # Leave enough points for two loose ends after the rope parts.
                span = np.linspace(span[0], span[1], 4)
            ends =[ship.mount(start["object"], span[0]), ship.mount(end["object"], span[-1])]
            if "Sheet" in rope["object"] and rope["object"].endswith("Staysail_Starboard") or "Jib_Starboard" in rope["object"]:
                ends = [(point, HULL_MIRRORED if body == HULL else body) for point, body in ends]

            # If this span starts at a sail corner, use its pin to tell when the
            # corner tears free.
            pin = HULL
            if any(word in rope["object"] for word in ("Sheet", "Tack", "Halyard", "Outhaul")):
                pin = ship.pins.get(ends[0][1], HULL)
            travelled = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(span, axis=0), axis=1))])
            for number, (point, share) in enumerate(zip(span, travelled / travelled[-1])):
                deviation = point - (span[0] + share * (span[-1] - span[0]))
                # Draw the ropes used to gather a sail along the cloth surface.
                if "Buntline" in rope["object"] and point[1] < span[-1][1] - 0.4:
                    on_sail = ship.mount(start["object"], point)
                    add([on_sail, on_sail], 0.0, np.zeros(3), tether, travelled[-1])
                else:
                    add(ends, share, deviation, tether, travelled[-1], pin)
                if number:
                    link(rope["radius"], colour)

    # Attach each ladder rung to the side ropes so it moves with them as the mast bends.
    for ladder in ship.data["ratlines"]:
        _, mast, part, side = ladder["object"].split("_")
        tether = ship.tethers[f"Rope_{'Topmast_' if part == 'Topmast' else ''}Shroud_{mast}_{side}_1"]
        upper = BODY[f"Mast_{mast}_{part}"]
        lower = HULL if part == "Lower" else BODY[f"Mast_{mast}_Lower"]
        lines = [np.array(line, float) - ship.origin for line in ladder["lines"]]
        low, high = lines[0][:, 1].min(), lines[-1][:, 1].max()
        for line in lines:
            for number, point in enumerate(line):
                share = float(np.clip((point[1] - low) / (high - low), 0, 1))
                add([ship.on_body(lower, point), ship.on_body(upper, point)], share, np.zeros(3), tether, high - low)
                if number:
                    link(ladder["radius"], 1)
    pack.add("rope_points", points, 64)
    pack.add("rope_segments", segments, 16)


# ---- Hull ----

def hull_widths(ship):
    """Return half the width of the hull at each height and distance along it."""
    vertices = np.array(ship.data["buoyancy_hull"]["vertices"]) - ship.origin
    stations = np.unique(vertices[:, 2].round(1))
    # The sloping stern spreads vertices across several distances along the hull. Skip slices
    # with too few points to estimate the width.
    sections = []
    for z in stations:
        section = vertices[abs(vertices[:, 2] - z) < 0.05]
        if len(section) >= 12:
            sections.append((z, section[section[:, 0] > 0]))
    zs = np.linspace(-26.0, 26.0, 128)
    ys = np.linspace(-5.0, 9.0, 64)
    table = np.zeros((len(sections), len(ys)))
    for row, (_, section) in enumerate(sections):
        section = section[np.argsort(section[:, 1])]
        table[row] = np.interp(ys, section[:, 1], section[:, 0], left=0.0)
    places = [z for z, _ in sections]
    widths = np.array([np.interp(zs, places, table[:, j], left=0.0, right=0.0) for j in range(len(ys))])
    return zs, ys, widths


def tops_along(ship, names, zs):
    """Return the height of the selected parts' top edge along the hull."""
    points = np.concatenate([
        positions @ ship.model.matrix(name)[0].T + ship.model.matrix(name)[1] - ship.origin
        for name in names for positions, *_ in ship.model.parts(ship.model.nodes[name]["mesh"])
    ])
    places = np.arange(-25.0, 25.0, 1.0)
    heights = [points[abs(points[:, 2] - z) < 1.0, 1].max(initial=-np.inf) for z in places]
    known = np.isfinite(heights)
    return np.interp(zs, places[known], np.array(heights)[known])


def pack_hull(pack, ship):
    zs, ys, widths = hull_widths(ship)
    tops = [tops_along(ship, names, zs) for names in (("Decks",), ("Hull_Planking", "Hull_Trim"))]
    pack.add("hull_widths", np.concatenate([widths, tops]).astype("<f4").tobytes(), 4)

    # Divide the hull lengthwise into slices with three layers on each side. Boxes above the
    # waterline add buoyancy when the ship sinks deeper or tilts. Start at the stern so the
    # rudder can sample the first box.
    water = -ship.origin[1]
    edges = np.linspace(zs[0], zs[-1], 13)
    layers = [(ys[0], water - 1.8), (water - 1.8, water + 2.6), (water + 2.6, water + 5.0)]
    boxes = []
    for low_z, high_z in zip(edges, edges[1:]):
        inside = (zs >= low_z) & (zs < high_z)
        for low, high in layers:
            # For a layer crossing the waterline, estimate width from the submerged part alone.
            level = (ys >= low) & (ys <= (min(high, water) if low < water else high))
            width = widths[np.ix_(level, inside)].mean()
            if width > 0.05:
                boxes.append([width, low, high, low_z, high_z])
    boxes = np.array(boxes)

    # Scale box widths to match the volume of water displaced at the model's waterline.
    under = np.maximum(np.minimum(boxes[:, 2], water) - boxes[:, 1], 0.0)
    lengths = boxes[:, 4] - boxes[:, 3]
    boxes[:, 0] *= ship.data["hull"]["displaced_volume"] / (2 * boxes[:, 0] * under * lengths).sum()

    out = bytearray()
    for width, low, high, low_z, high_z in boxes:
        for side in (-1, 1):
            centre = [0.5 * side * width, 0.5 * (low + high), 0.5 * (low_z + high_z)]
            out += struct.pack("<4f4f", *centre, 0.0, width, high - low, high_z - low_z, 0.0)
    pack.add("hull_parts", out, 32)

    # Report where buoyancy acts and how strongly the hull tends to right itself.
    volumes = 2 * boxes[:, 0] * under * lengths
    heights = (volumes * (boxes[:, 1] + 0.5 * under)).sum() / volumes.sum()
    along = (volumes * 0.5 * (boxes[:, 3] + boxes[:, 4])).sum() / volumes.sum()
    surface = (boxes[:, 1] < water) & (boxes[:, 2] > water)
    second = (2 * boxes[surface, 0] ** 3 * lengths[surface] / 3).sum()
    print(f"boxes: centre of lift {along:+.2f} m along, metacentric height {second / volumes.sum() + heights:.2f} m")


# ---- Meshes ----

SMALL = [
    "oak", "tarred_rope", "dark", "black_paint", "hemp_rope", "red_paint", "iron", "pine", "bronze", "gilt",
    "cream_paint", "blue_paint", "glass", "hammocks", "deck", "grating", "lantern_glass", "yellow_paint", "copper",
]
HULL_LAYER = 255
CLOTHS = [
    "sail_course", "sail_topsail", "sail_topgallant", "sail_stay", "sail_spanker",
    "flag_ensign", "flag_wesl", "flag_pennant", "flag_checks",
]


def cloth_layer(ship, sheet):
    mesh = ship.model.json["meshes"][ship.model.nodes[sheet["object"]]["mesh"]]
    return CLOTHS.index(ship.model.materials[mesh["primitives"][0]["material"]])


def pack_vertices(positions, normals, uvs, shade, layer, body, scale):
    vertices = np.zeros(len(positions), [("place", "<i2", 4), ("normal", "i1", 4), ("look", "u1", 4), ("uv", "<f4", 2)])
    vertices["place"][:, :3] = np.round(positions / scale * 32767)
    vertices["normal"][:, :3] = np.round(normals * 127)
    vertices["look"][:, 0] = layer
    vertices["look"][:, 1] = np.round(np.clip(shade, 0, 1) * 255)
    vertices["look"][:, 2] = body
    vertices["uv"] = uvs
    return vertices


def pack_meshes(pack, ship):
    """Combine fixed parts and spars into one mesh and reuse meshes for repeated parts."""
    model = ship.model
    vertices, indices, instances, draws = [], [], bytearray(), []
    vertex_count = index_count = 0
    uses = {}
    for name, node in model.nodes.items():
        if name.startswith(("Rope_", "Ratlines_", "Sail_", "Flag_", "Pennant_")):
            continue
        uses.setdefault(node["mesh"], []).append(name)

    def add_mesh(mesh, place, scale, body):
        nonlocal vertex_count, index_count
        for positions, normals, uvs, shade, triangles, material in model.parts(mesh):
            layer = HULL_LAYER if material == "hull" else SMALL.index(material)
            positions, normals = place(positions, normals)
            vertices.append(pack_vertices(positions, normals, uvs, shade, layer, body, scale))
            indices.append(triangles + vertex_count)
            vertex_count += len(positions)
            index_count += triangles.size

    # Store unique parts in the local coordinates of the body they move with.
    scale = 50.0
    for mesh, names in uses.items():
        if len(names) > 1:
            continue
        name = names[0]
        turn, move = model.matrix(name)
        body = {"Rudder": RUDDER, "Wheel": WHEEL}.get(name)
        if body is None:
            body = ship.body_of(name, None)

        def place(positions, normals, turn=turn, move=move, body=body):
            facing = normals @ np.linalg.inv(turn)
            facing /= np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-9)
            points = positions @ turn.T + move - ship.origin
            if body < RUDDER:
                axes = ship.spars[body].axes
                return (points - ship.spars[body].centre) @ axes, facing @ axes
            if body in (RUDDER, WHEEL):
                return points - (move - ship.origin), facing
            return points, facing

        add_mesh(mesh, place, scale, 255 if body == HULL else body)
    draws.append([0, index_count, 0, 1])
    instances += np.array([[scale, 0, 0, 0], [0, scale, 0, 0], [0, 0, scale, 0]], "<f4").tobytes()
    instances += struct.pack("<4I", HULL, 0, 0, 0)

    # Move small fittings with the rope ends they attach to.
    rope_ends = []
    for rope in ship.data["ropes"]:
        for end in [rope["start"]] + rope["via"] + [rope["end"]]:
            rope_ends.append((np.array(end["position"]) - ship.origin, end["object"]))
    end_places = np.array([place for place, _ in rope_ends])

    def carrier(name, point):
        if name in ship.deadeye_bodies:
            return ship.on_body(ship.deadeye_bodies[name], point)
        if name.startswith("Block"):
            gaps = np.linalg.norm(end_places - point, axis=1)
            if gaps.min() < 0.8:
                return ship.mount(rope_ends[int(gaps.argmin())][1], point)
        return point, HULL

    instance_count = 1
    for mesh, names in uses.items():
        if len(names) == 1:
            continue
        reach = max(np.abs(positions).max() for positions, *_ in model.parts(mesh))
        start = index_count
        add_mesh(mesh, lambda positions, normals: (positions, normals), reach, 255)
        draws.append([start, index_count - start, instance_count, len(names)])
        instance_count += len(names)
        for name in names:
            turn, move = model.matrix(name)
            place, body = carrier(name, move - ship.origin)
            if body < RUDDER:
                turn = ship.spars[body].axes.T @ turn
            instances += np.column_stack([turn * reach, place]).astype("<f4").tobytes()
            instances += struct.pack("<4I", body, 0, 0, 0)

    pack.add("vertices", np.concatenate(vertices).tobytes(), 24)
    pack.add("indices", np.concatenate(indices).astype("<u4").tobytes(), 4)
    pack.add("instances", instances, 64)
    return draws


# ---- Textures ----

def write_textures(model):
    materials = {material["name"]: material for material in model.json["materials"]}

    def linear_to_srgb(value):
        return 12.92 * value if value < 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055

    # Return colour, normal and combined roughness and metal maps at the requested size.
    def pictures(name, size):
        material = materials[name]
        surface = material["pbrMetallicRoughness"]
        if "baseColorTexture" in surface:
            colour = model.image(surface["baseColorTexture"]).resize(size, Image.LANCZOS)
        else:
            flat = [round(255 * linear_to_srgb(channel)) for channel in surface["baseColorFactor"][:3]]
            colour = Image.new("RGB", size, tuple(flat))
        normal = Image.new("RGB", size, (128, 128, 255))
        if "normalTexture" in material:
            normal = model.image(material["normalTexture"]).resize(size, Image.LANCZOS)
        if "metallicRoughnessTexture" in surface:
            rough = model.image(surface["metallicRoughnessTexture"]).resize(size, Image.LANCZOS)
        else:
            rough = Image.new("RGB", size, (255, round(255 * surface.get("roughnessFactor", 1)), round(255 * surface.get("metallicFactor", 1))))
        return colour, normal, rough

    # Combine the small textures into one image per map type.
    cell, columns = 512, 5
    rows = -(-len(SMALL) // columns)
    sheets = [Image.new("RGB", (columns * cell, rows * cell)) for _ in range(3)]
    for i, name in enumerate(SMALL):
        for sheet, picture in zip(sheets, pictures(name, (cell, cell))):
            sheet.paste(picture, (i % columns * cell, i // columns * cell))
    for sheet, name in zip(sheets, ("colour", "normal", "rough")):
        sheet.save(OUT / f"small_{name}.webp", quality=82, method=6)
    colour, _, rough = pictures("hull", (4096, 2048))
    colour.save(OUT / "hull_colour.webp", quality=80, method=6)
    _, normal, _ = pictures("hull", (2048, 1024))
    normal.save(OUT / "hull_normal.webp", quality=85, method=6)
    rough.resize((2048, 1024), Image.LANCZOS).save(OUT / "hull_rough.webp", quality=75, method=6)
    cell, columns = 1024, 3
    sheet = Image.new("RGB", (columns * cell, columns * cell))
    for i, name in enumerate(CLOTHS):
        sheet.paste(pictures(name, (cell, cell))[0], (i % columns * cell, i // columns * cell))
    sheet.save(OUT / "cloth_colour.webp", quality=82, method=6)
    return {"small": len(SMALL), "cloth": len(CLOTHS)}


def sail_uvs(ship):
    """Return texture coordinates in row order, padded to `CLOTH_POINTS` per sail or flag."""
    out = np.zeros((len(ship.sheets), CLOTH_POINTS, 2), "<f4")
    for index, sheet in enumerate(ship.sheets):
        mesh = ship.model.nodes[sheet["object"]]["mesh"]
        uvs = np.concatenate([part[2] for part in ship.model.parts(mesh)])
        columns, rows = sheet["grid"]
        uvs = uvs[:columns * rows].reshape(columns, rows, 2).transpose(1, 0, 2).reshape(-1, 2)
        out[index, :len(uvs)] = uvs
    return out


def main():
    folders = [Path(name) for name in sys.argv[1:] if not name.startswith("--")]
    source = folders[0] if folders else HERE
    model = Model(source / "gale.glb")
    ship = Ship(model, json.loads((source / "ship.json").read_text()))
    OUT.mkdir(parents=True, exist_ok=True)
    pack = Pack()
    joints = join_spars(ship)
    pack_bodies(pack, ship, joints)
    passes = pack_tethers(pack, ship, joints) + pack_joints(pack, ship, joints)
    assert len(passes) <= PASSES and all(max(ropes, held) <= 64 for _, ropes, _, held in passes)
    padded = passes + [(0, 0, 0, 0)] * (PASSES - len(passes))
    pack.add("passes", b"".join(struct.pack("<4I", *entry) for entry in padded), 16)
    pack_sheets(pack, ship)
    pack.add("cloth_uvs", sail_uvs(ship).tobytes(), 8)
    pack_ropes(pack, ship)
    pack_hull(pack, ship)
    draws = pack_meshes(pack, ship)
    textures = write_textures(model) if "--no-textures" not in sys.argv else {"small": len(SMALL), "cloth": len(CLOTHS)}

    (OUT / "ship.bin.gz").write_bytes(gzip.compress(bytes(pack.data), 9, mtime=0))
    info = {"sections": pack.sections, "draws": draws, "layers": textures}
    (OUT / "ship.json").write_text(json.dumps(info, indent=1) + "\n")
    for name, section in pack.sections.items():
        print(f"{name:14} {section['count']:7} {section['size'] / 1024:8.0f} KB")
    for file in sorted(OUT.iterdir()):
        print(f"{file.name:20} {file.stat().st_size / 1024:8.0f} KB")
    for name, spar in zip(BODIES, ship.spars):
        print(f"{name:24} {spar.mass:7.0f} kg  {spar.length:5.1f} m  radius {spar.radius:.3f}  inertia {spar.inertia.round(1)}")
    print("passes", len(passes))


if __name__ == "__main__":
    main()
