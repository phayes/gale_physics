"""Cut and rig the sails and flags, then save both the flat patterns and their shapes
in the wind. Each piece uses at most 512 grid points, with the index directions
described in `README.md`."""

import math

import numpy as np

from . import design as d
from .cloth import Cloth, fill, fly
from .kit import Mesh, cached, lerp, to_blender, unit, vec
from .spars import BOOM, GAFF, bowsprit_point, mast_point, mast_radius, swung_spar, yard_frame, yard_point

NU, NV = 23, 22          # A 23 by 22 sail grid uses 506 points.


def make(b, kind, name, rest, start, held, wind, uv, material, info, **sim):
    """Add a sail or flag to the scene, record its ties and return its grid in the
    wind."""
    blow = fly if kind == "flag" else fill
    shape = cached((5, kind, rest, start, held, unit(wind), sorted(sim.items())), lambda: blow(Cloth(rest, start, held), unit(wind), **sim))
    mb = Mesh()
    mb.grid(shape, uv, material)
    pivot = np.array(info.pop("pivot"), float)
    ob = b.scene.solid(name, mb, "Flags" if kind == "flag" else "Sails", pivot, sharp=0)

    # Save the flat pattern as a second pose so the cloth can unfold in place.
    flat = place_flat(rest, start)
    ob.shape_key_add(name="Basis", from_mix=False)
    key = ob.shape_key_add(name="as_cut", from_mix=False)
    key.data.foreach_set("co", to_blender(flat.reshape(-1, 3) - pivot).ravel())
    key.value = 0.0

    # A cell's area is half the cross product of its two diagonals.
    d1, d2 = rest[1:, 1:] - rest[:-1, :-1], rest[1:, :-1] - rest[:-1, 1:]
    area = float(abs(d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]).sum() / 2)
    n, m = rest.shape[:2]
    (b.flags if kind == "flag" else b.sails).append(dict(
        object=name, grid=[n, m], area=area, points=shape, as_cut=rest, held=[[int(i), int(j)] for i, j in np.argwhere(held)], **info))
    return shape


def place_flat(rest, start):
    """Orient the flat pattern to match the initial drape while preserving its cut
    dimensions."""
    p, q = start.reshape(-1, 3), rest.reshape(-1, 2)
    a = np.hstack([q, np.ones((len(q), 1))])
    fit, *_ = np.linalg.lstsq(a, p, rcond=None)
    x = unit(fit[0])
    y = unit(fit[1] - x * (fit[1] @ x))
    return p.mean(0) + (q - q.mean(0)) @ np.stack([x, y])


# -- square sails -----------------------------------------------------------------------

# Each sail specifies its yard, the yard below (if any), fabric and the fraction
# of its own yard it covers.
SQUARE = {
    "Fore_Course": ("Fore_Course", None, "sail_course", .93), "Fore_Topsail": ("Fore_Topsail", "Fore_Course", "sail_topsail", .91),
    "Fore_Topgallant": ("Fore_Topgallant", "Fore_Topsail", "sail_topgallant", .91), "Fore_Royal": ("Fore_Royal", "Fore_Topgallant", "sail_topgallant", .91),
    "Main_Course": ("Main_Course", None, "sail_course", .93), "Main_Topsail": ("Main_Topsail", "Main_Course", "sail_topsail", .91),
    "Main_Topgallant": ("Main_Topgallant", "Main_Topsail", "sail_topgallant", .91), "Main_Royal": ("Main_Royal", "Main_Topgallant", "sail_topgallant", .91),
    "Mizzen_Topsail": ("Mizzen_Topsail", "Mizzen_Crossjack", "sail_topsail", .91),
    "Mizzen_Topgallant": ("Mizzen_Topgallant", "Mizzen_Topsail", "sail_topgallant", .91), "Mizzen_Royal": ("Mizzen_Royal", "Mizzen_Topgallant", "sail_topgallant", .91),
}
COURSE_DROP = {"Fore_Course": 8.7, "Main_Course": 11.2}  # Corner drop in metres.


def clew(name, side):
    """Locate the clew, a lower corner of a square sail. Use 1 for port and -1 for
    starboard."""
    yard, below, _, _ = SQUARE[name]
    if below:
        return yard_point(below, side * .885, 1.0) + [0, 0, .30]
    # Set the windward corner of each lowest sail further forward than the opposite
    # corner in the yard's frame.
    fr = yard_frame(yard)
    return fr((.9 + .5 * side, side * d.YARDS[yard][2] / 2 * .93, -COURSE_DROP[name]))


def square_sail(b, name):
    yard, below, material, cover = SQUARE[name]
    head = [yard_point(yard, s * cover, -.75, .75) for s in (1, -1)]
    foot = [clew(name, s) for s in (1, -1)]
    u, v = np.linspace(0, 1, NU), np.linspace(0, 1, NV)
    U, V = np.meshgrid(u, v, indexing="ij")

    # Start with a gentle bulge in the canvas beneath the yard.
    top = np.array([yard_point(yard, lerp(cover, -cover, t), -.75, .75) for t in u])
    low = np.array([lerp(foot[0], foot[1], t) for t in u])
    start = top[:, None] * (1 - V[..., None]) + low[:, None] * V[..., None]
    wide0, wide1 = np.linalg.norm(head[0] - head[1]), np.linalg.norm(foot[0] - foot[1])
    deep = (np.linalg.norm(head[0] - foot[0]) + np.linalg.norm(head[1] - foot[1])) / 2
    normal = yard_frame(yard).r[0]
    start = start + (np.sin(np.pi * U) * np.sin(np.pi * np.minimum(V, .8)) * .09 * deep)[..., None] * normal

    # Allow extra width and depth for the billow and curve the bottom edge upwards.
    arch = {"sail_course": .045, "sail_topsail": .085, "sail_topgallant": .05}[material] * wide1
    full = 1.028 if "topgallant" in material else 1.036
    x = (U - .5) * lerp(wide0 * 1.004, wide1 * full, V)
    y = -V * deep * full + V ** 3 * arch * (1 - (2 * U - 1) ** 2)
    rest = np.stack([x, y], -1)
    held = np.zeros((NU, NV), bool)
    held[:, 0] = True
    held[0, -1] = held[-1, -1] = True
    uv = np.stack([.5 + (U - .5) * lerp(wide0 / max(wide0, wide1), 1.0, V), 1 + y / (deep * full)], -1)

    spar = f"Yard_{yard}"
    low_spar = f"Yard_{below}" if below else None
    make(b, "sail", f"Sail_{name}", rest, start, held, normal, uv, material, dict(
        pivot=yard_frame(yard).o, kind="square", layout="i from port to starboard, j from head to foot",
        corners={"head_port": dict(grid=[0, 0], object=spar), "head_starboard": dict(grid=[NU - 1, 0], object=spar),
                 "clew_port": dict(grid=[0, NV - 1], object=low_spar or f"Rope_Sheet_{name}_Port"),
                 "clew_starboard": dict(grid=[NU - 1, NV - 1], object=low_spar or f"Rope_Sheet_{name}_Starboard")},
        edges={"head": dict(grid="j = 0", object=spar, how="laced along the yard"), "foot": dict(grid=f"j = {NV - 1}", object=None),
               "port": dict(grid="i = 0", object=None), "starboard": dict(grid=f"i = {NU - 1}", object=None)}))


# -- triangular sails ----------------------------------------------------------------------

def stay_lines():
    """List the ropes that carry triangular sails, called stays. Each entry gives the
    upper and lower endpoints followed by the two parts they attach to in that
    order."""
    j = d.JIBBOOM["start"] + d.JIBBOOM["length"]
    m = lambda mast, z, s, fore: mast_point(mast, z, s, 0, fore)
    lower, top, tg = "Mast_{}_Lower", "Mast_{}_Topmast", "Mast_{}_Topgallant"
    return {
        "Fore_Topmast_Stay": (m("Fore", 30.65, 1, 1), bowsprit_point(18.2, .3) + vec(0, -.27, 0), top.format("Fore"), "Bowsprit"),
        "Fore_Jib_Stay": (m("Fore", 30.92, 1, 1), bowsprit_point(j - 6.0, 1.0), top.format("Fore"), "Jibboom"),
        "Fore_Topgallant_Stay": (m("Fore", 38.4, 2, 1), bowsprit_point(j - .5, 1.0), tg.format("Fore"), "Jibboom"),
        "Main_Topmast_Stay": (m("Main", 35.2, 1, 1), m("Fore", 18.7, 0, -1), top.format("Main"), lower.format("Fore")),
        "Main_Topgallant_Stay": (m("Main", 43.3, 2, 1), m("Fore", 31.8, 1, -1), tg.format("Main"), top.format("Fore")),
        "Mizzen_Stay": (m("Mizzen", 16.05, 0, 1), m("Main", 8.4, 0, -1), lower.format("Mizzen"), lower.format("Main")),
        "Mizzen_Topmast_Stay": (m("Mizzen", 26.8, 1, 1), m("Main", 22.4, 0, -1), top.format("Mizzen"), lower.format("Main")),
        "Mizzen_Topgallant_Stay": (m("Mizzen", 33.5, 2, 1), m("Main", 28.4, 1, -1), tg.format("Mizzen"), top.format("Main")),
    }


# Give the stay, two fractions measured up it and the free corner in ship coordinates.
STAYSAILS = {
    "Fore_Topmast_Staysail": ("Fore_Topmast_Stay", .06, .70, (22.6, -1.5, 11.6)),
    "Jib": ("Fore_Jib_Stay", .10, .84, (25.9, -3.1, 14.2)),
    "Flying_Jib": ("Fore_Topgallant_Stay", .06, .74, (31.2, -4.3, 18.6)),
    "Main_Topmast_Staysail": ("Main_Topmast_Stay", .07, .66, (4.9, -1.7, 17.4)),
    "Main_Topgallant_Staysail": ("Main_Topgallant_Stay", .08, .72, (3.9, -1.5, 31.0)),
    "Mizzen_Staysail": ("Mizzen_Stay", .10, .82, (-12.4, -1.2, 9.9)),
    "Mizzen_Topmast_Staysail": ("Mizzen_Topmast_Stay", .08, .74, (-10.9, -1.6, 17.6)),
    "Mizzen_Topgallant_Staysail": ("Mizzen_Topgallant_Stay", .08, .74, (-11.2, -2.1, 26.8)),
}


def stay_sail(b, name):
    stay, t0, t1, c = STAYSAILS[name]
    upper, lower, _, low_ob = stay_lines()[stay]
    run = unit(upper - lower)
    down = unit(vec(0, 0, -1) + run * run[2])
    tack, peak, clew_at = lerp(lower, upper, t0) + down * .09, lerp(lower, upper, t1) + down * .09, np.array(c, float)
    mid = (clew_at + peak) / 2
    U, V = np.meshgrid(np.linspace(0, 1, NU), np.linspace(0, 1, NV), indexing="ij")

    # Fit the rectangular grid to a triangle by placing its fourth corner halfway along
    # the trailing edge between the clew and the peak.
    def patch(t, cl, mi, h):
        w = [(1 - U) * (1 - V), U * (1 - V), U * V, (1 - U) * V]
        return sum(k[..., None] * np.asarray(p, float) for k, p in zip(w, (t, cl, mi, h)))

    start = patch(tack, clew_at, mid, peak)
    n = unit(np.cross(clew_at - tack, peak - tack))
    n = n if n @ d.WIND > 0 else -n
    size = np.linalg.norm(clew_at - tack)
    start = start + (np.sin(np.pi * U) * np.sin(np.pi * np.clip(V * .8 + .1, 0, 1)) * .07 * size)[..., None] * n
    # Keep the leading edge straight just below the supporting rope.
    start[0] = lerp(tack[None], peak[None], V[0][:, None])

    # Widen the flat pattern so the bottom and trailing edges can billow.
    luff = np.linalg.norm(peak - tack)
    along = (clew_at - tack) @ unit(peak - tack)
    off = math.sqrt(size ** 2 - along ** 2) * 1.045
    T, C, H = np.array([0, 0.]), np.array([off, along]), np.array([0, luff])
    rest = patch(T, C, (C + H) / 2, H)
    uv = patch((0.002, .002), (.996, .002), (.499, .499), (.002, .996))
    held = np.zeros((NU, NV), bool)
    held[0, :] = True
    held[-1, 0] = True
    rope = f"Rope_{stay}"
    make(b, "sail", f"Sail_{name}", rest, start, held, n * .8 + d.WIND * .3, uv, "sail_stay", dict(
        pivot=tack, kind="triangular", layout="i along the foot from tack to clew, j up the luff; grid corner (last, last) lies halfway up the leech",
        corners={"tack": dict(grid=[0, 0], object=low_ob), "clew": dict(grid=[NU - 1, 0], object=f"Rope_Sheet_{name}_Starboard"),
                 "head": dict(grid=[0, NV - 1], object=f"Rope_Halyard_{name}"), "mid_leech": dict(grid=[NU - 1, NV - 1], object=None)},
        edges={"luff": dict(grid="i = 0", object=rope, how="hanked to the stay"), "foot": dict(grid="j = 0", object=None),
               "lower_leech": dict(grid=f"i = {NU - 1}", object=None), "upper_leech": dict(grid=f"j = {NV - 1}", object=None)}))


def spanker(b):
    """Set the spanker behind the rear mast, between the boom below and the angled
    gaff above."""
    down = vec(0, 0, -1)
    head = lambda t: swung_spar(GAFF, lerp(.035, .95, t)) + down * GAFF["radius"] * 1.1
    r = mast_radius("Mizzen", 13, 0) + .09
    luff = lambda t: vec(d.mast_f("Mizzen", lerp(BOOM["z"] + .45, GAFF["z"] - .2, t)) - r, -.03, lerp(BOOM["z"] + .45, GAFF["z"] - .2, t))
    tack, throat, peak, cl = luff(0), head(0), head(1), swung_spar(BOOM, .93) + vec(0, 0, .42)
    U, V = np.meshgrid(np.linspace(0, 1, NU), np.linspace(0, 1, NV), indexing="ij")
    w = [(1 - U) * (1 - V), U * (1 - V), U * V, (1 - U) * V]
    start = sum(k[..., None] * p for k, p in zip(w, (tack, cl, peak, throat)))
    n = unit(np.cross(cl - tack, throat - tack))
    n = n if n @ d.WIND > 0 else -n
    start = start + (np.sin(np.pi * U) * np.sin(np.pi * V) * .8)[..., None] * n
    start[0] = [lerp(tack, throat, t) for t in V[0]]
    start[:, -1] = [head(t) for t in U[:, 0]]

    # Lay the four corners flat and add enough fabric for the sail to fill.
    ex = unit(cl - tack)
    ey = unit(throat - tack - ex * ((throat - tack) @ ex))
    flat = [np.array([(p - tack) @ ex, (p - tack) @ ey]) for p in (tack, cl, peak, throat)]
    rest = sum(k[..., None] * p for k, p in zip(w, flat)) * [1.045, 1.03]
    held = np.zeros((NU, NV), bool)
    held[0, :] = held[:, -1] = True
    held[-1, 0] = True
    uv = np.stack([U, V], -1)
    make(b, "sail", "Sail_Spanker", rest, start, held, n * .8 + d.WIND * .3, uv, "sail_spanker", dict(
        pivot=tack, kind="gaff", layout="i from the mast aft, j from the foot up",
        corners={"tack": dict(grid=[0, 0], object="Mast_Mizzen_Lower"), "clew": dict(grid=[NU - 1, 0], object="Boom_Spanker"),
                 "throat": dict(grid=[0, NV - 1], object="Gaff_Spanker"), "peak": dict(grid=[NU - 1, NV - 1], object="Gaff_Spanker")},
        edges={"luff": dict(grid="i = 0", object="Mast_Mizzen_Lower", how="hoops around the mast"),
               "head": dict(grid=f"j = {NV - 1}", object="Gaff_Spanker", how="laced along the gaff"),
               "foot": dict(grid="j = 0", object=None), "leech": dict(grid=f"i = {NU - 1}", object=None)}))


# -- flags -----------------------------------------------------------------------------------

def ensign_line():
    """Return the ends of the rope that holds the stern flag, on the gaff and on the boom."""
    return swung_spar(GAFF, .97) - [0, 0, .05], swung_spar(BOOM, .985) + [0, 0, .09]


def flag(b, name, material, hoist_top, size, grid, holder, taper=1.0, seed=0, direction=None, hoist=(0, 0, -1), **sim):
    """Fly a flag with its attached edge running from `hoist_top` in the direction `hoist`.
    The taper sets the free edge height as a fraction of the attached edge."""
    length, height = size
    n, m = grid
    U, V = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing="ij")
    way = unit(d.FLAG_WIND if direction is None else direction)
    y = (V - .5) * lerp(1.0, taper, U)
    rest = np.stack([U * length, y * height], -1)
    middle = np.asarray(hoist_top, float) + height / 2 * np.asarray(hoist, float)
    side = np.cross((0, 0, 1), way)
    wave = .05 * length * np.sin(U * 7 + seed) * U ** .7
    start = middle + rest[..., :1] * way * .97 - rest[..., 1:] * np.asarray(hoist, float) + wave[..., None] * side
    held = np.zeros((n, m), bool)
    held[0, :] = True
    uv = np.stack([U, V], -1)
    make(b, "flag", name, rest, start, held, way, uv, material, dict(
        pivot=hoist_top, kind="flag", layout="i from the hoist outwards, j from the lower edge up",
        corners={"hoist_top": dict(grid=[0, m - 1], object=holder), "hoist_bottom": dict(grid=[0, 0], object=holder)},
        edges={"hoist": dict(grid="i = 0", object=holder, how="bent to its halyard")}), seed=seed, **sim)


def build(b):
    for name in SQUARE:
        square_sail(b, name)
    for name in STAYSAILS:
        stay_sail(b, name)
    spanker(b)

    # Fly the ship's ensign behind the rear mast, close up to the tip of the gaff. Its edge lies
    # along the rope that runs down to the boom. A separate flag or pennant flies from each
    # masthead.
    peak, foot = ensign_line()
    down = unit(foot - peak)
    flag(b, "Flag_Ensign", "flag_ensign", peak + .12 * down, (6.8, 4.25), (27, 18), "Rope_Halyard_Ensign", seed=1, direction=(-.76, -.65, 0), hoist=down)
    for mast, name, mat, size, grid, taper in (("Fore", "Flag_Wesl", "flag_wesl", (3.3, 2.2), (24, 16), 1.0), ("Main", "Pennant_Main", "flag_pennant", (14.0, .95), (72, 7), .25),
                                               ("Mizzen", "Flag_Checks", "flag_checks", (2.7, 1.8), (24, 16), 1.0)):
        z = d.MASTS[mast]["sections"][2][1]
        flag(b, name, mat, mast_point(mast, z - .10, 2, 0, 0) + vec(.10, -.08, 0), size, grid, f"Mast_{mast}_Topgallant", taper=taper, seed=len(name))
