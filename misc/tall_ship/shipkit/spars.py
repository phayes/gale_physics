"""Build the masts and the poles that carry the sails. The yards run across the ship,
the bowsprit projects over the bow and the boom and gaff hold the sail behind the
rear mast."""

import math

import numpy as np

from . import design as d
from .kit import Frame, Mesh, lerp, spline, unit, vec

GAFF = dict(z=15.5, length=9.4, rise=37.0, swing=17.0, radius=.115)
# The boom swings over the stern rail and its lanterns, so it must pass above them.
BOOM = dict(z=11.65, length=12.6, rise=13.0, swing=14.0, radius=.15)


# -- where things are ------------------------------------------------------------

def mast_radius(mast, z, section):
    """Return the radius in metres at height `z` on the chosen mast section."""
    lo, hi, r = d.MASTS[mast]["sections"][section]
    t = np.clip((z - lo) / (hi - lo), 0, 1)
    if section == 0:
        return r * float(np.interp(t, (0, .3, .82, .86, 1), (.92, 1.0, .82, .74, .70)))
    if section == 1:
        return r * float(np.interp(t, (0, .1, .86, .90, 1), (1.05, 1.0, .74, .66, .60)))
    return r * float(np.interp(t, (0, .1, .62, 1), (1.05, 1.0, .72, .34)))


def mast_point(mast, z, section=0, side=0.0, fore=0.0):
    """Locate a point relative to the mast centre at height `z`. Measure offsets
    towards port and the bow in local mast radii."""
    r = mast_radius(mast, z, section)
    return vec(d.mast_f(mast, z, section) + fore * r, side * r, z)


def yard_frame(name):
    """Centre the frame on the yard with y along its port arm and x perpendicular to
    it towards the bow."""
    mast, z, _, r, section, angle = d.YARDS[name]
    a = math.radians(angle)
    f = d.mast_f(mast, z, section) + mast_radius(mast, z, section) + r + d.YARD_STAND[section]
    return Frame((f, 0, z), (math.cos(a), -math.sin(a), 0), (math.sin(a), math.cos(a), 0), (0, 0, 1))


def yard_radius(name, s):
    r = d.YARDS[name][3]
    return r * float(np.interp(abs(s), (0, .25, .6, .93, 1), (1, .98, .80, .50, .44)))


def yard_point(name, s, up=0.0, fore=0.0):
    """Locate a point from the starboard tip (`s=-1`) to the port tip (`s=1`).
    Measure offsets up and forward in local yard radii."""
    r = yard_radius(name, s)
    return yard_frame(name)((fore * r, s * d.YARDS[name][2] / 2, up * r))


def bowsprit_axis():
    a = math.radians(d.BOWSPRIT["angle"])
    return np.array(d.BOWSPRIT["heel"], float), vec(math.cos(a), 0, math.sin(a))


def bowsprit_point(t, up=0.0):
    """Measure `t` metres from the inner end of the bowsprit, switching to its
    extension, the jibboom, beyond the cap."""
    o, x = bowsprit_axis()
    n = vec(-x[2], 0, x[0])
    if t <= d.BOWSPRIT["length"]:
        return o + x * t + n * up * d.BOWSPRIT["radius"]
    return o + x * t + n * (d.BOWSPRIT["radius"] + d.JIBBOOM["radius"] + .06 + up * jib_radius(t))


def jib_radius(t):
    s = (t - d.JIBBOOM["start"]) / d.JIBBOOM["length"]
    return d.JIBBOOM["radius"] * float(np.interp(s, (0, .35, .68, .70, 1), (1, .95, .75, .58, .38)))


def swung_spar(spec, t):
    """Follow the lower boom or upper gaff from the mast (`t=0`) to its tip (`t=1`)."""
    a, r = math.radians(spec["swing"]), math.radians(spec["rise"])
    o = vec(d.mast_f("Mizzen", spec["z"]) - mast_radius("Mizzen", spec["z"], 0) - .12, 0, spec["z"])
    return o + spec["length"] * t * vec(-math.cos(a) * math.cos(r), -math.sin(a) * math.cos(r), math.sin(r))


# -- masts ---------------------------------------------------------------------------

def mast_section(b, mast, i, name):
    lo, hi, _ = d.MASTS[mast]["sections"][i]
    mb = Mesh()
    zs = np.unique(np.concatenate([np.linspace(lo, hi, 9), [lerp(lo, hi, .84), lerp(lo, hi, .87)]]))
    path = [(d.mast_f(mast, z, i), 0, z) for z in zs]
    mat = "pine"
    split = int(np.searchsorted(zs, lerp(lo, hi, .84)))
    if i == 2:
        mb.tube(path, [mast_radius(mast, z, i) for z in zs], mat, n=8)
        # Finish the mast with a small gold cap.
        mb.lathe([(.05, 0), (.13, .03), (.14, .08), (.08, .13), (.02, .16)], "gilt", Frame(path[-1]), n=10)
    else:
        n = 14 if i == 0 else 10
        mb.tube(path[:split + 1], [mast_radius(mast, z, i) for z in zs[:split + 1]], mat, n=n)
        mb.tube(path[split:], [mast_radius(mast, z, i) for z in zs[split:]], "black_paint", n=8)
    if i == 0:
        # Bind the timbers of the lower mast together with rope.
        for z in np.arange(float(d.row_z(d.MASTS[mast]["f"], 7.0 if mast != "Mizzen" else 9.2)) + 1.6, lerp(lo, hi, .80), 1.55):
            r = mast_radius(mast, z, 0)
            fr = Frame((d.mast_f(mast, z), 0, z))
            mb.lathe([(r * .98, -.13), (r + .026, -.12), (r + .026, .12), (r * .98, .13)], "tarred_rope", fr, n=14, caps=False, tile=.6)
    origin = path[0]
    b.scene.solid(name, mb, "Masts", origin)


def top(b, mast):
    """Build the platform where the lower mast meets the next section."""
    m = d.MASTS[mast]
    z, f = m["top"], d.mast_f(mast, m["top"]) + d.MAST_STEP[mast] * .35
    wide = {"Fore": 4.7, "Main": 5.2, "Mizzen": 3.6}[mast]
    front, back, h = wide * .40, -wide * .34, .13
    mb = Mesh()

    # Round the front of the platform and leave room for the masts through the middle.
    ring = [(back, -wide / 2)] + [(front * math.sin(a) ** .8 if a > 0 else 0, -wide / 2 * math.cos(a)) for a in np.linspace(0, math.pi, 13)[1:-1]] + [(back, wide / 2)]
    ring = np.array(ring)
    inner = np.array([(np.clip(x, -.75, .95), np.clip(y, -.42, .42)) for x, y in ring * .5])
    q = lambda r, up: [(f + x, y, z + up) for x, y in r]
    n = len(ring)
    for up, flip in ((h, False), (0, True)):
        pts = np.array([q(np.vstack([ring, ring[:1]]), up), q(np.vstack([inner, inner[:1]]), up)])
        mb.grid(pts, pts[..., :2] / 2, "deck" if up else "black_paint", flip=not flip)
    pts = np.array([q(np.vstack([ring, ring[:1]]), 0), q(np.vstack([ring, ring[:1]]), h)])
    mb.grid(pts, None, "black_paint", flip=True)
    pts = np.array([q(np.vstack([inner, inner[:1]]), 0), q(np.vstack([inner, inner[:1]]), h)])
    mb.grid(pts, None, "black_paint")

    # Brace the platform underneath and guard its rear edge with a rail.
    for s in (-1, 1):
        mb.box((f + (front + back) / 2 * .6, s * .48, z - .14), ((front - back) * .82, .16, .26), "black_paint", bevel=.03)
        mb.prism([(-.10, 0), (.55, 0), (.30, -.95), (.10, -.95)], -.05, .05, "pine",
                 (d.mast_f(mast, z), s * (mast_radius(mast, z - .8, 0) + .06), z - .26), a=1, b=0, c=2)
    for x, w in ((back * .45, .92), (front * .66, .74)):
        mb.box((f + x, 0, z - .10), (.16, wide * w, .16), "black_paint")
    for y in np.linspace(-wide / 2 + .1, wide / 2 - .1, 7):
        mb.tube([(f + back + .06, y, z + h), (f + back + .06, y, z + 1.0)], .025, "iron", n=5)
    mb.box((f + back + .06, 0, z + 1.02), (.10, wide - .1, .07), "oak")
    mb.box((f + back + .06, 0, z + .55), (.03, wide - .2, .45), "red_paint")

    # Clamp the next section, the topmast, to the lower mast.
    zc = m["sections"][0][1]
    x0, x1 = d.mast_f(mast, zc), d.mast_f(mast, zc, 1)
    mb.box(((x0 + x1) / 2, 0, zc - .12), (abs(x1 - x0) + m["sections"][0][2] * 1.4 + .12, .66, .30), "black_paint", bevel=.06)
    b.scene.solid(f"Top_{mast}", mb, "Masts", (d.mast_f(mast, z), 0, z))

    # Fit the upper crossbars and cap above the platform.
    mb, z2 = Mesh(), m["trees"]
    f2, w2 = d.mast_f(mast, z2, 1), wide * .42
    for s in (-1, 1):
        mb.box((f2 + .25, s * .24, z2 - .06), (1.5, .09, .13), "black_paint")
    for x, w in ((-.35, w2), (.12, w2), (.85, w2 * .8)):
        mb.sweep(spline([(f2 + x - .12, -w, z2 - .03), (f2 + x, -w * .5, z2 + .05), (f2 + x, w * .5, z2 + .05), (f2 + x - .12, w, z2 - .03)], 8),
                 [(-.05, -.045), (.05, -.045), (.05, .045), (-.05, .045)], "black_paint")
    zc = m["sections"][1][1]
    x0, x1 = d.mast_f(mast, zc, 1), d.mast_f(mast, zc, 2)
    mb.box(((x0 + x1) / 2, 0, zc - .08), (abs(x1 - x0) + .50, .42, .20), "black_paint", bevel=.04)
    b.scene.solid(f"Crosstrees_{mast}", mb, "Masts", (f2, 0, z2))


def crosstree_end(mast, side, i=0):
    """Locate the tip of the crossbar that guides the ropes supporting the highest
    mast section."""
    m = d.MASTS[mast]
    w = {"Fore": 4.7, "Main": 5.2, "Mizzen": 3.6}[mast] * .42
    return vec(d.mast_f(mast, m["trees"], 1) + (.12, -.35, .12)[i] - .12, side * w * .97, m["trees"] - .03)


def top_edge(mast, side, x):
    """Locate a point on the platform edge `x` metres forward of its centre."""
    m = d.MASTS[mast]
    wide = {"Fore": 4.7, "Main": 5.2, "Mizzen": 3.6}[mast]
    return vec(d.mast_f(mast, m["top"]) + d.MAST_STEP[mast] * .35 + x, side * (wide / 2 - .03), m["top"] + .13)


# -- yards and other spars -------------------------------------------------------------

def yard(b, name):
    mast, z, length, r, section, angle = d.YARDS[name]
    mb = Mesh()
    s = np.array([-1, -.93, -.6, -.25, 0, .25, .6, .93, 1])
    mb.tube([(0, q * length / 2, 0) for q in s], [yard_radius(name, q) for q in s], "black_paint", n=10 if r > .15 else 8)
    for q in (-1, 1):
        # Fit iron bands and rope fasteners near the tips.
        for t in (.945, .80):
            rr = yard_radius(name, t)
            mb.lathe([(rr * .98, -.05), (rr + .02, -.045), (rr + .02, .045), (rr * .98, .05)], "iron", Frame((0, q * length / 2 * t, 0), (1, 0, 0), (0, 0, -1), (0, 1, 0)), n=8, caps=False)
    if section < 2 and "Mizzen" not in name:
        # Store the poles for extra sails on top of the yard.
        for q in (-1, 1):
            y0, y1 = q * length * .16, q * length * .535
            rr = r * .42
            mb.tube([(r * .75, y0, r * 1.15), (r * .75, y1, r * .95)], [rr, rr * .7], "pine", n=7)
            for t in (.30, .47):
                k = yard_radius(name, t * 2)
                mb.box((r * .45, q * length * t, k * .9), (r * .9 + .05, .06, r * .5), "iron")
    # Lash the yard to the mast.
    rm = mast_radius(mast, z, section)
    back = r + d.YARD_STAND[section] + rm
    for q in (-1, 1):
        mb.tube([(0, q * (.10 + r * .5), 0), (-back + rm * .72, q * rm * .62, 0)], .02 + r * .16, "tarred_rope", n=5, tile=.4)

    fr = yard_frame(name)
    b.scene.place(f"Yard_{name}", mb.data(f"Yard_{name}", b.scene.materials), "Yards", fr.o, fr)
    b.hinges.append(dict(object=f"Yard_{name}", pivot=fr.o, axis=vec(0, 0, 1), limits=[-38 + angle, 38 + angle], angle_as_modelled=-angle))


def bowsprit(b):
    o, x = bowsprit_axis()
    n = vec(-x[2], 0, x[0])
    length, r = d.BOWSPRIT["length"], d.BOWSPRIT["radius"]
    mb = Mesh()
    ts = np.linspace(0, length, 9)
    mb.tube([o + x * t for t in ts], np.interp(ts / length, (0, .3, 1), (r * .9, r, r * .66)), "pine", n=14)
    for t in (6.5, 7.6, 8.7, 10.6):
        rr = r * float(np.interp(t / length, (0, .3, 1), (.9, 1, .66)))
        mb.lathe([(rr * .98, -.13), (rr + .026, -.12), (rr + .026, .12), (rr * .98, .13)], "tarred_rope", Frame.along(o + x * t, n, x), n=14, caps=False, tile=.6)
    fr = Frame(o + x * (length - .15), x, (0, 1, 0), n)
    mb.box((0, 0, .30), (.30, .70, 1.45), "black_paint", fr, bevel=.05)
    mb.box((-1.3, 0, .05), (.9, 1.05, .16), "black_paint", fr, bevel=.03)
    # Support the inner end of the jibboom.
    mb.box((d.JIBBOOM["start"] - length + .5, 0, r * .85), (.55, .42, .30), "black_paint", fr, bevel=.04)
    b.scene.solid("Bowsprit", mb, "Masts", o)

    mb = Mesh()
    ts = np.linspace(d.JIBBOOM["start"], d.JIBBOOM["start"] + d.JIBBOOM["length"], 12)
    axis = [o + x * t + n * (r + d.JIBBOOM["radius"] + .06) for t in ts]
    mb.tube(axis, [jib_radius(t) for t in ts], "pine", n=9)
    mb.ball(axis[-1], .11, "gilt", n=8, m=6)
    b.scene.solid("Jibboom", mb, "Masts", axis[0])

    # Spread the supporting ropes beneath the jibboom with a downward strut.
    mb = Mesh()
    a, e = striker()
    mb.tube([a, lerp(a, e, .3), e], [.09, .10, .06], "black_paint", n=8)
    mb.ball(e, .075, "gilt", n=8, m=6)
    b.scene.solid("Dolphin_Striker", mb, "Masts", a)

    # Use the crossbar below the bowsprit to spread the side ropes.
    c = spritsail_point(0)
    mb = Mesh()
    s = np.array([-1, -.6, 0, .6, 1])
    mb.tube([(0, q * 5.6, 0) for q in s], .15 * np.array([.5, .82, 1, .82, .5]), "black_paint", n=8)
    b.scene.place("Yard_Spritsail", mb.data("Yard_Spritsail", b.scene.materials), "Yards", c)
    b.hinges.append(dict(object="Yard_Spritsail", pivot=c, axis=vec(0, 0, 1), limits=[-20, 20], angle_as_modelled=0))


def striker():
    """Return the top and bottom of the strut below the bowsprit, called the dolphin
    striker."""
    a = bowsprit_point(d.BOWSPRIT["length"] - .1, -1.0) + vec(.1, 0, 0)
    return a, a + vec(.35, 0, -3.1)


def spritsail_point(s):
    c = bowsprit_point(13.4, -1.0) + vec(.05, 0, -.20)
    return c + vec(0, s * 5.6, 0)


def spanker_spars(b):
    for name, spec in (("Gaff_Spanker", GAFF), ("Boom_Spanker", BOOM)):
        mb = Mesh()
        ts = np.array([0, .15, .5, .85, 1])
        path = np.array([swung_spar(spec, t) for t in ts])
        mb.tube(path, spec["radius"] * np.array([1, 1.05, 1.0, .75, .6]), "black_paint", n=9)
        # Fit a fork around the mast so the pole can swing.
        o, x = path[0], unit(path[1] - path[0])
        r = mast_radius("Mizzen", spec["z"], 0) + .07
        flat = unit(vec(x[0], x[1], 0))
        side = vec(-flat[1], flat[0], 0)
        for s in (-1, 1):
            mb.tube([o + flat * .35 + side * s * .06, o + side * s * r * .9, o - flat * .42 + side * s * r], [.07, .075, .045], "oak", n=6)
        mb.ball(path[-1], spec["radius"] * .75, "gilt", n=8, m=6)
        b.scene.solid(name, mb, "Yards", o)
        b.hinges.append(dict(object=name, pivot=o, axis=vec(0, 0, 1), limits=[-60 + spec["swing"], 60 + spec["swing"]], angle_as_modelled=-spec["swing"]))


def build(b):
    for mast in d.MASTS:
        for i, part in enumerate(("Lower", "Topmast", "Topgallant")):
            mast_section(b, mast, i, f"Mast_{mast}_{part}")
        top(b, mast)
    for name in d.YARDS:
        yard(b, name)
    bowsprit(b)
    spanker_spars(b)
