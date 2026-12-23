"""Build the decks and their fittings, from access ladders and steering gear to the
boats and guns."""

import math

import numpy as np

from . import design as d
from .carving import leaf, scroll
from .hull import THICK, transom_f
from .kit import Frame, Mesh, TILE, curve, lerp, smooth, spline, unit, vec


def inside(f, z):
    """Return the distance from the centreline to the inside of the hull."""
    s = float(d.half(f + .05, z) - d.half(f - .05, z)) / .1
    return max(float(d.half(f, z)) - THICK * min(math.hypot(1, s), 2.2), .03)


def deck_point(f, y, deck, up=0.0):
    return vec(f, y, float(d.deck_z(f, y, deck)) + up)


# -- decks --------------------------------------------------------------------

def deck(mb, level, back, front, under=True):
    """Lay a deck from `back` to `front`. Set `under=False` to omit the underside."""
    fs = np.linspace(back, front, max(3, int((front - back) / 1.3) + 1))
    ys = np.linspace(-1, 1, 11)
    pts = np.zeros((len(fs), len(ys), 3))
    for i, f in enumerate(fs):
        for j, s in enumerate(ys):
            z = float(d.row_z(f, level))
            y = s * (inside(f, z + .05) + .06)
            fa = f
            if back < -20:
                # Shape the rear edge to fit the stern.
                end = transom_f(float(d.row_z(-24.5, level)) + .1, y) + .06
                fa = end if i == 0 else max(f, end + .1)
            pts[i, j] = deck_point(fa, y, level)
    uv = pts[..., :2] / TILE
    mb.grid(pts, uv, "deck")
    if under:
        mb.grid(pts - [0, 0, .12], uv, "cream_paint", flip=True)


def beam_end(mb, f, level, side_gap=0.0, facing=1):
    """Trim the exposed end of a raised deck with a carved beam."""
    w = inside(f, float(d.row_z(f, level))) - side_gap
    ys = np.linspace(w, -w, 11) if facing > 0 else np.linspace(-w, w, 11)
    path = [deck_point(f, y, level, -.12) for y in ys]
    mb.sweep(path, [(-.05, -.18), (.10, -.18), (.12, .06), (.17, .09), (.17, .15), (-.05, .15)], "blue_paint")
    mb.tube([p + vec(.12 * facing, 0, -.02) for p in path], .035, "gilt", n=5)


def balustrade(mb, f, level, height=.95, gaps=(), mat="cream_paint", inset=.0):
    """Run a rail across the deck, leaving each pair of y positions open for a
    ladder."""
    w = inside(f, float(d.row_z(f, level)) + .6) - inset
    edges = [-w] + [g for pair in sorted(gaps) for g in pair] + [w]
    for a, b in zip(edges[::2], edges[1::2]):
        n = max(2, int((b - a) / .34) + 1)
        for i, y in enumerate(np.linspace(a + .06, b - .06, n)):
            p = deck_point(f, y, level)
            if i in (0, n - 1):
                mb.box(p + [0, 0, height / 2], (.13, .13, height), "oak")
            else:
                r = .042
                mb.lathe([(r, 0), (r * .6, .12), (r * 1.2, .34), (r * .6, .62), (r, height)], mat, Frame(p), n=6, caps=False)
        path = [deck_point(f, y, level, height + .03) for y in np.linspace(a, b, 6)]
        mb.sweep(path, [(-.09, -.04), (.09, -.04), (.09, .04), (-.09, .04)], "oak")


def ladder(mb, top, foot, width, rails=True):
    """Build a steep staircase with wooden sides and rope handrails."""
    top, foot = np.array(top, float), np.array(foot, float)
    run = top - foot
    across = unit(np.cross((0, 0, 1), run))
    fr = Frame.along((top + foot) / 2, run)
    for s in (-1, 1):
        mb.box((0, s * width / 2, 0), (np.linalg.norm(run) + .1, .05, .24), "oak", fr)
        if rails:
            for e in (top + vec(0, 0, .0), foot):
                mb.lathe([(.022, 0), (.022, .85), (.035, .88), (.01, .93)], "iron", Frame(e + across * s * width / 2), n=6)
            mb.tube([foot + across * s * width / 2 + [0, 0, .82], top + across * s * width / 2 + [0, 0, .82]], .022, "hemp_rope", n=5)
    n = max(3, int(run[2] / .25))
    for i in range(1, n):
        p = lerp(foot, top, i / n)
        mb.box((0, 0, 0), (.21, width - .04, .035), "deck", Frame(p, np.cross(across, (0, 0, 1)), across))


def hatch(mb, f, y, level, length, width, kind="grating"):
    """Frame a deck opening and cover it with slats or solid boards."""
    c = deck_point(f, y, level)
    h = .24
    for s in (-1, 1):
        mb.box(c + [0, s * width / 2, h / 2 - .04], (length + .16, .12, h + .08), "oak", bevel=.03)
        mb.box(c + [s * length / 2, 0, h / 2 - .04], (.12, width, h + .08), "oak", bevel=.03)
    q = [(-length / 2, -width / 2), (length / 2, -width / 2), (length / 2, width / 2), (-length / 2, width / 2)]
    mb.add([c + [a, b, h - .02] for a, b in q], [[0, 1, 2, 3]], [[(a / TILE, b / TILE) for a, b in q]], kind)
    if kind == "grating":
        mb.box(c + [0, 0, h - .015], (length, .05, .03), "oak")


def skylight(mb, f, level):
    """Set a skylight into the cabin roof."""
    c = deck_point(f, 0, level)
    mb.box(c + [0, 0, .20], (1.9, 1.35, .42), "oak", bevel=.0)
    for s in (-1, 1):
        a, b = c + [0, s * .62, .42], c + [0, 0, .80]
        up = unit(b - a)
        x = vec(1, 0, 0) * -s
        fr = Frame((a + b) / 2, x, up, np.cross(x, up))
        n = float(np.linalg.norm(b - a))
        mb.box((0, 0, .0), (1.8, n, .05), "glass", fr)
        for i in range(6):
            mb.box((-.88 + i * .352, 0, .03), (.05, n, .06), "gilt" if i in (0, 5) else "cream_paint", fr)
    for s in (-1, 1):
        tri = [c + [s * .88, -.62, .41], c + [s * .88, .62, .41], c + [s * .88, 0, .80]]
        mb.add(tri, [[0, 1, 2] if s > 0 else [2, 1, 0]], [[(0, 0), (.6, 0), (.3, .2)]], "oak")
    mb.box(c + [0, 0, .82], (1.95, .10, .07), "gilt")


def gangways(mb):
    """Connect the raised decks at the bow and stern with walkways along the sides."""
    m = mb.mark()
    fs = np.linspace(d.QD_FRONT, d.FC_BACK, 11)
    rows = []
    for f in fs:
        z = float(d.row_z(f, d.QUARTER_DECK)) + .02
        w = inside(f, z) + .05
        rows.append([(f, w - 1.25, z), (f, w, z)])
    rows = np.array(rows)
    mb.grid(rows, rows[..., :2] / TILE, "deck")
    mb.grid(rows - [0, 0, .12], None, "cream_paint", flip=True)
    mb.sweep(rows[:, 0] - [0, 0, .06], [(-.09, -.12), (.03, -.12), (.03, .08), (-.09, .08)], "blue_paint")
    for f in fs[1:-1]:
        z = float(d.row_z(f, d.QUARTER_DECK)) - .12
        w = inside(f, z)
        mb.tube(spline([(f, w - 1.1, z - .05), (f, w - .4, z - .22), (f, w - .02, z - .85)], 6), .07, "oak", n=6)
    # Support the inner rope handrail on iron posts.
    for i in range(1, len(fs) - 1, 1):
        mb.lathe([(.02, 0), (.02, .86), (.034, .90), (.01, .94)], "iron", Frame(rows[i, 0] + [0, .05, 0]), n=5)
    for h in (.45, .84):
        mb.tube(rows[:, 0] + [0, .05, h], .016, "hemp_rope", n=4)
    mb.mirror(m)


def hammock_nettings(mb):
    """Line the rail with bundles of hammocks for cover."""
    m = mb.mark()
    for z0, f0, f1, h in ((d.TOP_WAIST + .08, d.QD_FRONT + .95, d.FC_BACK - .75, .62), (d.TOP_QD + .08, d.POOP_FRONT + .5, d.QD_FRONT - .1, .34)):
        fs = np.linspace(f0, f1, int((f1 - f0) / .55))
        rng = np.random.default_rng(4)
        path = [d.side_point(f, z0, -THICK / 2) + [0, 0, .02 + rng.uniform(-.015, .02)] for f in fs]
        ring = [(-.17, 0), (.17, 0), (.20, h * .55), (.12, h * .95), (0, h * 1.02), (-.12, h * .95), (-.20, h * .55)]
        mb.sweep(path, ring, "hammocks")
        for f in fs[::4]:
            for s in (-1, 1):
                p = d.side_point(f, z0, -THICK / 2 + s * .23)
                mb.box(p + [0, 0, h * .45], (.035, .03, h * 1.05), "iron")
    mb.mirror(m)


# -- fittings ---------------------------------------------------------------------

def pins(mb, a, b, height, count, mat="oak"):
    """Fit a rail with pins for tying off ropes and return their positions."""
    a, b = np.array(a, float), np.array(b, float)
    fr = Frame.along((a + b) / 2 + [0, 0, height], b - a)
    mb.box((0, 0, 0), (np.linalg.norm(b - a), .16, .09), mat, fr, bevel=.025)
    out = []
    for i in range(count):
        p = lerp(a, b, (i + .5) / count) + [0, 0, height]
        mb.lathe([(.016, -.20), (.018, .04), (.030, .09), (.026, .17), (.012, .20)], "pine", Frame(p), n=5)
        out.append(p + [0, 0, .06])
    return out


def fife_rail(mb, mast, level, half_width, depth):
    """Surround the mast base with rails and return the positions where ropes can be
    tied."""
    f = d.mast_f(mast, float(d.row_z(d.MASTS[mast]["f"], level)))
    c = [deck_point(f - depth, half_width, level), deck_point(f - depth, -half_width, level),
         deck_point(f + depth * .8, half_width, level), deck_point(f + depth * .8, -half_width, level)]
    for p in c:
        mb.box(p + [0, 0, .50], (.18, .18, 1.0), "oak", bevel=.03)
        mb.lathe([(.09, 0), (.11, .04), (.06, .10), (.02, .13)], "gilt", Frame(p + [0, 0, 1.0]), n=8)
    out = pins(mb, c[0], c[1], .84, 8)
    out += pins(mb, c[0], c[2], .84, 5) + pins(mb, c[1], c[3], .84, 5)
    # Fit a wooden ring around the opening for the mast.
    base = deck_point(f, 0, level)
    r = d.MASTS[mast]["sections"][0][2]
    mb.lathe([(r * 1.7, -.05), (r * 1.65, .10), (r * 1.25, .22), (r * .9, .24)], "black_paint", Frame(base), n=14)
    return out


def side_pin_rail(mb, f0, f1, level, count):
    """Return the pin positions after fitting rails inside the raised sides of the
    ship."""
    out = {}
    for s in (1, -1):
        a, b = (vec(f, s * (inside(f, float(d.row_z(f, level)) + .9) - .10), float(d.row_z(f, level))) for f in (f0, f1))
        out[s] = pins(mb, a, b, 1.02, count)
    return out


def capstan(mb, f, level):
    c = deck_point(f, 0, level)
    mb.lathe([(.80, -.03), (.80, .07), (.66, .09)], "oak", Frame(c), n=16)
    mb.lathe([(.44, .08), (.30, .30), (.27, .60), (.34, .82)], "oak", Frame(c), n=12)
    for i in range(6):
        a = i * math.pi / 3
        x = vec(math.cos(a), math.sin(a), 0)
        fr = Frame(c, x, np.cross((0, 0, 1), x))
        mb.box((.36, 0, .44), (.17, .13, .74), "oak", fr, bevel=.03)
    mb.lathe([(.60, .82), (.64, .86), (.64, 1.04), (.60, 1.08), (.20, 1.13), (.10, 1.14)], "red_paint", Frame(c), n=18)
    mb.lathe([(.65, .93), (.66, .95), (.65, .97)], "gilt", Frame(c), n=18, caps=False)
    for i in range(12):
        a = i * math.pi / 6
        x = vec(math.cos(a), math.sin(a), 0)
        mb.box((.645, 0, .95), (.02, .09, .09), "dark", Frame(c, x, np.cross((0, 0, 1), x)))


def belfry(mb, f, level):
    """Build a shelter for the ship's bell and return its hanging point."""
    c = deck_point(f, 0, level)
    for s in (-1, 1):
        mb.lathe([(.10, 0), (.10, .1), (.065, .16), (.09, .6), (.06, 1.3), (.10, 1.42), (.10, 1.55)], "cream_paint", Frame(c + [0, s * .55, 0]), n=10)
        scroll(mb, Frame(c + [0, s * .78, 1.42], (0, s, 0), (0, 0, 1), (s, 0, 0)), .34, hand=-1, width=.12, tail=0)
    arch = [c + vec(0, y, 1.60 + .42 * math.cos(y / .72 * math.pi / 2) ** 1.0) for y in np.linspace(-.72, .72, 15)]
    mb.sweep(arch, [(-.26, -.05), (.26, -.05), (.26, .05), (-.26, .05)], "blue_paint", up=(0, 0, 1))
    for s in (-1, 1):
        mb.tube([p + vec(s * .26, 0, 0) for p in arch], .035, "gilt", n=6)
    mb.lathe([(.10, 0), (.05, .10), (.09, .2), (.03, .32), (.01, .5)], "gilt", Frame(c + [0, 0, 2.06]), n=8)
    mb.box(c + [0, 0, 1.52], (.09, 1.2, .09), "oak")
    return c + vec(0, 0, 1.48)


def bell():
    mb = Mesh()
    mb.lathe([(.03, 0), (.05, -.02), (.10, -.05), (.125, -.12), (.14, -.24), (.17, -.33), (.215, -.40), (.20, -.41), (.10, -.28)][::-1], "bronze", n=14)
    mb.tube([(0, 0, -.1), (0, 0, -.44)], .018, "iron", n=6)
    mb.ball((0, 0, -.44), .035, "iron", n=8, m=5)
    return mb


def wheel():
    """Return the paired steering wheels with their axle along x through the origin."""
    mb = Mesh()
    axle = Frame((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))
    mb.lathe([(.05, -.80), (.05, -.42), (.15, -.40), (.15, .40), (.05, .42), (.05, .80)], "oak", axle, n=12)
    for x in (-.52, .52):
        fr = Frame((x, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))
        for r, w in ((.62, .055), (.40, .035)):
            a = np.linspace(0, 2 * math.pi, 25)
            ring = fr(np.stack([r * np.cos(a), r * np.sin(a), 0 * a], -1))
            pr = np.array([(-w, -w * .8), (w, -w * .8), (w, w * .8), (-w, w * .8)])
            pts = np.array([[p + unit(p - fr.o) * q[1] + fr.r[2] * q[0] for q in np.vstack([pr, pr[:1]])] for p in ring])
            mb.grid(pts, None, "oak", flip=True)
        for s in (-1, 1):
            mb.lathe([(.60, s * .05), (.64, s * .052)][::s], "gilt", fr, n=24, caps=False)
        for i in range(10):
            a = i * math.pi / 5
            q = vec(math.cos(a), math.sin(a), 0)
            z = q @ fr.r
            f2 = Frame(fr.o, np.cross((1, 0, 0), z), (1, 0, 0), z)
            mb.lathe([(.032, .08), (.020, .20), (.032, .34), (.018, .52), (.030, .62), (.022, .70), (.036, .82), (.012, .90)], "oak", f2, n=6)
        mb.lathe([(.12, -.06), (.13, 0), (.12, .06)], "gilt", fr, n=12)
    return mb


def wheel_stand(mb, c):
    """Support the steering wheels on two posts with the axle at `c`."""
    for x in (-.70, .70, 0):
        h = c[2] - float(d.deck_z(c[0] + x, 0, d.QUARTER_DECK))
        if x:
            mb.prism([(-.24, 0), (.24, 0), (.11, h), (.08, h + .12), (-.08, h + .12), (-.11, h)], -.05, .05, "oak",
                     (c[0] + x, 0, c[2] - h), a=0, b=1, c=2)


def binnacle(mb, f, level):
    c = deck_point(f, 0, level)
    mb.box(c + [0, 0, .5], (.50, 1.15, 1.0), "oak", bevel=.0)
    mb.box(c + [0, 0, 1.03], (.60, 1.25, .07), "oak", bevel=.02)
    for y in (-.36, 0, .36):
        q = [(-.255, y + .14, .55), (-.255, y - .14, .55), (-.255, y - .14, .9), (-.255, y + .14, .9)]
        mb.add([c + p for p in q], [[0, 1, 2, 3]], [[(0, 0), (.1, 0), (.1, .1), (0, .1)]], "lantern_glass" if y == 0 else "glass")
    mb.lathe([(.10, 0), (.12, .04), (.08, .16), (.03, .24)], "bronze", Frame(c + [0, 0, 1.06]), n=10)


def chimney(mb, f, y, level):
    c = deck_point(f, y, level)
    mb.box(c + [0, 0, .35], (.62, .62, .75), "iron", bevel=.03)
    mb.lathe([(.19, .7), (.19, 1.25), (.24, 1.27), (.24, 1.36)], "iron", Frame(c), n=10)
    mb.tube([c + [0, 0, 1.3], c + [.02, 0, 1.45], c + [.2, 0, 1.56], c + [.46, 0, 1.56]], [.21, .21, .21, .23], "iron", n=10)


def bulkhead(mb, f, low, high, facing=1):
    """Enclose the space beneath a raised deck with a panelled wall, windows and
    doors."""
    n = 13
    w0, w1 = inside(f, float(d.row_z(f, low)) + .2), inside(f, float(d.row_z(f, high)) - .1)
    pts = []
    for t in np.linspace(0, 1, 5):
        pts.append([lerp(deck_point(f, w0 * s, low), deck_point(f, w1 * s, high, -.12), t) for s in np.linspace(-1, 1, n)])
    mb.grid(pts, None, "blue_paint", flip=facing > 0)
    mb.grid(np.array(pts) - [facing * .06, 0, 0], None, "cream_paint", flip=facing < 0)
    from .stern import window
    for y in (-3.05, -2.1, 2.1, 3.05):
        c = deck_point(f, y, low, 1.12)
        window(mb, Frame(c + [facing * .02, 0, 0], (0, facing, 0), (0, 0, 1), (facing, 0, 0)), .62, .92)
    for y in (-1.02, 1.02):
        c = deck_point(f + facing * .03, y, low, .90)
        mb.box(c, (.07, .80, 1.72), "oak")
        for h in (-.42, .34):
            mb.box(c + [facing * .035, 0, h], (.03, .56, .58), "red_paint")
        for s in (-1, 1):
            mb.box(c + [facing * .02, s * .45, .02], (.10, .09, 1.82), "gilt")
        mb.box(c + [facing * .03, 0, .92], (.13, 1.05, .10), "gilt")
        mb.ball(c + [facing * .07, .30, -.02], .035, "bronze", n=6, m=4)
    for y in (-3.6, -2.58, -1.56, 0, 1.56, 2.58, 3.6):
        if abs(y) < w1:
            c = deck_point(f + facing * .04, y, low, .95)
            mb.box(c, (.12, .15, 1.9), "gilt" if abs(y) != 1.56 else "cream_paint", bevel=.03)


# -- boats -------------------------------------------------------------------------

def boat(length, beam, depth, colour, oars=4):
    """Build an open boat for rowing, centred on the midpoint of its bottom beam."""
    mb = Mesh()
    us, vs = np.linspace(-1, 1, 19), np.linspace(0, 1, 8)

    def skin(shrink):
        pts = np.zeros((len(us), len(vs), 3))
        for i, u in enumerate(us):
            wide = (1 - max(u, 0) ** 2.6) ** .75 * (1 - .42 * max(-u, 0) ** 2.2)
            low, top = .30 * depth * max(abs(u) - .55, 0) / .45 * (1.3 if u > 0 else .6), depth * (1 + .30 * u * u)
            for j, v in enumerate(vs):
                y = beam / 2 * wide * (1 - (1 - v) ** 2.3) ** .62
                pts[i, j] = u * length / 2 * (1 + .05 * v * (u > 0)), max(y - shrink, .015), lerp(low, top, v) + shrink * (1 - v)
        return pts

    m = mb.mark()
    out, inn = skin(0), skin(.05)
    mb.grid(out, None, lambda i, j: colour if j >= 5 else "cream_paint", flip=True)
    mb.grid(inn, None, "oak", flip=False)
    edge = (out[:, -1] + inn[:, -1]) / 2
    mb.sweep(edge, [(-.05, -.05), (.06, -.05), (.06, .03), (-.05, .03)], "oak")
    mb.tube(out[:, 5] + [0, .012, 0], .025, "gilt", n=4)
    mb.mirror(m)

    # Close the stern, fit the bow and bottom timbers and add benches.
    ring = [tuple(p) for p in out[0]] + [(p[0], -p[1], p[2]) for p in out[0][::-1]]
    mb.add(ring, [list(range(len(ring)))[::-1]], [[(p[1] / 2, p[2] / 2) for p in ring[::-1]]], colour)
    ring = [(p[0] + .06, p[1], p[2]) for p in ring]
    mb.add(ring, [list(range(len(ring)))], [[(p[1] / 2, p[2] / 2) for p in ring]], "oak")
    keel = np.vstack([out[:, 0] * [1, 0, 1], (out[-1, 3:] * [1, 0, 1])])
    mb.sweep(keel[1:], [(-.035, -.09), (.035, -.09), (.035, .05), (-.035, .05)], "oak")
    for u in (-.62, -.32, -.02, .28, .56):
        i = int((u + 1) / 2 * (len(us) - 1))
        y = inn[i, 5, 1]
        mb.box((us[i] * length / 2, 0, inn[i, 5, 2]), (.24, 2 * y, .04), "deck")
    for k in range(oars):
        y = (k - (oars - 1) / 2) * .13
        a, b = vec(-length * .36, y, depth * .92), vec(length * .34, y * 1.2, depth * .98)
        mb.tube([a, lerp(a, b, .7), lerp(a, b, .76), b], [.025, .028, .03, .05], "pine", n=5, squash=1)
    return mb


def boat_chocks(mb, f, y, length, level_z):
    for x in (-.28, .28):
        c = vec(f + x * length, y, level_z)
        mb.prism([(-.8, 0), (.8, 0), (.72, .30), (.35, .10), (-.35, .10), (-.72, .30)], -.07, .07, "oak", c, a=0, b=1, c=2)


# -- guns --------------------------------------------------------------------------

def barrel(length, bore, mat):
    """Return the barrel pointing along +x and the distance to its open end. The pins
    it tilts on, called trunnions, meet the origin."""
    mb = Mesh()
    k = bore / .074
    m, b = length * .60, -length * .40
    s = lambda t: lerp(b, m, t)
    prof = [(.012, s(-.085)), (.055 * k, s(-.075)), (.060 * k, s(-.045)), (.030 * k, s(-.022)), (.15 * k, s(-.012)), (.255 * k, s(0)),
            (.268 * k, s(.012)), (.268 * k, s(.035)), (.245 * k, s(.045)), (.232 * k, s(.22)), (.246 * k, s(.225)), (.246 * k, s(.245)),
            (.215 * k, s(.25)), (.196 * k, s(.47)), (.208 * k, s(.475)), (.208 * k, s(.49)), (.182 * k, s(.495)), (.145 * k, s(.90)),
            (.162 * k, s(.905)), (.160 * k, s(.92)), (.152 * k, s(.93)), (.185 * k, s(.975)), (.172 * k, s(1)), (bore * 1.05, s(1.0)),
            (bore, s(.985)), (bore * .9, s(.80))]
    fr = Frame((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))
    mb.lathe(prof[:-2], mat, fr, n=12, caps=False)
    mb.lathe(prof[-3:], "dark", fr, n=12, caps=False)
    a = np.arange(12) / 12 * 2 * math.pi
    mb.add(fr(np.stack([bore * np.cos(a), bore * np.sin(a), 0 * a + s(.82)], -1)), [list(range(12))], [[(0, 0)] * 12], "dark")
    mb.lathe([(.075 * k, -.36 * k), (.075 * k, .36 * k)], mat, Frame((0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0)), n=10)
    return mb, m


def carriage(length, bore, height, plain=False):
    """Build a wheeled gun carriage with the barrel pivot `height` metres above deck
    at the origin. Use `plain` for guns mostly hidden inside the hull."""
    mb = Mesh()
    k = bore / .074
    h = height
    r = min(.19 * k, h * .24)
    base = -h + r * 1.1
    for s in (-1, 1):
        # Shape the sides in steps to support the barrel.
        x0, x1 = -length * .43, length * .20
        step = lambda t: lerp(-.01, base + .10, t)
        ring = [(x0, base), (x1, base), (x1, -.02), (x1 - .05, .06 * k), (-.12, .06 * k), (-.13, step(.18)), (x0 * .42, step(.18)),
                (x0 * .43, step(.40)), (x0 * .66, step(.40)), (x0 * .67, step(.62)), (x0 * .86, step(.62)), (x0 * .87, step(.85)), (x0, step(.85))]
        mb.prism(ring[::-1], -.065 * k, .065 * k, "red_paint", (0, s * .285 * k, 0), a=1, b=0, c=2)
        for x in (x0 * .78, x1 * .70):
            mb.lathe([(r, -.06 * k), (r, .06 * k)], "oak", Frame((x, s * .43 * k, -h + r), (0, 0, 1), (1, 0, 0), (0, 1, 0)), n=8 if plain else 12)
            if plain:
                continue
            mb.lathe([(.05 * k, .05 * k), (.045 * k, .10 * k)] if s > 0 else [(.045 * k, -.10 * k), (.05 * k, -.05 * k)], "iron",
                     Frame((x, s * .43 * k, -h + r), (0, 0, 1), (1, 0, 0), (0, 1, 0)), n=8)
        # Hold the pivot pin down with an iron strap.
        if not plain:
            mb.tube([(-.13 * k, s * .285 * k, .03 * k), (-.07 * k, s * .285 * k, .085 * k), (.07 * k, s * .285 * k, .085 * k), (.13 * k, s * .285 * k, .03 * k)],
                    .022 * k, "iron", n=5, squash=2.2)
    for x in (-length * .43 * .78, length * .20 * .70):
        mb.box((x, 0, -h + r), (.13 * k, .80 * k, .12 * k), "oak")
    mb.box((-length * .19, 0, base + .05), (length * .40, .46 * k, .08), "oak")
    # Prop up the rear of the barrel with a wedge.
    y = .10 * k
    q = -.268 * k
    mb.prism([(-length * .40, base + .09), (-length * .18, base + .09), (-length * .18, q - .03), (-length * .40, q - .0)][::-1], -y, y, "pine",
             a=1, b=0, c=2)
    return mb


# Each deck sets barrel length, bore radius, material and projection beyond the hull.
GUNS = {
    "Lower": (2.90, .074, "iron", .82),
    "Upper": (2.60, .062, "iron", .74),
    "Quarter": (1.75, .056, "bronze", .42),
    "Forecastle": (1.75, .056, "bronze", .42),
}


def port_lid(width, height):
    """Build a cover for a gun opening, hanging from its top hinge at the origin and
    facing +x."""
    mb = Mesh()
    w, h = width - .03, height - .03
    mb.box((.0, 0, -h / 2), (.05, w, h), "yellow_paint")
    q = [(-.027, w / 2, -h), (-.027, -w / 2, -h), (-.027, -w / 2, 0), (-.027, w / 2, 0)]
    mb.add(q, [[0, 1, 2, 3]], [[(0, 0), (.4, 0), (.4, .4), (0, .4)]], "red_paint")
    mb.box((-.05, 0, -h / 2), (.05, w - .16, h - .16), "red_paint")
    for s in (-1, 1):
        mb.box((.035, s * w * .28, -h * .42), (.025, .07, h * .84), "iron")
        mb.lathe([(.035, -.06), (.035, .06)], "iron", Frame((.03, s * w * .28, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0)), n=8)
    return mb
