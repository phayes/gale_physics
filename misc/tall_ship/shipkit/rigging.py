"""Add the standing rigging that supports the masts and the running rigging that
controls the yards and sails. Each rope has a path, a radius and named attachments
for the simulation."""

import math

import numpy as np

from . import design as d, sails, spars
from .hull import THICK
from .kit import Frame, Mesh, lerp, spline, unit, vec
from .spars import BOOM, GAFF, bowsprit_point, crosstree_end, mast_point, striker, spritsail_point, swung_spar, top_edge, yard_point

SIDES = ((1, "Port"), (-1, "Starboard"))


def sag(a, b, drop, n=8):
    """Sample a rope between `a` and `b` with a midpoint `drop` metres below the
    straight line."""
    t = np.linspace(0, 1, n)[:, None]
    return lerp(np.asarray(a, float), np.asarray(b, float), t) - 4 * drop * t * (1 - t) * [0, 0, 1]


def bow(a, b, drop, push, n=9):
    """Curve a hanging rope around a full sail by shifting its middle `push` metres
    towards starboard."""
    t = np.linspace(0, 1, n)[:, None]
    return sag(a, b, drop, n) - push * np.sin(np.pi * t) * [0, 1, 0]


def chain(*parts):
    """Connect rope sections, keeping a shared endpoint only once."""
    out = [np.asarray(parts[0], float)]
    for p in parts[1:]:
        p = np.asarray(p, float)
        out.append(p[1:] if np.linalg.norm(p[0] - out[-1][-1]) < 1e-6 else p)
    return np.vstack(out)


def rope(b, name, pts, radius, kind, start, end, sides=5, via=()):
    """Run a rope between two named parts. List intermediate guides in `via` as pairs
    of point index and object name."""
    pts = np.asarray(pts, float)
    mb = Mesh()
    mb.tube(pts, radius, "tarred_rope" if kind == "standing" else "hemp_rope", n=sides, tile=max(radius * 8, .12))
    # Keep the rope as a separate object so the simulation can move it.
    b.scene.solid(f"Rope_{name}", mb, "Standing_Rigging" if kind == "standing" else "Running_Rigging", pts[0], sharp=0)
    b.ropes.append(dict(object=f"Rope_{name}", kind=kind, radius=radius, points=pts, start=start, end=end,
                        via=[dict(point=int(i), object=o) for i, o in via]))
    return pts


class Fittings:
    """Reuse the same pulley blocks, rope tensioners and coils wherever they occur on
    the ship."""

    def __init__(self, b):
        self.b, self.count = b, {}
        s = b.scene

        # Enclose the pulley in a rounded wooden block with a rope loop.
        mb = Mesh()
        mb.ball((0, 0, 0), .5, "oak", n=8, m=5, squash=(.62, .42, 1))
        mb.tube([(.33 * math.sin(a), 0, .54 * math.cos(a)) for a in np.linspace(0, 2 * math.pi, 9)], .05, "tarred_rope", n=3, caps=False)
        mb.box((0, 0, 0), (.30, .46, .16), "dark")
        self.block_mesh = mb.data("Block", s.materials)

        # Deadeyes are paired discs linked by a cord that tightens the supporting rope.
        mb = Mesh()
        for z in (.13, .87):
            fr = Frame((0, 0, z), (1, 0, 0), (0, 0, -1), (0, 1, 0))
            mb.lathe([(.075, -.055), (.13, -.03), (.13, .03), (.075, .055)], "black_paint", fr, n=9)
        for i in range(3):
            q = (i - 1) * .055
            for y in (-.062, .062):
                mb.tube([(q, y, .16), (q + (.02 if y > 0 else -.02), y, .84)], .014, "hemp_rope", n=3, caps=False)
        self.deadeye_mesh = mb.data("Deadeyes", s.materials)

        # Wind the spare length of rope into a hanging coil.
        mb = Mesh()
        for k, (r, y) in enumerate(((.17, .03), (.15, .065), (.185, .095))):
            a = np.linspace(0, 2 * math.pi, 11)
            mb.tube([(r * .62 * math.sin(q), y, -.24 + r * 1.55 * math.cos(q)) for q in a], .021, "hemp_rope", n=4, caps=False)
        mb.box((0, .06, -.02), (.08, .10, .11), "hemp_rope")
        self.coil_mesh = mb.data("Coil", s.materials)

    def _put(self, kind, data, group, origin, frame):
        self.count[kind] = self.count.get(kind, 0) + 1
        return self.b.scene.place(f"{kind}_{self.count[kind]:03d}", data, group, origin, frame)

    def block(self, at, along, size=.28):
        """Place a pulley block with its long axis pointing `along`."""
        z = unit(along)
        fr = Frame.along((0, 0, 0), np.cross((0, 1, 0), z) if abs(z[1]) < .9 else np.cross((1, 0, 0), z), z)
        fr = Frame((0, 0, 0), fr.r[0], np.cross(z, fr.r[0]), z)
        ob = self._put("Block", self.block_mesh, "Blocks", at, fr)
        ob.scale = (size,) * 3

    def deadeyes(self, foot, head, size=1.0):
        """Place a pair of deadeyes at `foot` pointing towards `head`, scaled by
        `size`. Return the name for attaching a rope."""
        z = unit(np.asarray(head) - foot)
        x = unit(vec(1, 0, 0) - z * z[0])
        ob = self._put("Deadeyes", self.deadeye_mesh, "Blocks", foot, Frame(foot, x, np.cross(z, x), z))
        ob.scale = (size,) * 3
        return ob.name

    def coil(self, pin, toward):
        """Hang the coil on the side of the pin facing `toward`."""
        y = unit(vec(toward[0], toward[1], 0))
        self._put("Coil", self.coil_mesh, "Coils", np.asarray(pin) - [0, 0, .06], Frame(pin, np.cross(y, (0, 0, 1)), y, (0, 0, 1)))


# -- making ropes fast -----------------------------------------------------------------------

def belay(b, fit, key):
    """Return the next pin for tying off a rope. Reuse pins once the rail is full,
    adding a coil only on first use."""
    place = b.pins[key]
    used = b.pins.setdefault(("used", key), 0)
    b.pins["used", key] = used + 1
    pin = place[used % len(place)]
    if used < len(place):
        if isinstance(key, tuple):
            fit.coil(pin, (0, -key[1]))
        else:
            fit.coil(pin, (-1, 0) if used < 8 else (0, 1 if used < 13 else -1))
    return pin


# -- shrouds, backstays and ratlines --------------------------------------------------------

# Each shelf has a height, front and rear positions, width and two rope counts
# for the lower mast and the section above it.
CHANNELS = {
    "Fore": (5.20, 16.7, 9.6, .78, 7, 5), "Main": (5.20, -2.3, -12.6, .80, 8, 5), "Mizzen": (7.02, -15.6, -19.75, .80, 5, 4),
}


def channel_spots(mast):
    """Find positions for side and rear support ropes that avoid the upper gun
    openings."""
    z0, f0, f1, _, n, _ = CHANNELS[mast]
    spots, f = [], f0 - .25
    busy = [q for p in ("Quarter", "Forecastle") for q in d.PORTS[p]["at"]]
    while len(spots) < n + 3 and f > f1:
        if all(abs(f - q) > .52 for q in busy):
            spots.append(f)
            f -= .80 if mast != "Mizzen" else .56
        else:
            f -= .06
    return spots[:n], spots[n:]


def shrouds(b, fit):
    trim = Mesh()
    for mast in d.MASTS:
        z0, f0, f1, wide, _, nt = CHANNELS[mast]
        m = d.MASTS[mast]
        spots, back = channel_spots(mast)
        lower, topm, tgm = f"Mast_{mast}_Lower", f"Mast_{mast}_Topmast", f"Mast_{mast}_Topgallant"
        out = lambda f, side: d.side_point(f, z0, 0, side) + vec(0, side * wide, 0)

        # A shelf called the channel holds the side supports, or shrouds, away from the
        # hull.
        start = trim.mark()
        fs = np.linspace(f0, f1, 9)
        rows = np.array([[d.side_point(f, z0, -.03), out(f, 1) + vec(0, .06, 0)] for f in fs])
        trim.grid(rows + [0, 0, .06], None, "black_paint", flip=True)
        trim.grid(rows - [0, 0, .06], None, "black_paint", flip=False)
        trim.sweep(rows[:, 1], [(-.05, -.06), (.03, -.06), (.03, .06), (-.05, .06)], "black_paint")
        for k, fl in ((0, False), (-1, True)):
            q = [rows[k, 0] + [0, 0, .06], rows[k, 1] + [0, 0, .06], rows[k, 1] - [0, 0, .06], rows[k, 0] - [0, 0, .06]]
            trim.add(q, [[0, 1, 2, 3] if fl else [3, 2, 1, 0]], [[(0, 0), (.3, 0), (.3, .1), (0, .1)]], "black_paint")
        for f in np.linspace(f0 - .3, f1 + .3, 5):
            a, c = d.side_point(f, z0 - .55, 0), out(f, 1) - vec(0, .15, .06)
            trim.tube(spline([a, lerp(a, c, .5) - vec(0, -.08, .12), c], 5), .05, "black_paint", n=5)
        # Anchor the tensioners to the thick band of planking below with iron links.
        for f in spots + back:
            foot, low = f + .05 * np.sign(f), z0 - 1.55 if mast != "Mizzen" else z0 - 1.3
            for q in d.PORTS["Upper"]["at"]:
                if abs(foot - q) < .62:
                    foot = q + (.62 if foot > q else -.62)
            trim.tube([out(f, 1), d.side_point(foot, low, .05)], .024, "iron", n=5)
        trim.mirror(start)

        for side, tag in SIDES:
            # Run shrouds from the shelf to the lower mast.
            feet, heads = [], []
            for i, f in enumerate(spots):
                a = out(f, side)
                h = mast_point(mast, m["top"] - .36 + .03 * i, 0, side * .90, .10 - .11 * i)
                p = a + unit(h - a) * 1.0
                eye = fit.deadeyes(a, h)
                rope(b, f"Shroud_{mast}_{tag}_{i + 1}", [p, h], .034, "standing", eye, lower)
                feet.append(p)
                heads.append(h)
            ratlines(b, f"{mast}_Lower_{tag}", feet, heads, .15, .90)

            # Tie the rear supports for both upper sections to the end of the shelf.
            for i, f in enumerate(back):
                a = out(f, side)
                sec, z, ob = ((1, m["trees"] - .25, topm), (1, m["trees"] - .30, topm), (2, m["sections"][2][1] * .62 + m["trees"] * .38, tgm))[i]
                h = mast_point(mast, z, sec, side * .8, -.5)
                p = a + unit(h - a) * .8
                eye = fit.deadeyes(a, h, .8)
                rope(b, f"Backstay_{mast}_{tag}_{i + 1}", [p, h], .030 if i < 2 else .018, "standing", eye, ob)

            # Brace the platform edge from below where it carries the next set of
            # shrouds.
            feet, heads = [], []
            for i in range(nt):
                e = top_edge(mast, side, .10 - i * (1.45 if mast != "Mizzen" else 1.0) / (nt - 1))
                h = mast_point(mast, m["trees"] - .20, 1, side * .9, -.1 * i)
                p = e + unit(h - e) * .62
                eye = fit.deadeyes(e, h, .62)
                rope(b, f"Topmast_Shroud_{mast}_{tag}_{i + 1}", [p, h], .022, "standing", eye, topm)
                rope(b, f"Futtock_{mast}_{tag}_{i + 1}", [e - [0, 0, .13], mast_point(mast, m["top"] - 2.0, 0, side * .95, .3 - .15 * i)], .020, "standing", f"Top_{mast}", lower)
                feet.append(p)
                heads.append(h)
            ratlines(b, f"{mast}_Topmast_{tag}", feet, heads, .12, .90)

            # Lead the highest shrouds from the upper crossbars.
            for i in range(2):
                e = crosstree_end(mast, side, i)
                h = mast_point(mast, lerp(m["trees"], m["sections"][2][1], .56), 2, side * .8, .2 - .3 * i)
                rope(b, f"Topgallant_Shroud_{mast}_{tag}_{i + 1}", [e, h], .014, "standing", f"Crosstrees_{mast}", tgm)
    b.scene.solid("Channels", trim, "Hull")


def ratlines(b, name, feet, heads, t0, t1):
    """Tie horizontal rope steps, called ratlines, across the shrouds on one side of
    the mast."""
    mb, lines = Mesh(), []
    span = np.linalg.norm(heads[0] - feet[0])
    for t in np.arange(t0, t1, .42 / span):
        z = lerp(feet[0], heads[0], t)[2]
        pts = []
        for a, c in zip(feet, heads):
            s = (z - a[2]) / (c[2] - a[2])
            pts.append(lerp(a, c, s) - [0, 0, .015])
        if np.linalg.norm(pts[0] - pts[-1]) < .35:
            continue
        # Let each step dip between supports.
        line = [pts[0]]
        for p, q in zip(pts[:-1], pts[1:]):
            line += [(p + q) / 2 - [0, 0, .035], q]
        mb.tube(line, .0125, "tarred_rope", n=3, caps=False, tile=.12)
        lines.append(np.array(line))
    b.scene.solid(f"Ratlines_{name}", mb, "Standing_Rigging", lines[0][0], sharp=0)
    b.ratlines = getattr(b, "ratlines", []) + [dict(object=f"Ratlines_{name}", radius=.0125, shrouds=len(feet), lines=lines)]


# -- stays and the bowsprit's rigging ------------------------------------------------------------

def stays(b, fit):
    radius = {"Fore_Topmast_Stay": .034, "Fore_Jib_Stay": .028, "Main_Topmast_Stay": .034, "Mizzen_Stay": .034}
    for name, (up, low, up_ob, low_ob) in sails.stay_lines().items():
        rope(b, name, sag(up, low, .02 * np.linalg.norm(up - low) * .25, 7), radius.get(name, .018), "standing", up_ob, low_ob)

    lower, top_, tg = "Mast_{}_Lower", "Mast_{}_Topmast", "Mast_{}_Topgallant"
    j = d.JIBBOOM["start"] + d.JIBBOOM["length"]
    m = mast_point
    zf = float(d.row_z(15.9, d.FORECASTLE)) + 1.25
    more = [
        ("Fore_Stay", m("Fore", 18.08, 1, 0, 1), bowsprit_point(12.2, 1.0), .046, top_.format("Fore"), "Bowsprit"),
        ("Fore_Preventer_Stay", m("Fore", 17.88, 1, 0, 1), bowsprit_point(11.2, 1.0), .034, top_.format("Fore"), "Bowsprit"),
        ("Fore_Royal_Stay", m("Fore", 42.9, 2, 0, 1), bowsprit_point(j - .15, 1.0), .013, tg.format("Fore"), "Jibboom"),
        ("Main_Stay", m("Main", 20.53, 1, 0, 1), m("Fore", zf, 0, 0, -1), .052, top_.format("Main"), lower.format("Fore")),
        ("Main_Preventer_Stay", m("Main", 20.32, 1, 0, 1), m("Fore", zf - .55, 0, 0, -1), .036, top_.format("Main"), lower.format("Fore")),
        ("Main_Royal_Stay", m("Main", 48.5, 2, 0, 1), m("Fore", 38.0, 2, 0, -1), .013, tg.format("Main"), tg.format("Fore")),
        ("Mizzen_Royal_Stay", m("Mizzen", 37.7, 2, 0, 1), m("Main", 34.6, 1, 0, -1), .012, tg.format("Mizzen"), top_.format("Main")),
    ]
    for name, a, c, r, oa, oc in more:
        rope(b, name, sag(a, c, .006 * np.linalg.norm(a - c), 7), r, "standing", oa, oc)

    # Brace the bowsprit against the bow and spread the ropes with the strut and
    # crossbar.
    top, end = striker()
    for i, (t, foot) in enumerate(((15.2, (25.7, 0, 3.66)), (17.7, (25.95, 0, 3.92)))):
        rope(b, f"Bobstay_{i + 1}", [bowsprit_point(t, -.7), foot], .036, "standing", "Bowsprit", "Hull_Trim")
    for i, t in enumerate((j - 6.0, j - .3)):
        rope(b, f"Martingale_Stay_{i + 1}", [bowsprit_point(t, -1), end + [0, 0, .12 * i]], .016, "standing", "Jibboom", "Dolphin_Striker")
    for side, tag in SIDES:
        rope(b, f"Martingale_Back_{tag}", [end + [0, 0, .06], d.side_point(21.3, 6.1, .02, side)], .016, "standing", "Dolphin_Striker", "Hull_Planking")
        rope(b, f"Bowsprit_Shroud_{tag}", [bowsprit_point(13.9, 0) + vec(0, side * .30, 0), d.side_point(21.6, 5.75, .02, side)], .030, "standing", "Bowsprit", "Hull_Planking")
        for i, t in enumerate((j - 6.0, j - .3)):
            mid = spritsail_point(side * (.70 + .26 * i))
            rope(b, f"Jibboom_Guy_{tag}_{i + 1}", [bowsprit_point(t, 0) + vec(0, side * spars.jib_radius(t), 0), mid, d.side_point(20.3, 6.35, .02, side)], .015, "standing", "Jibboom",
                 "Hull_Planking", via=[(1, "Yard_Spritsail")])
        # Hang a foothold of crossed ropes below the jibboom.
        for i, (a, c) in enumerate(((19.4, 25.6), (25.6, j - .4))):
            pts = sag(bowsprit_point(a, 0) + vec(0, side * .15, 0), bowsprit_point(c, 0) + vec(0, side * .08, 0), .75, 9)
            rope(b, f"Jibboom_Footrope_{tag}_{i + 1}", pts + np.linspace(0, 1, 9)[:, None] * 0 + vec(0, side * .25, 0) * np.sin(np.linspace(0, math.pi, 9))[:, None], .014,
                 "standing", "Jibboom", "Jibboom")


# -- yards ---------------------------------------------------------------------------------------

def yard_ropes(b, fit):
    stay = sails.stay_lines()
    on = lambda name, t: lerp(stay[name][0], stay[name][1], t)
    zs = {k: v[1] for k, v in d.YARDS.items()}
    m = mast_point
    rail = lambda f, z0, side: d.side_point(f, z0, -.25, side)

    # Route each rope that turns a yard through a pulley on a named support and down to
    # a rail.
    lead = {
        "Fore_Course": (lambda s: m("Main", 20.7, 0, 0, 1) + (m("Fore", 7.2, 0, 0, -1) - m("Main", 20.7, 0, 0, 1)) * .33 + vec(0, s * .16, -.15), "Rope_Main_Stay", "Fore"),
        "Fore_Topsail": (lambda s: on("Main_Topmast_Stay", .13) + vec(0, s * .14, -.12), "Rope_Main_Topmast_Stay", None),
        "Fore_Topgallant": (lambda s: on("Main_Topgallant_Stay", .10) + vec(0, s * .10, -.1), "Rope_Main_Topgallant_Stay", None),
        "Fore_Royal": (lambda s: lerp(m("Main", 48.5, 2, 0, 1), m("Fore", 38.0, 2, 0, -1), .17) + vec(0, s * .06, -.06), "Rope_Main_Royal_Stay", None),
        "Main_Course": (lambda s: rail(-19.4, d.TOP_POOP, s) + [0, 0, .16], "Hull_Trim", None),
        "Main_Topsail": (lambda s: rail(-14.2, d.TOP_POOP, s) + [0, 0, .16], "Hull_Trim", None),
        "Main_Topgallant": (lambda s: rail(-13.9, d.TOP_POOP, s) + [0, 0, .16], "Hull_Trim", None),
        "Main_Royal": (lambda s: rail(-13.6, d.TOP_POOP, s) + [0, 0, .16], "Hull_Trim", None),
        "Mizzen_Crossjack": (lambda s: m("Main", 17.6, 0, s, -.6), "Mast_Main_Lower", "Main"),
        "Mizzen_Topsail": (lambda s: m("Main", 24.0, 0, s, -.8), "Mast_Main_Lower", None),
        "Mizzen_Topgallant": (lambda s: m("Main", 34.2, 1, s, -.8), "Mast_Main_Topmast", None),
        "Mizzen_Royal": (lambda s: m("Main", 36.9, 1, s, -.8), "Mast_Main_Topmast", None),
    }
    for name, (mast, z, length, r, section, _) in d.YARDS.items():
        spar = f"Yard_{name}"
        thick = float(np.interp(length, (6, 25), (.011, .021)))
        block = float(np.interp(length, (6, 25), (.17, .34)))
        head = {0: d.MASTS[mast]["sections"][0][1] - .1, 1: d.MASTS[mast]["sections"][1][1] - .1}.get(section, z + (2.4 if "Royal" not in name else 1.15))
        head_ob = {0: f"Mast_{mast}_Lower", 1: f"Mast_{mast}_Topmast", 2: f"Mast_{mast}_Topgallant"}[section]
        for side, tag in SIDES:
            # A brace turns the yard and a lift supports its tip.
            arm = yard_point(name, side * .965, 0, -1.2)
            at, hang, pin = lead[name]
            q = at(side)
            fit.block(arm - unit(arm - q) * block * .6, q - arm, block)
            fit.block(q, arm - q, block)
            pts = np.vstack([[arm], sag(arm - unit(arm - q) * block, q, .018 * np.linalg.norm(arm - q), 9)])
            if pin:
                key = pin if pin == "Main" else ("Fore", side)
                p = belay(b, fit, key)
                rope(b, f"Brace_{name}_{tag}", chain(pts, sag(q, p, .25, 5)), thick, "running", spar, "Deck_Fittings", via=[(len(pts) - 1, hang)])
            else:
                rope(b, f"Brace_{name}_{tag}", pts, thick, "running", spar, hang)
            a = yard_point(name, side * .95, 1.0)
            h = mast_point(mast, head, section, side, 0)
            rope(b, f"Lift_{name}_{tag}", sag(a, h, .012 * np.linalg.norm(a - h), 6), thick * .9, "running", spar, head_ob)
            fit.block(h, a - h, block * .8)

            # Hang a rope below the yard for sailors to stand on while handling canvas.
            s = np.linspace(.94, .05, 10)
            stirrup = np.abs(np.sin(np.linspace(0, 3 * math.pi, 10)))
            drop = np.where((s > .93) | (s < .06), .0, .62 + .16 * stirrup) * float(np.interp(length, (6, 25), (.75, 1.15)))
            pts = [yard_point(name, side * t, 0, -.9) - [0, 0, q] for t, q in zip(s, drop)]
            rope(b, f"Footrope_{name}_{tag}", pts, .013, "standing", spar, spar)

        # Support the yard with fixed slings or a lifting rope called a halyard.
        c = yard_frame_top(name)
        if section == 0:
            rope(b, f"Slings_{name}", [c, vec(c[0] + .1, 0, d.MASTS[mast]["top"] + .02)], .040, "standing", spar, f"Top_{mast}")
        else:
            zh = {1: d.MASTS[mast]["trees"] - .45}.get(section, z + (1.9 if "Royal" not in name else 1.0))
            h, back = mast_point(mast, zh, section, .3, 1.0), mast_point(mast, zh, section, .3, -1.05)
            p = belay(b, fit, mast)

            # Pass the free end through the platform opening behind the mast.
            y = {"Topsail": -.32, "Topgallant": .0, "Royal": .32}[name.split("_")[1]]
            top_z = d.MASTS[mast]["top"]
            down = [vec(d.mast_f(mast, z_) - spars.mast_radius(mast, top_z - 3, 0) - .08, y, z_) for z_ in (top_z + 3.6, top_z - .5)]
            if section == 2:
                z_ = d.MASTS[mast]["sections"][1][1] + .1
                down.insert(0, vec(d.mast_f(mast, z_, 1) - .52, y, z_))
            rope(b, f"Halyard_{name}", chain([c, h, back], [back] + down + [p]), thick * 1.1, "running", spar, "Deck_Fittings",
                 via=[(1, head_ob), (2, head_ob), (2 + len(down), f"Top_{mast}")])
            fit.block(back - [0, 0, .25], (0, 0, 1), block)


def yard_frame_top(name):
    return yard_point(name, 0, 1.0, 0)


# -- sails -----------------------------------------------------------------------------------------

def sail_ropes(b, fit):
    by_name = {s["object"]: s for s in b.sails}
    for name, (yard, below, _, _) in sails.SQUARE.items():
        s = by_name[f"Sail_{name}"]
        p, sail, spar = s["points"], f"Sail_{name}", f"Yard_{yard}"
        mast, length = d.YARDS[yard][0], d.YARDS[yard][2]
        thick = float(np.interp(length, (6, 25), (.011, .021)))
        block = float(np.interp(length, (6, 25), (.15, .30)))
        for side, tag in SIDES:
            corner = p[0 if side > 0 else -1, -1]
            if below:
                # Lead the sheet, which pulls the corner tight, along the lower yard and
                # down the mast.
                a, c = yard_point(below, side * .885, 1.0), yard_point(below, side * .06, -1.3, -.6)
                q = yard_point(below, side * .84, -1.25, -.4)
                pin = belay(b, fit, (mast, side)) if "Royal" not in name else None
                pts = [corner, a, yard_point(below, side * .90, 0, -1.1), q, c]
                via = [(1, f"Yard_{below}")]
                if pin is not None:
                    via.append((4, f"Yard_{below}"))
                    if "Topgallant" in name:
                        # Guide ropes from the upper sails through the platform opening.
                        z_ = d.MASTS[mast]["top"]
                        hole = vec(d.mast_f(mast, z_) - spars.mast_radius(mast, z_ - 3, 0) - .05, side * .38, z_)
                        pts, via = pts + [hole + [0, 0, 2.0], hole], via + [(6, f"Top_{mast}")]
                    pts = chain(pts, sag(pts[-1], pin, .10, 5))
                rope(b, f"Sheet_{name}_{tag}", pts, thick, "running", sail, "Deck_Fittings" if pin is not None else f"Yard_{below}", via=via)
                fit.block(c, (0, 0, 1), block)
            else:
                # Pull the corner aft with the sheet and forward with the tack.
                back, fwd = (3.2, 21.2) if "Fore" in name else (-10.2, 10.2)
                z_back = 5.4 if "Fore" in name else 6.75
                a = d.side_point(back, z_back, .05, side) + [0, 0, .12]
                rope(b, f"Sheet_{name}_{tag}", sag(corner, a, .25 if side < 0 else .7, 9), thick * 1.25, "running", sail, "Hull_Trim")
                fit.block(corner, corner - a, block * 1.2)
                a = cathead(side)[1] - [0, 0, .16] if "Fore" in name else d.side_point(fwd, 5.4, .05, side) + [0, 0, .12]
                rope(b, f"Tack_{name}_{tag}", sag(corner, a, .10 if side > 0 else .4, 9), thick * 1.35, "running", sail, "Catheads" if "Fore" in name else "Hull_Trim")

            # Run a clewline behind the sail to lift the lower corner.
            q = yard_point(yard, side * .28, -.75, -.75)
            rope(b, f"Clewline_{name}_{tag}", behind(p, corner, q, side), thick * .85, "running", sail, spar)
            fit.block(q, corner - q, block * .8)

            # Fit ropes called buntlines to gather the bottom edge from the front.
            for k, u in enumerate((.18, .38) if "Course" in name or "Topsail" in name else (.30,)):
                i = int(round((u if side > 0 else 1 - u) * (sails.NU - 1)))
                n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))[i]
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                n *= np.sign(n[:, :1])
                rows = [*range(sails.NV - 1, 0, -2), 0]
                pts = [p[i, r_] + n[r_] * .06 for r_ in rows]
                top_ = yard_point(yard, (.5 - i / (sails.NU - 1)) * 2 * .91, 1.05, .5)
                rope(b, f"Buntline_{name}_{tag}_{k + 1}", pts + [top_], thick * .7, "running", sail, spar)

    # Hoist each triangular sail along its stay and control its free corner with a rope
    # on either side.
    where = {"Fore_Topmast_Staysail": (18.6, 6.6), "Jib": (20.0, 6.6), "Flying_Jib": (21.0, 6.6), "Main_Topmast_Staysail": (12.8, 6.6),
             "Main_Topgallant_Staysail": (13.9, 6.6), "Mizzen_Staysail": (-14.6, 8.15), "Mizzen_Topmast_Staysail": (-15.6, 8.15), "Mizzen_Topgallant_Staysail": (-16.6, 8.15)}
    for name, (stay, _, t1, _) in sails.STAYSAILS.items():
        up, low, up_ob, _ = sails.stay_lines()[stay]
        s = by_name[f"Sail_{name}"]["points"]
        peak, corner = s[0, -1], s[-1, 0]
        block = .20
        q = up + unit(low - up) * .5 + [0, 0, -.12]
        rope(b, f"Halyard_{name}", [peak, q, up - [0, 0, .15]], .014, "running", f"Sail_{name}", up_ob)
        fit.block(q, up - low, block)
        f, z0 = where[name]
        for side, tag in SIDES:
            a = d.side_point(f, z0, -.2, side) + [0, 0, .12]
            if side < 0:
                rope(b, f"Sheet_{name}_{tag}", sag(corner, a, .02 * np.linalg.norm(corner - a), 8), .017, "running", f"Sail_{name}", "Hull_Trim")
                fit.block(a, (0, 0, 1), block)
    spanker_ropes(b, fit, by_name["Sail_Spanker"]["points"])


def behind(p, corner, q, side):
    """Trace a route behind the sail from its lower corner to the supporting yard."""
    pts = [lerp(corner, q, t) for t in np.linspace(0, 1, 7)]
    flat = p.reshape(-1, 3)
    out = []
    for t, x in zip(np.linspace(0, 1, 7), pts):
        near = flat[np.argmin(np.linalg.norm(flat[:, 1:] - x[1:], axis=1))]
        if 0 < t < 1:
            x = vec(min(x[0], near[0] - .12), x[1], x[2])
        out.append(x)
    return out


def spanker_ropes(b, fit, s):
    peak, gaff_mid, boom_end = swung_spar(GAFF, .97), swung_spar(GAFF, .55), swung_spar(BOOM, .97)
    m = mast_point
    rope(b, "Halyard_Spanker_Peak", [peak + [0, 0, .1], m("Mizzen", 19.2, 0, .2, -1), swung_spar(GAFF, .5) + [0, 0, .12]], .016, "running", "Gaff_Spanker", "Gaff_Spanker",
         via=[(1, "Mast_Mizzen_Lower")])
    fit.block(m("Mizzen", 19.2, 0, .2, -1), (1, 0, -.6), .26)
    rope(b, "Halyard_Spanker_Throat", [swung_spar(GAFF, .02) + [0, 0, .1], m("Mizzen", 16.2, 0, 0, -1.2)], .016, "running", "Gaff_Spanker", "Mast_Mizzen_Lower")
    for side, tag in SIDES:
        a = swung_spar(BOOM, .86)
        rope(b, f"Topping_Lift_{tag}", bow(a, m("Mizzen", 16.2, 0, side, -.6), .3, 2.7 if side < 0 else 0), .015, "running", "Boom_Spanker", "Mast_Mizzen_Lower")
        v = d.side_point(-21.6, d.TOP_POOP, -.2, side) + [0, 0, .12]
        rope(b, f"Vang_{tag}", bow(peak, v, .10 if side > 0 else .4, 1.8 if side < 0 else 0), .015, "running", "Gaff_Spanker", "Hull_Trim")
        q = d.side_point(-23.4, d.TOP_POOP, -.3, side) + [0, 0, .12]
        c = swung_spar(BOOM, .74) - [0, 0, .15]
        rope(b, f"Sheet_Spanker_{tag}", sag(c, q, .06, 5), .018, "running", "Boom_Spanker", "Hull_Trim")
        fit.block(c, q - c, .26)
        fit.block(q, c - q, .26)
    rope(b, "Outhaul_Spanker", [s[-1, 0], boom_end + [0, 0, .12]], .016, "running", "Sail_Spanker", "Boom_Spanker")

    # Run the rope that raises the stern flag between the tips of the gaff and boom.
    flag = next(f for f in b.flags if f["object"] == "Flag_Ensign")["points"]
    end = swung_spar(BOOM, .985) + [0, 0, .09]
    rope(b, "Halyard_Ensign", chain([peak - [0, 0, .05], flag[0, -1], flag[0, 0]], sag(flag[0, 0], end, .05, 6)), .010, "running", "Gaff_Spanker", "Boom_Spanker",
         via=[(1, "Flag_Ensign"), (2, "Flag_Ensign")])


# -- anchors and port lids -----------------------------------------------------------------------------

def anchor():
    """Build an anchor with its ring at the origin, its shaft along -x and its wooden
    crossbar along y."""
    mb = Mesh()
    a = np.linspace(0, 2 * math.pi, 17)
    mb.tube([(.0 + .26 * math.cos(q), 0, .26 * math.sin(q)) for q in a], .038, "iron", n=6, caps=False)
    mb.tube([(-.22, 0, 0), (-.6, 0, 0), (-4.1, 0, 0)], [.085, .10, .15], "iron", n=8)
    mb.sweep([(-.42, -1.75, 0), (-.42, -.6, 0), (-.42, .6, 0), (-.42, 1.75, 0)], [(-.13, -.13), (.13, -.13), (.13, .13), (-.13, .13)], "oak", scale=[.6, 1.1, 1.1, .6])
    for y in (-1.2, -.5, .5, 1.2):
        mb.box((-.42, y, 0), (.30, .07, .30), "iron")
    for s in (-1, 1):
        arm = spline([(-4.12, 0, 0), (-4.02, 0, s * .55), (-3.62, 0, s * 1.08), (-3.10, 0, s * 1.42)], 9)
        mb.tube(arm, np.linspace(.16, .06, 9), "iron", n=7)
        fr = Frame.along(arm[6], arm[7] - arm[5], (0, 1, 0))
        ring = [(-.36, -.02), (.10, -.30), (.42, 0), (.10, .30)]
        mb.prism(ring, -.035, .035, "iron", (0, 0, .06), 1, 2, 0, fr)
    return mb


def cathead(side):
    """Return both ends of the anchor support beam, starting inboard."""
    return d.side_point(19.4, d.TOP_FC - .10, -.9, side), d.side_point(19.4, d.TOP_FC, 0, side) + vec(1.15, side * 1.35, .62)


def anchors(b, fit):
    trim = Mesh()
    data = anchor().data("Anchor", b.scene.materials)
    for side, tag in SIDES:
        # Project a beam called the cathead over the bow to carry the anchor.
        root, tip = cathead(side)
        fr = Frame.along((root + tip) / 2, tip - root)
        trim.box((0, 0, 0), (np.linalg.norm(tip - root), .36, .36), "black_paint", fr, bevel=.05)
        end = Frame.along(tip, tip - root)
        trim.lathe([(.17, 0), (.15, .04), (.08, .07), (.02, .08)], "gilt", Frame(tip, end.r[1], end.r[2], end.r[0]), n=8)
        knee = d.side_point(19.7, 5.3, .02, side)
        trim.tube(spline([knee, lerp(knee, tip, .4) - [0, 0, .12], lerp(root, tip, .82) - [0, 0, .15]], 7), .10, "black_paint", n=6)

        # Suspend the main anchor by its ring and rest one arm on the shelf beside the
        # hull.
        ring = tip - vec(.05, 0, 1.05)
        fluke = d.side_point(15.6, 5.05, 1.05, side)
        fr = Frame.along(ring, ring - fluke)
        roll = Frame(ring, fr.r[0], fr.r[2] * side, np.cross(fr.r[0], fr.r[2] * side))
        b.scene.place(f"Anchor_{tag}", data, "Moving", ring, roll)
        eye = ring + roll.r[0] * .26
        rope(b, f"Cat_Fall_{tag}", [tip - [.05, 0, .15], eye], .030, "running", "Catheads", f"Anchor_{tag}")
        fit.block(ring + [0, 0, .42], (0, 0, 1), .42)
        shank = ring + unit(fluke - ring) * 2.3
        rope(b, f"Shank_Painter_{tag}", [shank, d.side_point(shank[0], 5.5, .02, side)], .028, "running", f"Anchor_{tag}", "Hull_Planking")

        # Lead the anchor cable through its opening in the bow.
        h = d.side_point(20.9, 3.18, .10, side)
        pts = spline([eye, ring + vec(.50, side * .02, -1.1), h + vec(.75, side * .55, -.75), h], 12)
        rope(b, f"Anchor_Cable_{tag}", pts, .075, "running", f"Anchor_{tag}", "Hull_Trim", sides=7)
    b.scene.solid("Catheads", trim, "Hull")


def lid_ropes(b):
    """Hold each raised gun cover open with a rope to the hull above."""
    for deck in ("Lower", "Upper"):
        p = d.PORTS[deck]
        for side, tag in SIDES:
            for i, f in enumerate(p["at"]):
                n = d.side_normal(f, p["head"], side)
                n = unit(vec(n[0], n[1], 0))
                lip = d.side_point(f, p["head"] - .01, .045, side) + n * (p["head"] - p["sill"]) * .92 + [0, 0, .10]
                up = d.side_point(f, p["head"] + .52, .0, side)
                rope(b, f"PortLid_{deck}_{tag}_{i + 1:02d}", [lip, up], .013, "running", f"PortLid_{deck}_{tag}_{i + 1:02d}", "Hull_Planking", sides=4)


def gun_ropes(b):
    """Restrain each exposed gun with a heavy rope to limit its backward travel when
    fired."""
    for c in b.cannons:
        waist = c["deck"] == "Upper" and d.QD_FRONT < c["trunnions"][0] < d.FC_BACK
        if not (waist or c["deck"] in ("Quarter", "Forecastle")):
            continue
        aim, k = c["direction"], c["bore_radius"] / .074
        across = np.cross((0, 0, 1), aim)
        o = c["trunnions"]
        length = np.linalg.norm(c["muzzle"] - o) / .6
        breech = o - aim * length * .432
        wall = np.linalg.norm(c["muzzle"] - o) - {"Upper": .74}.get(c["deck"], .42) - THICK - .02
        ring = lambda s: o + aim * wall + across * s * .72 - [0, 0, .20]
        pts = spline([ring(1), breech + across * .55 * k + aim * .25 - [0, 0, .22], breech + across * .075 * k, breech - across * .075 * k,
                      breech - across * .55 * k + aim * .25 - [0, 0, .22], ring(-1)], 13)
        rope(b, "Breeching_" + c["object"][4:], pts, .032 * k, "running", "Hull_Planking", "Hull_Planking", via=[(6, c["object"])])


def build(b):
    fit = Fittings(b)
    gun_ropes(b)
    shrouds(b, fit)
    stays(b, fit)
    yard_ropes(b, fit)
    sail_ropes(b, fit)
    anchors(b, fit)
    lid_ropes(b)
    b.fittings = fit.count
