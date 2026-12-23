"""Fit the back of the ship with windows, a balcony, projecting side rooms, carved
trim and lanterns."""

import math

import bpy
import numpy as np

from . import design as d
from .carving import baluster, leaf, rosette, scroll, shell, wind_face
from .hull import stern_frame, stern_point, strake, transom_f
from .kit import Frame, Mesh, cached, curve, lerp, smooth, spline, unit, vec

# Window heights bracket the balcony floor, all in metres above water.
LOW_WIN, BALCONY, HIGH_WIN = (5.45, 6.62), 7.02, (7.58, 8.78)
TOP = 9.9
FLAT = [(-.5, -.5), (.35, -.5), (.5, -.2), (.5, .2), (.35, .5), (-.5, .5)]


def moulding(w, h):
    return [(a * w, b * h) for a, b in FLAT]


def window(mb, frame, w, h, bars=(2, 3), trim="gilt"):
    """Set a pane at the frame origin with its width along x and height along y. The
    two bar counts divide it vertically and horizontally."""
    mb.add(frame([(-w / 2, -h / 2, .01), (w / 2, -h / 2, .01), (w / 2, h / 2, .01), (-w / 2, h / 2, .01)]), [[0, 1, 2, 3]],
           [[(0, 0), (.3, 0), (.3, .5), (0, .5)]], "glass")
    for i in range(1, bars[0] + 1):
        mb.box((w * (i / (bars[0] + 1) - .5), 0, .025), (.028, h, .03), "cream_paint", frame)
    for i in range(1, bars[1] + 1):
        mb.box((0, h * (i / (bars[1] + 1) - .5), .025), (w, .028, .03), "cream_paint", frame)
    for s in (-1, 1):
        mb.box((s * (w / 2 + .03), 0, .04), (.07, h + .12, .09), trim, frame)
        mb.box((0, s * (h / 2 + .03), .045), (w + .16, .075, .11), trim, frame)

    # Centre a keystone on the arch.
    arc = [(w * .62 * math.sin(a), h / 2 + .06 + .17 * math.cos(a), .06) for a in np.linspace(-1.45, 1.45, 9)]
    mb.tube(frame(arc), .035, trim, n=5)
    mb.box((0, h / 2 + .22, .08), (.10, .15, .09), trim, frame)


def pilaster(mb, frame, height):
    """Centre a decorative upright between windows at the frame origin."""
    h = height / 2
    mb.box((0, 0, .05), (.13, height * .86, .10), "gilt", frame, bevel=.03)
    for y, s in ((-h * .92, 1.4), (h * .90, 1.6)):
        mb.box((0, y, .07), (.13 * s, height * .07, .15), "gilt", frame)
    leaf(mb, Frame(frame((0, h * .55, .10)), frame.r[1], -frame.r[0], frame.r[2]), height * .16, .17, .35)
    for k in (-.55, -.1):
        mb.ball(frame((0, h * k, .10)), .045, "gilt", n=6, m=4)


def cross_band(mb, z, width, height, mat, reach=1.0, out=0.0):
    """Follow the curve of the stern with a horizontal strip of trim."""
    path = []
    for s in np.linspace(-reach, reach, 17):
        path.append(stern_point(z, s, out))
    # Reflect the profile and reverse the point order to keep the faces pointing out.
    mb.sweep(path, [(-a, b) for a, b in reversed(moulding(width * 2, height))], mat)


def outline(z, t, bulge=1.0):
    """Trace the projecting side room, called a quarter gallery, from its front
    (`t=0`) to the stern (`t=1`)."""
    depth = float(curve([3.9, 4.5, 5.0, 5.25, 8.95, 9.25, 9.45, 9.75, 10.0, 10.2, 10.35], [-.22, .42, .92, 1.02, .96, .94, .88, .66, .36, .16, .02])(z)) * bulge
    f = lerp(-20.05, float(d.stern_f(z)) + .01, t)
    y = float(d.half(f, z)) + .02
    return vec(f, y + depth * min(t / .30, 1.0) * (1 - .10 * max(t - .3, 0)), z)


def quarter_gallery(mb):
    m = mb.mark()
    ts = [0, .30, .65, 1.0]
    zs = [3.9, 4.2, 4.5, 4.75, 5.0, 5.25, 6.9, 7.15, 8.95, 9.25, 9.4, 9.6, 9.8, 10.0, 10.2, 10.35]
    pts = np.array([[outline(z, t) for t in ts] for z in zs])
    mb.grid(pts, None, lambda i, j: "gilt" if zs[i] < 4.7 else "blue_paint", flip=True)

    # Lay overlapping gold scales between the roof ribs.
    for t in (.02, .30, .65, .985):
        mb.tube([outline(z, t) + vec(0, .02, .02) for z in zs[9:]], .045, "gilt", n=5)
    for i, z in enumerate((9.32, 9.50, 9.68, 9.86, 10.04)):
        for t in np.arange(.05 + .03 * (i % 2), .97, .058):
            p, q = outline(z, t), outline(z + .17, t)
            down = unit(p - q)
            n = unit(np.cross(down, outline(z, t - .02) - p))
            n = n if n[2] > 0 else -n
            leaf(mb, Frame(q + n * .035, down, np.cross(n, down), n), np.linalg.norm(p - q) * 1.35, .25, -.03, n=4)

    # Fill the back of the room flush with the stern.
    aft = np.array([[outline(z, 1), vec(float(d.stern_f(z)), float(d.half(d.stern_f(z), z)) - .02, z)] for z in [4.12] + zs[1:]])
    mb.grid(aft, None, "blue_paint", flip=True)

    # Wrap trim around each floor.
    for z, w, h, mat in ((5.0, .12, .13, "gilt"), (5.28, .05, .05, "gilt"), (6.92, .10, .11, "gilt"), (7.18, .05, .06, "gilt"),
                         (8.95, .08, .08, "gilt"), (9.22, .16, .15, "gilt")):
        ring = [outline(z, t) for t in np.linspace(1, 0, 13)] + []
        ring[0] = ring[0] + vec(-.04, 0, 0)
        mb.sweep(ring, [(-a, b) for a, b in reversed(moulding(w * 2, h))], mat)

    # Fit windows along the side and across the angled front.
    for lo, hi in (LOW_WIN, HIGH_WIN):
        zc = (lo + hi) / 2
        for t0, t1, wide in ((.02, .29, .62), (.31, .65, .82), (.66, .99, .82)):
            a, b, up = outline(zc, t0), outline(zc, t1), outline(hi, (t0 + t1) / 2) - outline(lo, (t0 + t1) / 2)
            c = (a + b) / 2
            x = unit(b - a)
            n = unit(np.cross(x, up))
            fr = Frame(c + n * .03, x, np.cross(n, x), n)
            window(mb, fr, min(wide, np.linalg.norm(b - a) - .32), (hi - lo) * .94)
        for t in (.30, .655, .985):
            p = outline(zc, t)
            # Keep posts between windows upright and lean only the last one with the stern.
            up = unit((outline(hi, t) - outline(lo, t)) * (1 if t > .9 else 0, 1, 1))
            n = unit(vec(.35 if t == .30 else 0, 1, 0))
            x = np.cross(up, n)
            pilaster(mb, Frame(p + n * .01, x, up, np.cross(x, up)), (hi - lo) * 1.12)

    # Add scrolls below the panes, leaves at the base and an ornament on the roof.
    for t in (.12, .36, .60, .84):
        p = outline(4.55, t)
        n = unit(vec(.25 if t < .3 else 0, 1, -.55))
        down = unit(np.cross(n, (1, 0, 0)))
        down = down if down[2] < 0 else -down
        leaf(mb, Frame(p + n * .03, down, np.cross(n, down), n), .62, .42, .10, back=True)
    tip = outline(3.95, .6)
    mb.ball(tip + vec(0, .10, -.10), .16, "gilt", n=8, m=6, squash=(1, .8, 1.3))
    top = outline(10.3, .6)
    mb.lathe([(.22, -.2), (.16, 0), (.07, .08), (.13, .2), (.14, .3), (.05, .42), (.02, .62)], "gilt", Frame(top + vec(0, .10, 0)), n=8)
    mb.mirror(m)


def taffrail_height(s):
    """Return the height of the carved top rail from one edge of the stern to the
    other (`s=-1` to `1`)."""
    a = abs(s)
    return 10.25 + .95 * smooth(1 - a / .62) + .35 * smooth((a - .72) / .2)


def taffrail(mb):
    s = np.linspace(-1, 1, 49)
    low = [stern_point(TOP - .15, t) for t in s]
    rows = []
    for k in np.linspace(0, 1, 5):
        rows.append([vec(low[i][0] - .20 * k, low[i][1] * (1 + .02 * k), lerp(TOP - .15, taffrail_height(t), k)) for i, t in enumerate(s)])
    face = np.array(rows)
    thick = vec(.26, 0, 0)
    mb.grid(face + [-.01, 0, 0], None, "blue_paint")
    mb.grid(face + thick, None, "red_paint", flip=True)
    # Line the stern from inside.
    lining = np.array([[stern_point(z, t * .98) + thick for t in s[::4]] for z in (4.5, 5.6, 7.1, 9.0, TOP - .14)])
    mb.grid(lining, None, "red_paint", flip=True)
    for j, fl in ((0, True), (-1, False)):
        mb.grid(np.stack([face[:, j] + [-.01, 0, 0], face[:, j] + thick], 1), None, "blue_paint", flip=not fl)

    # Cap the curved edge with a rounded gold strip.
    edge = face[-1] + thick / 2
    mb.tube(edge, .155, "gilt", n=8, squash=.6)
    mb.tube(face[-1] - [.05, 0, .20], .035, "gilt", n=5)

    # Surround the North Wind's face with rays and scrolls.
    c = vec(low[24][0] - .22, 0, 10.32)
    aft = Frame(c, (0, 1, 0), (-1, 0, 0), (0, 0, 1))
    for i in range(24):
        a = i / 24 * 2 * math.pi
        x = vec(0, -math.sin(a), math.cos(a))
        long = 1.02 if i % 2 else .82
        leaf(mb, Frame(c + vec(-.02, 0, 0), x, np.cross((-1, 0, 0), x), (-1, 0, 0)), long, .17, .02, n=4)
    for side in (-1, 1):
        for y, z, size, hand, turn in ((1.42, 10.22, .62, 1, .1), (2.10, 10.02, .56, -1, -.15), (2.72, 10.12, .52, 1, .1), (3.30, 10.10, .56, -1, 0),
                                       (3.85, 10.25, .50, 1, .2)):
            x = vec(0, side * math.cos(turn), math.sin(turn))
            scroll(mb, Frame((low[24][0] - .17 + .012 * y * y * .8, side * y, z), x, np.cross((-1, 0, 0), x), (-1, 0, 0)), size, hand=hand * side,
                   width=.12, tail=.8)
    mb.join(cached(("wind", 2,aft.o, aft.r), lambda: wind_face(aft)))


def balcony(mb):
    """Build the narrow balcony outside the upper windows."""
    s = np.linspace(-.97, .97, 21)
    deep = lambda t: .95 * (1 - .35 * t ** 4)
    inner = np.array([stern_point(BALCONY, t) for t in s])
    outer = inner + np.array([[-deep(t), 0, 0] for t in s])
    mb.grid(np.stack([inner, outer]), None, "deck", flip=True)
    mb.grid(np.stack([inner, outer]) - [0, 0, .14], None, "blue_paint", flip=False)
    mb.sweep(outer - [0, 0, .07], [(-a, b) for a, b in reversed(moulding(.14, .20))], "gilt")
    for k, fl in ((0, 1), (-1, 0)):
        q = [inner[k], outer[k], outer[k] - [0, 0, .14], inner[k] - [0, 0, .14]]
        mb.add(q, [[0, 1, 2, 3] if fl else [3, 2, 1, 0]], [[(0, 0), (.4, 0), (.4, .1), (0, .1)]], "gilt")

    # Set carved panels into the centre and ends of the railing.
    rail = outer + [.05, 0, .82]
    path = np.vstack([inner[:1] + [0, 0, .82], rail, inner[-1:] + [0, 0, .82]])
    mb.sweep(path, [(-.07, -.05), (.07, -.05), (.07, .05), (-.07, .05)], "gilt")
    line = spline(outer + [.05, 0, 0], 41)
    for i, p in enumerate(line):
        if i % 10 == 0:
            mb.box(p + [0, 0, .41], (.13, .13, .82), "gilt")
            mb.ball(p + [0, 0, .98], .085, "gilt", n=8, m=5)
        else:
            baluster(mb, p, .80)
    for k in (0, -1):
        for t in (.33, .66):
            baluster(mb, lerp(inner[k], outer[k], t), .80)

    # Support the balcony on carved brackets.
    for t in np.linspace(-.9, .9, 8):
        p = stern_point(BALCONY - .14, t)
        path = [p + [-.80, 0, -.02], p + [-.62, 0, -.16], p + [-.30, 0, -.20], p + [-.10, 0, -.42], p + [-.05, 0, -.60]]
        mb.tube(spline(path, 10), np.linspace(.055, .085, 10), "gilt", n=6, squash=1.2)


def name_board(mb):
    """Spell the ship's name in raised gold letters below the stern windows."""
    cu = bpy.data.curves.new("name", "FONT")
    cu.body, cu.size, cu.extrude, cu.space_character, cu.resolution_u = d.NAME, .72, .025, 1.55, 3
    cu.align_x, cu.align_y = "CENTER", "CENTER"
    ob = bpy.data.objects.new("name", cu)
    bpy.context.scene.collection.objects.link(ob)
    me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    v = np.array([tuple(p.co) for p in me.vertices])
    faces = [list(p.vertices) for p in me.polygons]
    bpy.data.objects.remove(ob)

    # Bend the lettering to match the hull, with starboard on the viewer's right.
    pts = []
    for x, y, z in v:
        fr = stern_frame(4.36 + y * .85, -x, .05 + z)
        pts.append(fr.o)
    mb.add(pts, faces, [[(v[i][0] / 2, v[i][1] / 2) for i in f] for f in faces], "gilt")


def stern(mb):
    """Assemble the fixed stern fittings and decoration."""
    # Separate the seven windows on each level with carved posts.
    for lo, hi in (LOW_WIN, HIGH_WIN):
        zc, w = (lo + hi) / 2, float(d.half(d.stern_f((lo + hi) / 2), (lo + hi) / 2))
        for i in range(-3, 4):
            window(mb, stern_frame(zc, i * w * .275, .03), .80, (hi - lo) * .92, bars=(2, 4))
        for i in range(8):
            pilaster(mb, stern_frame(zc, (i - 3.5) * w * .275, .02), (hi - lo) * 1.12)

    for z, w, h, mat in ((2.62, .10, .14, "gilt"), (3.72, .14, .16, "gilt"), (4.98, .16, .16, "gilt"), (5.24, .06, .06, "gilt"),
                         (6.88, .07, .08, "gilt"), (8.98, .10, .10, "gilt"), (9.72, .18, .16, "gilt")):
        cross_band(mb, z, w, h, mat)

    # Hang garlands and flower ornaments above the windows.
    w = float(d.half(d.stern_f(9.3), 9.3))
    for i in range(7):
        a, b = (i - 3.5) * w * .27, (i - 2.5) * w * .27
        path = [stern_point(9.55 - .34 * math.sin(math.pi * t), lerp(a, b, t) / w, .07) for t in np.linspace(0, 1, 9)]
        mb.tube(path, .035 + .035 * np.sin(np.linspace(0, math.pi, 9)), "gilt", n=5)
    for i in range(8):
        rosette(mb, stern_frame(9.52, (i - 3.5) * w * .27, .06), .13)

    # Frame the name and the lower stern with scrolls.
    for side in (-1, 1):
        for y, z, size, hand in ((2.65, 4.42, .50, 1), (3.35, 4.42, .46, -1), (1.0, 3.18, .44, 1), (1.75, 3.18, .44, -1), (2.5, 3.18, .44, 1), (3.2, 3.2, .40, -1)):
            fr = stern_frame(z, side * y, .04)
            x = -fr.r[0] * side
            scroll(mb, Frame(fr.o, x, np.cross(fr.r[2], x), fr.r[2]), size, hand=hand * side, tail=.75)
    shell(mb, Frame(stern_point(3.05, 0, .05), (0, -1, 0), unit((-.75, 0, .75)), unit((-.75, 0, -.75))), .5)
    balcony(mb)
    taffrail(mb)
    quarter_gallery(mb)
    name_board(mb)


def lantern(scale=1.0):
    """Build one lantern with its base at the origin."""
    mb, k = Mesh(), scale
    mb.lathe([(.04 * k, 0), (.05 * k, .30 * k), (.11 * k, .36 * k), (.16 * k, .42 * k), (.24 * k, .46 * k)], "gilt", n=6)
    mb.lathe([(.235 * k, .46 * k), (.315 * k, 1.06 * k)], "lantern_glass", n=6, caps=True)
    for i in range(6):
        a = i * math.pi / 3
        r0, r1 = .24 * k, .325 * k
        mb.tube([(r0 * math.cos(a), r0 * math.sin(a), .45 * k), (r1 * math.cos(a), r1 * math.sin(a), 1.08 * k)], .022 * k, "gilt", n=5)
        leaf(mb, Frame((r1 * math.cos(a) * .95, r1 * math.sin(a) * .95, 1.12 * k), (math.cos(a) * .5, math.sin(a) * .5, .8), (-math.sin(a), math.cos(a), 0),
                       np.cross((math.cos(a) * .5, math.sin(a) * .5, .8), (-math.sin(a), math.cos(a), 0))), .17 * k, .12 * k, .3, back=True, n=4)
    mb.lathe([(.35 * k, 1.05 * k), (.36 * k, 1.10 * k), (.30 * k, 1.20 * k), (.19 * k, 1.32 * k), (.12 * k, 1.38 * k), (.13 * k, 1.44 * k),
              (.05 * k, 1.50 * k), (.08 * k, 1.58 * k), (.02 * k, 1.74 * k)], "gilt", n=12)
    return mb


def lantern_places():
    """List each stern lantern's name, base position and scale."""
    f = lambda s: float(transom_f(TOP, s * float(d.half(d.stern_f(TOP), TOP)))) - .08
    w = float(d.half(d.stern_f(TOP), TOP))
    out = [("Lantern_Stern_Centre", vec(f(0), 0, taffrail_height(0) + .05), 1.25)]
    for side, tag in ((1, "Port"), (-1, "Starboard")):
        out.append((f"Lantern_Stern_{tag}", vec(f(.93), side * w * .93, taffrail_height(.93) + .05), .95))
    return out
