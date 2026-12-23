"""Build the ship's outer shell, openings for the guns, bow framework and rudder. A
simpler closed hull supplies the shape for buoyancy calculations."""

import math

import numpy as np

from . import design as d
from .kit import Frame, Mesh, curve, lerp, smooth, spline, unit, vec

THICK = 0.36                    # Side thickness in metres.
U_START, U_LENGTH = 26.5, 50.5  # Map the image from 26.5 m aft to 24 m forward.
UNDER = 0.30                    # Fraction of image height below the -0.5 m row.

_z = np.linspace(-5.0, -0.5, 80)
_g = np.concatenate([[0], np.cumsum(np.hypot(np.diff(_z), np.diff(d._bmid(_z))))])


def hull_v(z0):
    """Map a planking row to its vertical position in the hull image, starting at
    zero by the keel."""
    z0 = np.asarray(z0, float)
    under = np.interp(z0, _z, _g / _g[-1]) * UNDER
    return np.where(z0 < -0.5, under, UNDER + (z0 + 0.5) / 8.8 * (1 - UNDER))


def rows():
    """Return the base height and outward projection of each row, including the
    raised bands that reinforce the hull."""
    under = np.interp(np.linspace(0, _g[-1], 15), _g, _z)
    r = [(z, 0.0) for z in under]
    r += [(0.0, 0), (.33, 0), (.36, .10), (.80, .11), (1.24, .10), (1.27, 0), (1.62, 0), (2.05, 0), (2.50, 0),
          (2.92, 0), (2.95, .07), (3.38, .07), (3.41, 0), (3.80, 0), (4.2, 0), (4.58, 0), (4.95, 0),
          (5.40, 0), (5.72, 0), (6.30, 0), (6.60, 0), (6.75, 0), (7.35, 0), (8.15, 0)]
    return r


def columns():
    """Locate the grid lines along the hull, including both edges of each gun
    opening."""
    marks = {-19.9, 18.9, d.QD_FRONT, d.FC_BACK, d.POOP_FRONT}
    for p in d.PORTS.values():
        for f in p["at"]:
            marks |= {round(f - p["width"] / 2, 4), round(f + p["width"] / 2, 4)}
    out = []
    for a, b in zip(sorted(marks)[:-1], sorted(marks)[1:]):
        n = max(1, math.ceil((b - a) / 0.75))
        out += [a + (b - a) * i / n for i in range(n)]
    return out + [18.9]


def shell_points(thick=0.0):
    """Return the port side grid, texture coordinates and column labels. A positive
    thickness moves the surface inwards."""
    cols, rr = columns(), rows()
    stern = [("s", t) for t in np.linspace(1, 0, 7)[:-1]]
    bow = [("b", 1 - (1 - t) ** 1.9) for t in np.linspace(0, 1, 15)[1:]]
    keys = stern + cols + bow
    pts, uv = np.zeros((len(keys), len(rr), 3)), np.zeros((len(keys), len(rr), 2))
    for j, (z0, out) in enumerate(rr):
        for i, k in enumerate(keys):
            # Fit the end columns to the changing length of each row.
            f = k if isinstance(k, float) else 0.0
            if isinstance(k, tuple):
                f = -23.0 if k[0] == "s" else 22.0
                for _ in range(12):
                    end = float(d.stern_f(d.row_z(f, z0)) if k[0] == "s" else d.stem_f(d.row_z(f, z0)))
                    f = lerp(cols[0] if k[0] == "s" else cols[-1], end, k[1])
            z = float(d.row_z(f, z0))
            y = float(d.half(f, z))
            if thick:
                slope = float(d.half(f + .05, z) - d.half(f - .05, z)) / .1
                y = max(y - thick * min(math.hypot(1, slope), 2.2), 0.02)
            elif y > 0.2:
                y += out
            pts[i, j] = f, y, z
            uv[i, j] = (f + U_START) / U_LENGTH, hull_v(z0)
    return pts, uv, keys


def port_cells(keys, rr):
    """Keep the planked cells and leave holes for guns and space above the rail."""
    zs = [z for z, _ in rr]
    keep = np.ones((len(keys) - 1, len(rr) - 1), bool)
    for i in range(len(keys) - 1):
        a, b = keys[i], keys[i + 1]
        if isinstance(a, tuple) and a[0] == "s":
            mid = -21.0
        elif isinstance(b, tuple):
            mid = 21.0
        else:
            mid = (a + b) / 2
        for j in range(len(rr) - 1):
            zm = (zs[j] + zs[j + 1]) / 2
            if zm > d.top_z0(mid):
                keep[i, j] = False
            for p in d.PORTS.values():
                if p["sill"] < zm < p["head"] and any(abs(mid - f) < p["width"] / 2 for f in p["at"]):
                    keep[i, j] = False
    return keep


def strake(mb, z0, f0, f1, width, height, mat, out=0.0, n=None):
    """Run a strip of trim along the port side between `f0` and `f1` at base height
    `z0`."""
    fs = np.linspace(f0, f1, n or max(2, int(abs(f1 - f0) / 1.1) + 1))
    path = [d.side_point(f, z0, out) for f in fs]
    w, h = width, height / 2
    mb.sweep(path, [(-.03, -h), (w * .7, -h), (w, -h * .4), (w, h * .4), (w * .7, h), (-.03, h)], mat)


def rail_cap(mb, z0, f0, f1, mat, width=0.5, height=0.11):
    """Cap the port side planks with a rail."""
    fs = np.linspace(f0, f1, max(2, int(abs(f1 - f0) / 0.8) + 1))
    path = [d.side_point(f, z0, -THICK / 2) + [0, 0, height / 2] for f in fs]
    w, h = width / 2, height / 2
    mb.sweep(path, [(-w, -h), (w - .04, -h), (w, -h * .3), (w, h * .5), (w - .04, h), (-w, h)], mat)


def planking(mb):
    rr = rows()
    pts, uv, keys = shell_points()
    keep = port_cells(keys, rr)
    m = mb.mark()
    mb.grid(pts, uv, "hull", mask=keep, flip=True)

    # Line the inside of the hull from the lower deck upwards.
    inner, _, _ = shell_points(THICK)
    zs = [z for z, _ in rr]
    keep_in = keep.copy()
    for j in range(len(zs) - 1):
        if zs[j] < 0.8:
            keep_in[:, j] = False
    mb.grid(inner, None, "red_paint", mask=keep_in)

    # Join the inner and outer faces around openings and changes in rail height.
    ni, nj = keep.shape
    quad = [(0, 0), (.2, 0), (.2, .4), (0, .4)]
    for i in range(ni):
        for j in range(nj):
            if keep[i, j] or zs[j] < 1.5:
                continue
            for di, dj, (a, b) in ((-1, 0, ((i, j + 1), (i, j))), (1, 0, ((i + 1, j), (i + 1, j + 1))),
                                   (0, -1, ((i, j), (i + 1, j))), (0, 1, ((i + 1, j + 1), (i, j + 1)))):
                q = (i + di, j + dj)
                if 0 <= q[0] < ni and 0 <= q[1] < nj and keep[q]:
                    mb.add([pts[a], inner[a], inner[b], pts[b]], [[0, 1, 2, 3]], [quad], "red_paint")
    mb.mirror(m)


def mouldings(mb):
    m = mb.mark()
    strake(mb, 3.41, -19.8, 21.6, .07, .07, "gilt", 0.0)
    strake(mb, 4.95, -19.8, 21.3, .08, .10, "gilt", 0.0)
    strake(mb, 5.40, -19.8, 21.2, .07, .09, "black_paint", 0.0)
    strake(mb, 6.60, -19.9, d.QD_FRONT, .06, .07, "gilt", 0.0)
    strake(mb, 7.95, -20.2, d.POOP_FRONT, .06, .08, "gilt", 0.0)
    rail_cap(mb, d.TOP_WAIST, d.QD_FRONT, d.FC_BACK, "black_paint")
    rail_cap(mb, d.TOP_FC, d.FC_BACK - .1, 21.6, "black_paint")
    rail_cap(mb, d.TOP_QD, d.POOP_FRONT, d.QD_FRONT + .1, "black_paint")
    rail_cap(mb, d.TOP_POOP, -24.6, d.POOP_FRONT + .1, "black_paint")

    # Decorate each drop in the rail with gold scrolls.
    for f, z0, sign in ((d.QD_FRONT, 6.1, 1), (d.FC_BACK, 6.0, -1), (d.POOP_FRONT, 7.4, 1)):
        for out in (0.05,):
            t = np.linspace(0, 1, 26)
            a = t * 4.2 * math.pi
            r = 0.62 * (1 - t) ** 1.25 + 0.03
            base = d.side_point(f, z0, out)
            path = [base + vec(sign * (0.32 + ri * math.cos(ai) - .3), 0, ri * math.sin(ai)) for ri, ai in zip(r, a)]
            mb.tube(path, 0.075 * (1 - t) ** .5 + .03, "gilt", n=6)

    # Add steps for boarding halfway along the ship.
    for z0 in np.arange(0.5, 5.2, 0.40):
        mb.box(d.side_point(2.78, z0, .12), (.78, .24, .09), "oak")
    mb.mirror(m)


def transom_f(z, y):
    """Return the forward coordinate of the curved back of the hull at height `z` and
    sideways offset `y`."""
    w = float(d.half(d.stern_f(z), z))
    return float(d.stern_f(z)) - 0.38 * smooth((z - 2.6) / 2.0) * (1 - min(abs(y) / w, 1.0) ** 2)


def stern_point(z, s, out=0.0):
    """Locate a point across the stern from starboard (`s=-1`) to port (`s=1`). Use
    `out` to stand clear of the surface by a distance in metres."""
    w = float(d.half(d.stern_f(z), z))
    y = s * w
    e = .04
    p = vec(transom_f(z, y), y, z)
    dy = vec(transom_f(z, y + e) - transom_f(z, y - e), 2 * e, 0)
    dz = vec(transom_f(z + e, y) - transom_f(z - e, y), 0, 2 * e)
    return p + out * stern_normal(dy, dz)


def stern_normal(dy, dz):
    n = np.cross(dz, dy)
    return unit(n if n[0] < 0 else -n)


def stern_frame(z, y, out=0.0):
    """Align a part with the stern as seen from behind the ship: local x points right
    (to starboard), y up and z out from the hull."""
    e = .04
    dy = vec(transom_f(z, y + e) - transom_f(z, y - e), 2 * e, 0)
    dz = vec(transom_f(z + e, y) - transom_f(z - e, y), 0, 2 * e)
    n = stern_normal(dy, dz)
    x = -unit(dy)
    return Frame(vec(transom_f(z, y), y, z) + out * n, x, np.cross(n, x), n)


def transom(mb):
    # Match each row to the last plank on both sides to close the stern.
    edge = shell_points()[0][0]
    edge = edge[(edge[:, 2] > .5) & (edge[:, 2] < 9.9)]
    top = float(d.half(d.stern_f(9.9), 9.9))
    edge = np.vstack([edge, [[float(d.stern_f(9.9)), top, 9.9]]])
    zs, s = edge[:, 2], np.linspace(-1, 1, 21)
    pts = np.array([[stern_point(z, t) for t in s] for z in zs])
    pts[..., 1] = edge[:, 1:2] * s
    mb.grid(pts, None, lambda i, j: "black_paint" if zs[i] < 2.6 else "yellow_paint" if zs[i] < 3.7 else "blue_paint")


def keel_and_stem(mb):
    # Run the keel along the bottom and the sternpost up the back.
    mb.box((-2.3, 0, -5.2), (38.6, .40, .50), "copper", bevel=.05)
    post = [vec(d.stern_f(z) - .1, 0, z) for z in np.linspace(-5.4, 2.7, 9)]
    mb.sweep(post, [(-.21, -.2), (.21, -.2), (.21, .25), (-.21, .25)], "copper", up=(1, 0, 0))

    # Cover the seam at the bow with a timber rising to the rail.
    zs = np.linspace(4.0, float(d.row_z(23.3, d.TOP_FC)) + .22, 7)
    mb.sweep([vec(d.stem_f(z) - .06, 0, z) for z in zs], [(-.24, -.26), (.24, -.26), (.15, .16), (-.15, .16)], "black_paint", up=(1, 0, 0))

    # Extend the bow with a curved support for the figurehead, called the cutwater.
    front = spline([(16.2, -5.42), (18.9, -5.2), (20.7, -4.1), (22.0, -2.4), (22.9, -.6), (23.7, 1.0), (24.6, 2.5),
                    (25.5, 3.45), (26.05, 4.0)], 25)
    zb = np.linspace(-5.1, 4.9, 25)
    back = np.stack([d.stem_f(zb) - .25, zb], -1)
    for i in range(1, 25):
        back[i, 1] = lerp(max(front[i, 1] - .1, zb[i]), zb[i], .6)
        back[i, 0] = float(d.stem_f(back[i, 1])) - .25
    pts = []
    for i in range(25):
        a, b, w0, w1 = back[i], front[i], .23, .12
        ring = [(a, w0), (lerp(a, b, .5), .18), (lerp(a, b, .93), w1), (b, .05),
                (b, -.05), (lerp(a, b, .93), -w1), (lerp(a, b, .5), -.18), (a, -w0)]
        pts.append([(p[0], y, p[1]) for p, y in ring])
    zs = front[:, 1]
    mb.grid(pts, None, lambda i, j: "copper" if zs[i] < .2 else "black_paint" if zs[i] < 1.4 else "yellow_paint")
    top = [np.array(p) for p in pts[-1]]
    mb.add(top[::-1], [list(range(8))], [[(p[0] / 2, p[1] / 2) for p in top[::-1]]], "black_paint")


def head(mb):
    """Build the open framework that projects from the bow to the figurehead."""
    m = mb.mark()
    rails = {
        "main": spline([d.side_point(20.0, 5.75, .02), d.side_point(21.3, 5.15, .12), (22.75, 2.35, 5.5), (23.9, 1.45, 5.25), (25.0, .85, 5.35),
                        (25.9, .42, 5.9)], 24),
        "middle": spline([d.side_point(20.9, 4.55, .02), d.side_point(21.9, 4.25, .14), (23.2, 1.62, 4.75), (24.2, 1.05, 4.66), (25.2, .62, 4.85),
                          (26.1, .33, 5.3)], 22),
        "lower": spline([d.side_point(21.6, 3.85, .02), d.side_point(22.2, 3.68, .14), (23.3, 1.12, 4.22), (24.4, .68, 4.13), (25.5, .38, 4.25),
                         (26.0, .24, 4.55)], 20),
    }
    prof = np.array([(-.06, -.11), (.05, -.11), (.09, 0), (.05, .11), (-.06, .11)])
    for name, path in rails.items():
        mb.sweep(path, prof, "yellow_paint", scale=np.linspace(1.15, .7, len(path)))
        mb.tube(path + [0, .07, .0], .035, "gilt", n=5)

    # Tie the rails together with curved beams.
    for t in (.12, .30, .48, .66, .84):
        a, b, c = (rails[k][int(t * (len(rails[k]) - 1))] for k in ("main", "middle", "lower"))
        foot = c + vec(-.1, -min(c[1] - .12, .5), -.45)
        mb.sweep(spline([a, b, c, foot], 9), [(-.05, -.08), (.05, -.08), (.05, .08), (-.05, .08)], "black_paint",
                 up=(1, 0, 0))

    # Brace the cutwater with two carved supports called cheeks.
    for z0, z1, zf in ((2.75, 2.75, 3.75), (3.55, 3.45, 4.3)):
        path = spline([d.side_point(20.6, z0, .03), d.side_point(22.0, z0, .06), (23.2, .32, z1), (24.6, .26, lerp(z1, zf, .45)),
                       (25.9, .18, zf)], 20)
        mb.sweep(path, prof * 1.5, "black_paint", scale=np.linspace(1.1, .55, 20))
        mb.tube(path + [0, .1, .06], .035, "gilt", n=5)

    # Decorate the board between the supports with scrolls.
    for k in range(4):
        c, s = vec(23.45 + k * .62, .235 - k * .02, 3.15 + k * .27), 1 if k % 2 else -1
        t = np.linspace(0, 1, 22)
        a, r = t * 3.4 * math.pi, .25 * (1 - t) + .015
        mb.tube([c + vec(ri * math.cos(ai), 0, s * ri * math.sin(ai)) for ri, ai in zip(r, a)],
                .045 * (1 - .7 * t), "gilt", n=5)
    mb.mirror(m)

    # Lay a slatted walkway over the bow framework.
    main = rails["middle"]
    g = [[(p[0], y * (p[1] - .05), p[2] + .1) for y in np.linspace(-1, 1, 5)] for p in main]
    mb.grid(g, None, "grating")
    mb.grid(np.array(g) - [0, 0, .06], None, "oak", flip=True)

    # Mark the openings for the anchor cables with lead rings.
    for side in (-1, 1):
        for f in (20.9, 21.75):
            c, n = d.side_point(f, 3.18, .09, side), d.side_normal(f, 3.18, side)
            fr = Frame(c, np.cross((0, 0, 1), n), np.cross(n, unit(np.cross((0, 0, 1), n))), n)
            mb.lathe([(.27, -.05), (.27, .03), (.23, .06), (.18, .03), (.17, -.0), (.01, -.02)], "iron", fr, n=12)


def rudder():
    """Return the steering blade, its pivot point and the axis it turns about."""
    mb = Mesh()
    lo, hi = vec(d.stern_f(-5.2) - .32, 0, -5.2), vec(d.stern_f(2.5) - .32, 0, 2.5)
    axis = unit(hi - lo)
    chord = curve([0, .12, .35, .62, .68, .80, 1.0], [1.65, 1.68, 1.45, 1.15, .82, .72, .62])
    pts, ts = [], np.linspace(0, 1, 17)
    for t in ts:
        p, c = lerp(lo, hi, t), float(chord(t))
        ring = [(0.04, .06), (-.05, .15), (-c * .6, .12), (-c, .05), (-c, -.05), (-c * .6, -.12), (-.05, -.15), (.04, -.06)]
        pts.append([p + vec(a, b, 0) for a, b in ring] + [p + vec(.04, .06, 0)])
    mat = lambda i, j: "copper" if pts[i][0][2] < .25 else "black_paint"
    mb.grid(pts, None, mat, flip=True)
    for k, fl in ((0, False), (-1, True)):
        ring = pts[k][:8]
        mb.add(ring, [list(range(8)) if fl else list(range(8))[::-1]], [[(p[0] / 2, p[1] / 2) for p in ring]], "black_paint")

    # Fasten the blade with iron hinge straps.
    for t in (.1, .27, .44, .61, .85):
        p, c = lerp(lo, hi, t), float(chord(t))
        for s in (-1, 1):
            mb.box(p + vec(-c * .35, s * .15, 0), (c * .75, .035, .10), "iron")
        mb.lathe([(.075, -.14), (.075, .14)], "iron", Frame(p + vec(.02, 0, 0), z=axis, x=(0, 1, 0), y=np.cross(axis, (0, 1, 0))), n=8)
    return mb, lo, axis


def buoyancy_hull():
    """Return vertices and faces of a simplified watertight hull for buoyancy
    calculations."""
    fs = [-22.0, -20.5, -18, -14, -9, -3, 3, 8, 12, 16, 19, 21, 22.4]
    z0s = [-5.0, -4.6, -3.8, -2.6, -1.3, 0.0, 1.3, 2.6, 4.0, 5.4]
    v, f = [], []
    nz = len(z0s)
    for x in fs:
        ring = []
        for z0 in z0s:
            z = float(d.row_z(x, z0))
            x2 = min(max(x, float(d.stern_f(z))), float(d.stem_f(z)) - .05)
            ring.append((x2, float(d.half(x2, z)), z))
        v += [(a, -b, c) for a, b, c in reversed(ring)] + ring
    m = 2 * nz
    for i in range(len(fs) - 1):
        for j in range(m):
            k = (j + 1) % m
            f.append([i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j])
    f += [list(range(m))[::-1], [(len(fs) - 1) * m + j for j in range(m)]]
    return np.array(v), f


def hydrostatics():
    """Estimate the volume and centre of displaced water, the area at the waterline
    and the metacentric radius used to assess stability."""
    xs, zs = np.linspace(-22.0, 23.0, 361), np.linspace(-5.0, 0.0, 101)
    dx, dz = xs[1] - xs[0], zs[1] - zs[0]
    x, z = np.meshgrid(xs, zs, indexing="ij")
    inside = (x > d.stern_f(z)) & (x < d.stem_f(z))
    y = np.where(inside, d.half(x, z), 0.0)
    vol = 2 * y.sum() * dx * dz + 38.6 * .4 * .5
    c = 2 * dx * dz * np.array([(x * y).sum(), 0.0, (z * y).sum()]) / vol
    area = 2 * y[:, -1].sum() * dx
    inertia = 2 / 3 * (y[:, -1] ** 3).sum() * dx
    return dict(volume=float(vol), centre=c, waterplane=float(area), metacentric_radius=float(inertia / vol))
