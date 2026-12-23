"""Shape the ship's gold trim and sculpt the winged horse at the bow and the face of
the North Wind at the stern."""

import math

import bpy
import numpy as np

from .kit import Frame, Mesh, TILE, lerp, path_frames, spline, to_blender, unit, vec


# -- small gilded ornament --------------------------------------------------------

def scroll(mb, frame, size, turns=1.6, hand=1, width=.10, mat="gilt", tail=.9, n=26):
    """Draw a spiral and its curved tail in the local x-y plane."""
    t = np.linspace(0, 1, n)
    a = t * turns * 2 * math.pi
    r = size * .5 * (1 - t) ** 1.1 + size * .03
    path = [(ri * math.cos(ai) - size * .5, hand * ri * math.sin(ai), .02 + .05 * size * ti) for ri, ai, ti in zip(r, a, t)]
    lead = [(q * -.25 * size, -hand * size * tail * q * (1.2 - .3 * q), 0) for q in np.linspace(1, .12, 7)] if tail else []
    path = np.array(lead + path)
    w = size * width * np.concatenate([np.linspace(.15, 1, len(lead)), 1 - .55 * t]) if tail else size * width * (1 - .55 * t)
    mb.tube(frame(path), w, mat, n=5)
    mb.ball(frame([path[-1][0], path[-1][1], .03]), size * .13, mat, n=6, m=4)


def leaf(mb, frame, length, width, curl=.35, mat="gilt", back=False, n=6):
    """Shape a leaf or feather that grows along local x and curls towards local z."""
    t = np.linspace(0, 1, n)
    w = width * np.sin(np.pi * np.clip(t * .86 + .10, 0, 1)) ** .75
    pts = np.stack([np.stack([t * length, s * w / 2, curl * length * t * t + (.18 * width * (1 - abs(s))) * np.sin(np.pi * (t * .8 + .15))], -1)
                    for s in (-1, 0, 1)], 1)
    mb.grid(frame(pts), None, mat)
    if back:
        mb.grid(frame(pts - [0, 0, .015]), None, mat, flip=True)


def shell(mb, frame, radius, lobes=7, mat="gilt"):
    """Fan a ridged shell towards local y with its face towards local z."""
    for i in range(lobes):
        a = lerp(-1.25, 1.25, i / (lobes - 1))
        d = vec(math.sin(a), math.cos(a), 0)
        f = Frame(frame.o, d @ frame.r, vec(-d[1], d[0], 0) @ frame.r, frame.r[2])
        leaf(mb, f, radius * (1 - .15 * abs(a)), radius * .42, .12, mat, n=4)
    mb.ball(frame((0, 0, .03)), radius * .16, mat, n=6, m=4)


def rosette(mb, frame, radius, mat="gilt"):
    for i in range(6):
        a = i * math.pi / 3
        d = vec(math.cos(a), math.sin(a), 0)
        leaf(mb, Frame(frame.o, d @ frame.r, vec(-d[1], d[0], 0) @ frame.r, frame.r[2]), radius, radius * .8, .25, mat, n=4)
    mb.ball(frame((0, 0, .02)), radius * .3, mat, n=6, m=4)


def baluster(mb, foot, height, mat="gilt", n=6, radius=.055):
    r = radius
    mb.lathe([(r, 0), (r, .08 * height), (r * .5, .14 * height), (r * 1.15, .36 * height), (r * .55, .66 * height),
              (r * .5, .84 * height), (r, .90 * height), (r, height)], mat, Frame(foot), n=n)


# -- sculpture ---------------------------------------------------------------------

class Clay:
    """Blend rounded shapes into a single carving. Call `mesh` to turn its surface
    into faces."""

    def __init__(self, low, high, step):
        self.low, self.step = np.array(low, float), step
        axes = [np.arange(a, b, step, np.float32) for a, b in zip(low, high)]
        self.p = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        self.d = np.full(self.p.shape[:3], 9.0, np.float32)

    def _blend(self, dist, k):
        """Blend the new shape into the carving over a distance of roughly `k`."""
        h = np.maximum(k - np.abs(self.d - dist), 0) / max(k, 1e-6)
        self.d = np.minimum(self.d, dist) - h * h * k * .25

    def _carve(self, dist, k):
        h = np.maximum(k - np.abs(-self.d - dist), 0) / max(k, 1e-6)
        self.d = -(np.minimum(-self.d, dist) - h * h * k * .25)

    def bar(self, a, b, ra, rb, k=.08, carve=False, flat=1.0):
        """Join `a` and `b` with a rounded bar. Use `flat` to narrow it along y."""
        a, b = np.array(a, float), np.array(b, float)
        s = np.array([1, 1 / flat, 1])
        p, ab = (self.p - a) * s, (b - a) * s
        t = np.clip(p @ ab / (ab @ ab), 0, 1)
        dist = np.linalg.norm(p - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)
        (self._carve if carve else self._blend)(dist.astype(np.float32), k)

    def rod(self, points, radii, k=.08, flat=1.0, n=10):
        """Bend a rounded bar through the supplied points."""
        pts = spline(points, n)
        r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(radii)), radii)
        for i in range(n - 1):
            self.bar(pts[i], pts[i + 1], r[i], r[i + 1], k if i else k, flat=flat)

    def egg(self, c, radii, k=.08, carve=False):
        q = (self.p - np.array(c, float)) / np.array(radii, float)
        n = np.linalg.norm(q, axis=-1)
        dist = (n - 1) * min(radii) if False else n * (n - 1) / np.maximum(np.linalg.norm(q / np.array(radii), axis=-1), 1e-6)
        (self._carve if carve else self._blend)(dist.astype(np.float32), k)

    def mesh(self, frame, triangles, mat="gilt", fine=None):
        """Return a mesh of the carving using `triangles` as the target triangle count.
        To preserve detail around a feature such as the face, set `fine` to
        `(centre, radius, strength)` for a sphere around it."""
        d = self.d
        inside = d < 0
        cells = np.zeros(tuple(n - 1 for n in d.shape), np.uint8)
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    cells += inside[i:d.shape[0] - 1 + i, j:d.shape[1] - 1 + j, k:d.shape[2] - 1 + k]
        active = (cells > 0) & (cells < 8)
        index = np.full(cells.shape, -1)
        index[active] = np.arange(active.sum())

        # Where the surface crosses a grid cell, place one vertex at the
        # average of the points where it crosses the cell's edges.
        c = np.argwhere(active)
        total, count = np.zeros((len(c), 3)), np.zeros(len(c))
        corners = [np.array(q) for q in np.ndindex(2, 2, 2)]
        for a in corners:
            for axis in range(3):
                if a[axis]:
                    continue
                b = a.copy()
                b[axis] = 1
                da, db = d[tuple((c + a).T)], d[tuple((c + b).T)]
                hit = (da < 0) != (db < 0)
                t = np.where(hit, da / np.where(hit, da - db, 1), 0)
                total += (a + t[:, None] * (b - a)) * hit[:, None]
                count += hit
        v = self.low + self.step * (c + total / count[:, None])

        # Join the four surrounding vertices wherever the surface crosses a grid edge.
        faces = []
        for axis in range(3):
            b, e = (axis + 1) % 3, (axis + 2) % 3
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            cross = np.argwhere(inside[tuple(lo)] != inside[tuple(hi)])
            cross = cross[(cross[:, b] > 0) & (cross[:, e] > 0) & (cross[:, b] < d.shape[b] - 1) & (cross[:, e] < d.shape[e] - 1)]
            sb, se = np.eye(3, dtype=int)[b], np.eye(3, dtype=int)[e]
            q = np.stack([index[tuple((cross - o).T)] for o in (sb + se, se, 0 * sb, sb)], 1)
            out = inside[tuple(cross.T)]
            faces.append(np.where(out[:, None], q, q[:, ::-1]))
        faces = np.concatenate(faces)

        # Use Blender's Decimate modifier to reduce the number of faces.
        me = bpy.data.meshes.new("clay")
        me.from_pydata(v.tolist(), [], faces.tolist())
        ob = bpy.data.objects.new("clay", me)
        bpy.context.scene.collection.objects.link(ob)
        mod = ob.modifiers.new("thin", "DECIMATE")
        mod.ratio = min(1.0, triangles / (2 * len(faces)))
        if fine:
            near = np.nonzero(np.linalg.norm(v - np.asarray(fine[0], float), axis=1) < fine[1])[0]
            ob.vertex_groups.new(name="fine").add(near.tolist(), fine[2], "REPLACE")
            mod.vertex_group, mod.vertex_group_factor, mod.invert_vertex_group = "fine", 1.0, True
        done = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        pts = np.array([tuple(q.co) for q in done.vertices])
        polys = [list(p.vertices) for p in done.polygons]
        bpy.data.objects.remove(ob)

        mb = Mesh()
        uv = [[(pts[i][0] / TILE * 2, pts[i][2] / TILE * 2) for i in p] for p in polys]
        mb.add(frame(pts), polys, uv, mat)
        return mb


def winged_stallion(frame):
    """Build the figurehead, a winged horse rearing over the bow."""
    c = Clay((-1.75, -.62, -1.75), (1.65, .62, 2.05), .026)

    # Taper the horse's body into a tail along the support beneath it.
    c.egg((-.02, 0, .10), (.46, .36, .52))
    c.rod([(-.05, 0, -.05), (-.45, 0, -.45), (-.95, 0, -.85), (-1.5, 0, -1.35)], (.40, .34, .24, .12), .16, n=9)
    for s in (-1, 1):
        c.egg((.20, s * .17, .02), (.26, .20, .34), .10)
        c.bar((.02, s * .25, .30), (.32, s * .24, -.10), .15, .17, .10)

    # Raise the head on a curved neck.
    c.rod([(.02, 0, .35), (.22, 0, .80), (.42, 0, 1.18), (.66, 0, 1.42)], (.33, .26, .20, .155), .14, flat=.78, n=9)
    c.egg((.74, 0, 1.40), (.20, .135, .20), .08)
    c.bar((.80, 0, 1.40), (1.20, 0, 1.00), .145, .090, .06, flat=.80)
    c.egg((1.21, 0, .985), (.115, .090, .105), .05)
    c.bar((.80, 0, 1.24), (1.13, 0, .93), .105, .055, .05, flat=.8)
    c.bar((1.02, 0, .955), (1.24, 0, .90), .018, .012, .02, carve=True, flat=8)
    for s in (-1, 1):
        c.egg((.76, s * .10, 1.27), (.12, .055, .13), .04)
        c.egg((.915, s * .108, 1.375), (.040, .026, .034), .012)
        c.bar((.85, s * .100, 1.425), (.97, s * .095, 1.375), .022, .016, .025)
        c.egg((1.275, s * .055, 1.02), (.026, .024, .032), .015, carve=True)
        c.bar((.66, s * .07, 1.55), (.70, s * .10, 1.78), .055, .012, .03)

        # Extend one foreleg and fold the other under the chest.
        far = s > 0
        knee = (1.02, s * .24, .26) if far else (.92, s * .24, -.05)
        fet = (1.16, s * .22, -.18) if far else (.62, s * .24, -.38)
        toe = (1.08, s * .22, -.32) if far else (.50, s * .24, -.30)
        c.bar((.30, s * .24, -.08), (.62, s * .26, .06 if far else -.06), .17, .115, .10)
        c.bar((.62, s * .26, .06 if far else -.06), knee, .110, .070, .05)
        c.egg(knee, (.082, .075, .085), .03)
        c.bar(knee, fet, .056, .048, .03)
        c.egg(fet, (.066, .060, .062), .02)
        c.bar(fet, toe, .052, .078, .02)

    # Sweep the mane and forelock back in the wind.
    rng = np.random.default_rng(3)
    for i in range(15):
        t = i / 14
        root = spline([(-.18, 0, .72), (.12, 0, 1.12), (.42, 0, 1.48), (.72, 0, 1.60)], 15)[i]
        for s in (-1, 1):
            q = rng.uniform(-1, 1, 4)
            y, run = s * (.05 + .04 * q[0]), .50 + .22 * math.sin(t * 9) + .10 * q[1]
            c.rod([root + [0, y, -.05], root + [-.20, y * 2.0, .12 + .05 * q[2]], root + [-.42 * run * 1.6, y * 2.2, .02 + .10 * q[3]],
                   root + [-.95 * run - .1, y * 2.6, .13 + .10 * q[2]]], (.058, .056, .042, .010), .025, n=7)
    c.rod([(.76, 0, 1.58), (.90, .03, 1.60), (.98, .02, 1.46)], (.045, .04, .012), .03, n=5)

    # Cover the tail with scales.
    for i in range(9):
        for j in range(-2, 3):
            t = .12 + .09 * i
            p = spline([(-.05, 0, -.05), (-.45, 0, -.45), (-.95, 0, -.85), (-1.5, 0, -1.35)], 50)[int(t * 49)]
            r, a = np.interp(t, (0, .33, .66, 1), (.40, .34, .24, .12)), .45 * (j + .5 * (i % 2))
            n = vec(.65 * math.cos(a), math.sin(a), -.75 * math.cos(a))
            c.egg(p + n * r * .97, (.075, .075, .055), .02)
    body = c.mesh(frame, 7600)

    # Layer three rows of feathers over the bow.
    m = body.mark()
    for row, (count, long, wide, lift) in enumerate(((9, 1.45, .20, 0), (8, .95, .19, .035), (7, .58, .17, .065))):
        for i in range(count):
            t = i / (count - 1)
            root = spline([(.10, .30, .48), (-.10, .42, .78), (-.36, .52, 1.06), (-.66, .58, 1.22)], count)[i]
            a = lerp(-.52, .60, t)
            x = unit((-math.cos(a), .16, math.sin(a)))
            z = unit(np.cross(x, unit((math.sin(a), .10, math.cos(a)))))
            z = z if z[1] > 0 else -z
            f = Frame(root + vec(0, lift + .012 * i, 0), x, np.cross(z, x), z)
            k = Mesh()
            leaf(k, f, long * (.72 + .28 * math.sin(math.pi * (t * .7 + .2))), wide, -.05, back=True, n=6)
            body.join(k.transformed(frame))
    k = Mesh()
    k.tube(spline([(.16, .24, .36), (.10, .34, .60), (-.10, .46, .90), (-.36, .57, 1.16), (-.70, .62, 1.30)], 14),
           np.linspace(.10, .035, 14), "gilt", n=7)
    body.join(k.transformed(frame))
    # Reflect the first wing across the ship's centreline.
    body.mirror(m)
    return body


def wind_face(frame):
    """Sculpt the North Wind with full cheeks and streaming hair. Local x points
    right, z up and y towards the viewer."""
    c = Clay((-1.0, -.35, -.85), (1.0, .42, .95), .024)
    c.egg((0, 0, .05), (.36, .26, .44))
    c.egg((0, .12, .20), (.27, .18, .16), .08)
    for s in (-1, 1):
        c.egg((s * .17, .18, -.06), (.135, .12, .125), .05)
        c.bar((s * .05, .275, .165), (s * .22, .215, .185), .034, .020, .03)
        c.egg((s * .118, .245, .095), (.066, .05, .036), .012, carve=True)
        c.egg((s * .118, .218, .095), (.044, .034, .026), .006)
        c.egg((s * .037, .315, -.035), (.036, .035, .028), .02)
    c.bar((0, .25, .14), (0, .335, -.02), .032, .046, .03)
    c.egg((0, .25, -.175), (.075, .075, .058), .03)
    c.egg((0, .34, -.175), (.036, .07, .028), .015, carve=True)
    rng = np.random.default_rng(8)
    for i in range(18):
        # Curl the locks in a single direction around the face.
        a = i / 18 * 2 * math.pi + .17
        r0 = vec(math.sin(a) * .31, .04 + .04 * math.cos(a), .05 + math.cos(a) * .39)
        o = unit(vec(math.sin(a), 0, math.cos(a)))
        side = vec(o[2], 0, -o[0])
        long = .34 + .05 * rng.uniform(-1, 1)
        c.rod([r0, r0 + o * long * .45 - side * .05 + [0, .04, 0], r0 + o * long * .85 + side * .05 + [0, .02, 0],
               r0 + o * long * 1.0 + side * .20], (.075, .068, .045, .012), .015, n=7)
    return c.mesh(frame, 3600)
