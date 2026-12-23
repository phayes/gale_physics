"""Build ship parts in metres from the waterline at midship. The local axes point
forward (x), to port (y, left when facing the bow) and up (z).

The exported glTF uses +Z for the bow, +X for port and +Y for up."""

import hashlib
import math
import os
import pickle

import bpy
import numpy as np
from mathutils import Matrix

TILE = 2.0  # Metres per repeat of the surface pattern.
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "cache")


def cached(key, make):
    """Reuse a saved result or call `make()` and store it under `key`. Include the
    inputs in the key and clear `build/cache` when the calculation changes."""
    h = hashlib.sha256()
    for k in key:
        h.update(np.ascontiguousarray(k).tobytes() if isinstance(k, np.ndarray) else repr(k).encode())
    path = os.path.join(CACHE, h.hexdigest()[:24] + ".pickle")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    result = make()
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(result, f)
    return result


def to_blender(points):
    """Convert one or more ship positions to Blender's (port, aft, up) axes."""
    p = np.asarray(points, dtype=float)
    return np.stack([p[..., 1], -p[..., 0], p[..., 2]], axis=-1)


def vec(*c):
    return np.array(c, dtype=float)


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(t):
    """Ease from 0 to 1 with a level slope at both ends, holding the end values
    outside that range."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def curve(xs, ys):
    """Return a smooth curve through samples in increasing x order. It stays between
    neighbouring values and holds the endpoints beyond the samples."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)

    # A flat slope at each change of direction keeps the curve within the sample range.
    m = np.zeros_like(xs)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def f(x):
        x = np.clip(np.asarray(x, float), xs[0], xs[-1])
        i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
        t = (x - xs[i]) / h[i]
        a = (1 + 2 * t) * (1 - t) ** 2 * ys[i] + t * (1 - t) ** 2 * h[i] * m[i]
        b = t * t * (3 - 2 * t) * ys[i + 1] + t * t * (t - 1) * h[i] * m[i + 1]
        return a + b

    return f


def spline(points, n):
    """Return `n` samples along a smooth path through the given points. Each segment
    gets the same share of the sampling range regardless of length."""
    p = np.asarray(points, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for t in np.linspace(0, len(p) - 1, n):
        i = min(int(t), len(p) - 2)
        s = t - i
        a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
        out.append(0.5 * (2 * b + (c - a) * s + (2 * a - 5 * b + 4 * c - d) * s**2
                          + (3 * b - a - 3 * c + d) * s**3))
    return np.array(out)


class Frame:
    """Set a part's origin and three local axes in ship coordinates."""

    def __init__(self, origin=(0, 0, 0), x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1)):
        self.o = np.asarray(origin, float)
        self.r = np.stack([unit(x), unit(y), unit(z)])

    @staticmethod
    def along(origin, x, up=(0, 0, 1)):
        """Aim the local x axis along `x` and tilt the local z axis towards `up` as
        far as a right angle allows."""
        x = unit(x)
        y = np.cross(up, x)
        if np.linalg.norm(y) < 1e-6:
            y = np.cross((0, 1, 0), x)
        y = unit(y)
        return Frame(origin, x, y, np.cross(x, y))

    def __call__(self, local):
        return self.o + np.asarray(local, float) @ self.r


WORLD = Frame()


def path_frames(path, up=None):
    """Return forward, left and up directions at each path point. Supply `up` to
    guide the tilt or omit it to carry the previous orientation around bends."""
    p = np.asarray(path, float)
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    n = np.zeros_like(p)
    ref = np.array(up, float) if up is not None else (
        vec(0, 0, 1) if abs(t[0][2]) < 0.9 else vec(1, 0, 0))
    for i in range(len(p)):
        r = ref if up is not None or i == 0 else n[i - 1]
        n[i] = unit(r - t[i] * np.dot(r, t[i]))
    return t, np.cross(n, t), n


class Mesh:
    """Collect vertices, faces, texture coordinates and materials for a Blender mesh."""

    def __init__(self):
        self.v, self.f, self.uv, self.mat = [], [], [], []

    # -- building blocks ----------------------------------------------------

    def add(self, verts, faces, uvs, mat):
        """Add faces indexed into `verts`. Give each face a list of texture
        coordinates in the same order as its corners."""
        base = len(self.v)
        self.v.extend(map(tuple, np.asarray(verts, float)))
        for f, u in zip(faces, uvs):
            self.f.append([base + i for i in f])
            self.uv.append([tuple(c) for c in u])
            self.mat.append(mat)

    def mirror(self, start):
        """Reflect the geometry added since `start = mesh.mark()` across the ship's
        centreline, keeping the original."""
        v0, f0 = start
        off = len(self.v) - v0
        self.v.extend((x, -y, z) for x, y, z in self.v[v0:])
        for i in range(f0, len(self.f)):
            self.f.append([j + off for j in reversed(self.f[i])])
            self.uv.append(list(reversed(self.uv[i])))
            self.mat.append(self.mat[i])

    def mark(self):
        return len(self.v), len(self.f)

    def grid(self, pts, uv, mat, flip=False, mask=None):
        """Join an (n, m, 3) grid of points into four-sided faces, skipping cells
        where `mask` is false. Pass a material name or a function of the cell
        indices, and use `uv=None` to size the texture in metres."""
        pts = np.asarray(pts, float)
        n, m = pts.shape[:2]
        if uv is None:
            du = np.vstack([np.zeros((1, m)), np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=2), axis=0)])
            dv = np.hstack([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(pts, axis=1), axis=2), axis=1)])
            uv = np.stack([du.mean(1, keepdims=True).repeat(m, 1), dv.mean(0, keepdims=True).repeat(n, 0)], -1) / TILE
        base = len(self.v)
        self.v.extend(map(tuple, pts.reshape(-1, 3)))
        for i in range(n - 1):
            for j in range(m - 1):
                if mask is not None and not mask[i][j]:
                    continue
                c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                if flip:
                    c.reverse()
                self.f.append([base + a * m + b for a, b in c])
                self.uv.append([tuple(uv[a, b]) for a, b in c])
                self.mat.append(mat(i, j) if callable(mat) else mat)

    def box(self, center, size, mat, frame=WORLD, bevel=0.0):
        """Add a box with the given full dimensions. A positive bevel trims the four
        edges parallel to its longest axis."""
        s = np.asarray(size, float) / 2
        a = int(np.argmax(s))
        b, c = (a + 1) % 3, (a + 2) % 3
        sb, sc = s[b], s[c]
        if bevel > 0:
            k = min(bevel, sb * 0.8, sc * 0.8)
            ring = [(-sb + k, -sc), (sb - k, -sc), (sb, -sc + k), (sb, sc - k),
                    (sb - k, sc), (-sb + k, sc), (-sb, sc - k), (-sb, -sc + k)]
        else:
            ring = [(-sb, -sc), (sb, -sc), (sb, sc), (-sb, sc)]
        self.prism(ring, -s[a], s[a], mat, center, a, b, c, frame)

    def prism(self, ring, lo, hi, mat, center=(0, 0, 0), a=2, b=0, c=1, frame=WORLD, scale_hi=1.0):
        """Extend a counterclockwise outline in the (b, c) plane from `lo` to `hi`
        along axis `a`. Use `scale_hi` to taper the far end."""
        n = len(ring)
        r = np.asarray(ring, float)
        v = np.zeros((2 * n, 3))
        v[:n, a], v[n:, a] = lo, hi
        v[:n, b], v[:n, c] = r[:, 0], r[:, 1]
        v[n:, b], v[n:, c] = r[:, 0] * scale_hi, r[:, 1] * scale_hi
        v = frame(v + np.asarray(center, float))

        # Align the texture with the length of each side.
        faces, uvs, d = [], [], 0.0
        for i in range(n):
            j = (i + 1) % n
            w = float(np.linalg.norm(r[j] - r[i]))
            faces.append([i, j, n + j, n + i])
            uvs.append([(lo / TILE, d / TILE), (lo / TILE, (d + w) / TILE),
                        (hi / TILE, (d + w) / TILE), (hi / TILE, d / TILE)])
            d += w
        faces += [list(range(n))[::-1], [n + i for i in range(n)]]
        uvs += [[tuple(r[i] / TILE) for i in reversed(range(n))], [tuple(q / TILE) for q in r]]
        self.add(v, faces, uvs, mat)

    def tube(self, path, radius, mat, n=8, caps=True, squash=1.0, up=None, tile=TILE):
        """Follow the path with a round tube, using one radius throughout or one per
        path point."""
        p = np.asarray(path, float)
        r = np.broadcast_to(np.asarray(radius, float), (len(p),))
        _, side, nrm = path_frames(p, up)
        ang = np.linspace(0, 2 * math.pi, n + 1)
        pts = (p[:, None] + r[:, None, None] * (side[:, None] * np.cos(ang)[None, :, None]
               + squash * nrm[:, None] * np.sin(ang)[None, :, None]))
        length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        around = max(round(2 * math.pi * float(r.max()) / tile * 4) / 4, 0.25)
        uv = np.stack(np.broadcast_arrays(length[:, None] / tile, ang[None] / (2 * math.pi) * around), -1)
        self._ring_faces(pts, uv, mat, n, caps)

    def _ring_faces(self, pts, uv, mat, n, caps):
        """Join successive rings with four-sided faces and close both ends if `caps`
        is set."""
        base, m = len(self.v), len(pts)
        self.v.extend(map(tuple, pts[:, :n].reshape(-1, 3)))
        for i in range(m - 1):
            for j in range(n):
                k = (j + 1) % n
                self.f.append([base + i * n + j, base + i * n + k, base + (i + 1) * n + k, base + (i + 1) * n + j])
                self.uv.append([tuple(uv[i, j]), tuple(uv[i, j + 1]), tuple(uv[i + 1, j + 1]), tuple(uv[i + 1, j])])
                self.mat.append(mat)
        if caps:
            c = [(0.1 * math.cos(6.2832 * j / n), 0.1 * math.sin(6.2832 * j / n)) for j in range(n)]
            self.f += [[base + j for j in reversed(range(n))], [base + (m - 1) * n + j for j in range(n)]]
            self.uv += [c[::-1], c]
            self.mat += [mat, mat]

    def lathe(self, profile, mat, frame=WORLD, n=12, caps=True, tile=TILE):
        """Build a round part by rotating (radius, height) samples about the local z
        axis."""
        pr = np.asarray(profile, float)
        ang = np.linspace(0, 2 * math.pi, n + 1)
        pts = np.stack([pr[:, 0, None] * np.cos(ang), pr[:, 0, None] * np.sin(ang),
                        np.repeat(pr[:, 1, None], n + 1, 1)], -1)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))])
        around = max(round(2 * math.pi * pr[:, 0].max() / tile), 1)
        uv = np.stack(np.broadcast_arrays(d[:, None] / tile, ang[None] / (2 * math.pi) * around), -1)
        self._ring_faces(frame(pts), uv, mat, n, caps)

    def sweep(self, path, profile, mat, up=(0, 0, 1), caps=True, scale=None):
        """Sweep a closed (side, up) outline along the path, with positive `side`
        pointing left in the direction of travel. List the points counterclockwise
        as seen from the end looking back towards the start."""
        p, pr = np.asarray(path, float), np.asarray(profile, float)
        _, side, nrm = path_frames(p, up)
        s = np.ones(len(p)) if scale is None else np.asarray(scale, float)
        q = np.vstack([pr, pr[:1]])
        pts = p[:, None] + s[:, None, None] * (side[:, None] * q[None, :, 0, None] + nrm[:, None] * q[None, :, 1, None])
        length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        around = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        uv = np.stack(np.broadcast_arrays(length[:, None] / TILE, around[None] / TILE), -1)
        self._ring_faces(pts, uv, mat, len(pr), caps)

    def ball(self, center, radius, mat, n=8, m=6, squash=(1, 1, 1), frame=WORLD):
        """Add a sphere scaled along each local axis by `squash`."""
        t = np.linspace(-math.pi / 2, math.pi / 2, m + 1)
        a = np.linspace(0, 2 * math.pi, n + 1)
        r = np.maximum(np.cos(t), 0.02)
        pts = np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(np.sin(t)[:, None], n + 1, 1)], -1)
        pts = frame(np.asarray(center, float) + radius * pts * np.asarray(squash, float))
        uv = np.stack(np.broadcast_arrays(t[:, None] * radius / TILE, a[None] * radius / TILE), -1)
        self._ring_faces(pts, uv, mat, n, True)

    # -- output -------------------------------------------------------------

    def transformed(self, frame):
        """Return a mesh with vertices placed by `frame`. It shares faces, texture
        coordinates and material names with the original."""
        out = Mesh()
        out.v = [tuple(p) for p in frame(np.array(self.v))]
        out.f, out.uv, out.mat = self.f, self.uv, self.mat
        return out

    def join(self, other):
        base = len(self.v)
        self.v.extend(other.v)
        self.f.extend([base + i for i in f] for f in other.f)
        self.uv.extend(other.uv)
        self.mat.extend(other.mat)

    def data(self, name, materials, origin=(0, 0, 0), sharp=38.0):
        """Create a Blender mesh relative to `origin`, with the sharp edge threshold
        in degrees."""
        me = bpy.data.meshes.new(name)
        verts = to_blender(np.array(self.v) - np.asarray(origin, float))
        me.from_pydata(verts.tolist(), [], self.f)

        # Give each material one slot in the order it first appears.
        names = list(dict.fromkeys(self.mat))
        for n in names:
            me.materials.append(materials[n])
        slot = {n: i for i, n in enumerate(names)}
        me.polygons.foreach_set("material_index", [slot[m] for m in self.mat])

        # Map the texture to each face corner and smooth the shading up to the angle
        # limit.
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", [c for f in self.uv for q in f for c in q])
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.validate()
        if sharp:
            me.set_sharp_from_angle(angle=math.radians(sharp))

        # White leaves the base colour unchanged until the build adds shadows.
        shade = me.color_attributes.new("shade", "FLOAT_COLOR", "POINT")
        shade.data.foreach_set("color", [1.0] * (4 * len(me.vertices)))
        me.color_attributes.active_color = shade
        me.update()
        return me


class Scene:
    """Organize Blender objects under the Ship root and share materials across parts."""

    def __init__(self, materials):
        self.materials = materials
        self.root = bpy.data.objects.new("Ship", None)
        bpy.context.scene.collection.objects.link(self.root)
        self.groups = {}

    def group(self, name):
        """Find or create the named group under Ship."""
        if name not in self.groups:
            e = bpy.data.objects.new(name, None)
            e.parent = self.root
            bpy.context.scene.collection.objects.link(e)
            self.groups[name] = e
        return self.groups[name]

    def place(self, name, data, group, origin=(0, 0, 0), frame=None, **props):
        """Place an object that shares mesh `data`. Set its pivot with `origin`
        and its rotation with the axes of `frame`."""
        ob = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = self.group(group)
        m = Matrix.Identity(4)
        if frame is not None:
            # Express the part's rotation in Blender's axes.
            c = to_blender(np.eye(3)).T
            r = c @ frame.r.T @ c.T
            m = Matrix([[*map(float, r[i]), 0.0] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]])
        m.translation = to_blender(np.asarray(origin, float)).tolist()
        ob.matrix_basis = m
        for k, v in props.items():
            ob[k] = v
        return ob

    def solid(self, name, mesh, group, origin=(0, 0, 0), sharp=38.0, **props):
        """Create and place a part drawn in ship coordinates, keeping its position as
        the pivot changes."""
        return self.place(name, mesh.data(name, self.materials, origin, sharp), group, origin, **props)
