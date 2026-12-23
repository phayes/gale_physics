"""Simulate wind in the sails and flags to give each piece of cloth its initial shape
in the model."""

import numpy as np


class Cloth:
    """Model cloth as a grid of connected points. Supply the flat pattern `rest` as
    (n, m, 2) coordinates and the initial drape `start` as (n, m, 3) coordinates
    in metres, with `held` true at fixed points."""

    def __init__(self, rest, start, held, bend=.08, shear=.35):
        self.n, self.m = rest.shape[:2]
        self.x = np.array(start, float).reshape(-1, 3)
        self.v = np.zeros_like(self.x)
        self.free = (~np.asarray(held).reshape(-1)).astype(float)
        self.groups = []
        idx = np.arange(self.n * self.m).reshape(self.n, self.m)
        r = rest.reshape(-1, 2)

        # Group threads with no shared endpoints so they can move together.
        def group(a, b, stiff):
            a, b = a.reshape(-1), b.reshape(-1)
            wa, wb = self.free[a], self.free[b]
            w = wa + wb
            keep = w > 0
            a, b, wa, wb, w = a[keep], b[keep], wa[keep], wb[keep], w[keep]
            self.groups.append((a, b, np.linalg.norm(r[a] - r[b], axis=1), (stiff * wa / w)[:, None], (stiff * wb / w)[:, None]))

        for k in (0, 1):
            group(idx[k:-1:2], idx[k + 1::2], 1.0)
            group(idx[:, k:-1:2], idx[:, k + 1::2], 1.0)
            group(idx[k:-1:2, :-1], idx[k + 1::2, 1:], shear)
            group(idx[k:-1:2, 1:], idx[k + 1::2, :-1], shear)
        for k in (0, 1, 2, 3):
            if self.n > k + 2:
                a = np.concatenate([idx[i:i + 1] for i in range(k, self.n - 2, 4)])
                group(a, a + 2 * self.m, bend)
            if self.m > k + 2:
                a = np.concatenate([idx[:, j:j + 1] for j in range(k, self.m - 2, 4)], 1)
                group(a, a + 2, bend)

    def normals(self):
        p = self.x.reshape(self.n, self.m, 3)
        n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)).reshape(-1, 3)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    def step(self, force, dt=1 / 60, rounds=14, damping=.985):
        """Apply each point's acceleration for `dt` seconds, then adjust the spacing
        between points."""
        old = self.x.copy()
        self.v = (self.v + dt * force) * damping * self.free[:, None]
        self.x = self.x + dt * self.v
        self.tighten(rounds)
        self.v = (self.x - old) / dt

    def tighten(self, rounds, groups=None, slack=1.0):
        """Move free points towards the spacing in the flat pattern. Threads may be
        shorter than in the pattern, down to the fraction `slack` of their length."""
        for _ in range(rounds):
            for a, b, length, wa, wb in groups or self.groups:
                d = self.x[b] - self.x[a]
                now = np.linalg.norm(d, axis=1)
                over = np.maximum(now - length, 0) + np.minimum(now - slack * length, 0)
                q = (over / np.maximum(now, 1e-9))[:, None] * d
                self.x[a] += wa * q
                self.x[b] -= wb * q

    def settle(self, rounds=10000):
        """Reduce remaining stretch along rows and columns and return the draped
        grid."""
        main = [g for k in (0, 1) for g in self.groups[4 * k:4 * k + 2]]
        self.tighten(rounds, main, slack=.95)
        return self.grid()

    def grid(self):
        return self.x.reshape(self.n, self.m, 3)


def fill(cloth, wind, pressure=22.0, steps=260, gravity=2.0):
    """Return the sail shape after wind pressure and gravity act for `steps` time
    steps."""
    wind = np.asarray(wind, float)
    for i in range(steps):
        n = cloth.normals()
        w = n @ wind
        push = np.sign(w)[:, None] * n * (np.maximum(np.abs(w), .3) * pressure)[:, None]
        cloth.step(push + [0, 0, -gravity], damping=.94)
    return cloth.settle()


def fly(cloth, wind, speed=9.0, steps=300, gust=.45, seed=0, lightness=1.6):
    """Return the flag shape after gusts ripple along it. Increase `gust` for a
    stronger flutter."""
    wind = np.asarray(wind, float)
    side = np.cross((0, 0, 1), wind)
    dt = 1 / 60
    for i in range(steps):
        t = i * dt
        run = cloth.x @ wind
        swing = gust * np.sin(1.9 * run - 11.0 * t + seed) + .5 * gust * np.sin(.9 * run - 5.1 * t + 2.1 * seed + .8 * cloth.x[:, 2])
        air = speed * (wind[None] + swing[:, None] * side + .12 * gust * np.sin(3.1 * t + run)[:, None] * [0, 0, 1])
        rel = air - cloth.v
        n = cloth.normals()
        across = np.sum(rel * n, 1)[:, None] * n
        cloth.step(lightness * across * speed * .5 + .25 * rel * speed * .4 + [0, 0, -9.8], damping=.995)
    return cloth.settle()
