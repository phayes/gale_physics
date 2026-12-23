"""Build the carving at the bow of the ship. The weasel from the Gale logo
steps onto a curl of wind with leaves streaming past its shoulders.

Measure positions in metres from the carving's origin. Positive x points
forward, positive y to the weasel's left and positive z up."""

import math

import numpy as np

from .carving import Clay, scroll
from .kit import Frame, Mesh, lerp, spline, unit, vec

SPINE = [(-1.20, .14), (-.88, .38), (-.42, .32), (-.04, .34), (.24, .58), (.42, .88), (.64, 1.13)]  # Back in side view, from hips to head (x, z).
TAIL = [(-1.36, .12), (-1.66, .10), (-1.88, .32), (-1.84, .72), (-1.96, 1.06), (-2.16, 1.20)]       # Tail in side view, from base to tip (x, z).
HIND_FEET = [(-1.12, -.48), (-.78, -.48)]  # Back paws (x, z), right then left.
FORE_FOOT = (-.02, -.50)                   # Right front paw (x, z). The left paw is raised.
HEAD_PITCH = 20                            # Upward tilt of the head in degrees from the local x axis.


def flat_point(p, y=0.0):
    return vec(p[0], y, p[1])


class Spine:
    """Follow the curve of the back from the hips (`t = 0`) to the head (`t = 1`)."""

    def __init__(self, points):
        self.line = spline(points, 60)

    def at(self, t):
        return self.line[round(t * 59)]

    def way(self, t):
        i = round(t * 59)
        return unit(self.line[min(i + 1, 59)] - self.line[max(i - 1, 0)])

    def around(self, t, angle, side=1):
        """Return an outward direction at position `t` along the spine.
        Measure `angle` in radians from the top of the back towards the
        left (`side = 1`) or right (`side = -1`)."""
        w = self.way(t)
        return vec(-w[2], 0, w[0]) * math.cos(angle) + vec(0, side * math.sin(angle), 0)


def carve_line(c, points, radius, n=9):
    """Cut a rounded groove through `points`. Set `radius` in metres."""
    pts = spline(points, n)
    for a, b in zip(pts[:-1], pts[1:]):
        c.bar(a, b, radius, radius, .012, carve=True)


def paw(c, p, way):
    """Add a paw at `p` with four rounded toes pointing in direction `way`."""
    c.egg(p + way * .05, (.095, .075, .060) if abs(way[0]) > .7 else (.065, .075, .090), .03)
    for i in range(4):
        o = vec(0, (i - 1.5) * .038, 0)
        c.bar(p + way * .07 + o, p + way * (.165 - .012 * abs(i - 1.5)) + o - vec(0, 0, .012), .024, .019, .006)


def body(c, back):
    c.rod([flat_point(p) for p in SPINE], (.255, .26, .215, .235, .225, .205, .185), .10, flat=.90, n=16)
    hips, chest = back.at(.06), back.at(.50)
    for s in (-1, 1):
        c.egg(hips + [.02, s * .16, -.05], (.29, .15, .27), .10)
        c.egg(chest + back.way(.5) * .02 + [0, s * .15, -.05], (.20, .12, .25), .09)
        carve_line(c, [hips + [.20, s * .27, .20], hips + [.33, s * .285, .02], hips + [.26, s * .29, -.16], hips + [.10, s * .30, -.28]], .034)

    # Bend both back legs so the weasel crouches low over its paws.
    for s, foot in zip((-1, 1), HIND_FEET):
        f = flat_point(foot, s * .23)
        h = hips + [.02, s * .20, -.10]
        knee, hock = lerp(h, f, .50) + [.17, s * .03, .06], f + [-.15, 0, .13]
        c.rod([h, knee, hock], (.17, .115, .062), .06, n=7)
        c.bar(hock, f + [-.02, 0, 0], .058, .062, .04)
        paw(c, f, vec(1, 0, 0))

    # Plant the right front paw and let the raised left paw point down.
    root, f = shoulder(back), flat_point(FORE_FOOT, -.20)
    c.rod([root + [0, -.17, 0], lerp(root, f, .5) + [-.05, -.22, .02], f + [-.02, 0, .10]], (.145, .092, .062), .07, n=7)
    c.bar(f + [-.02, 0, .10], f, .060, .064, .03)
    paw(c, f, vec(1, 0, 0))
    wrist, f = root + [.47, .21, .04], root + [.58, .20, -.10]
    c.rod([root + [.02, .17, 0], root + [.24, .21, -.13], wrist], (.145, .090, .062), .07, n=7)
    c.bar(wrist, f, .060, .058, .03)
    paw(c, f, unit(vec(.25, 0, -1)))


def shoulder(back):
    return back.at(.47) + [.04, 0, -.10]


def head(c):
    """Shape the head with round ears and a face that tapers to a blunt nose."""
    a = math.radians(HEAD_PITCH)
    f = Frame(flat_point(SPINE[-1]), vec(math.cos(a), 0, math.sin(a)), (0, 1, 0), vec(-math.sin(a), 0, math.cos(a)))
    at = lambda x, y, z: f((x, y, z))
    c.egg(at(-.02, 0, .0), (.270, .205, .150), .09)
    c.bar(at(.10, 0, -.005), at(.30, 0, -.015), .142, .098, .07)
    c.bar(at(.28, 0, -.01), at(.395, 0, -.01), .096, .076, .03)
    c.bar(at(.02, 0, -.09), at(.33, 0, -.078), .10, .052, .05)
    c.egg(at(.428, 0, .018), (.044, .052, .042), .012)
    for s in (-1, 1):
        # Round out the muzzle, then cut the mouth and set the eye below the brow.
        c.egg(at(.33, s * .046, -.022), (.070, .054, .052), .025)
        c.bar(at(.415, s * .050, -.062), at(.19, s * .125, -.052), .018, .015, .008, carve=True)
        c.egg(at(.155, s * .126, .048), (.066, .036, .050), .012, carve=True)
        c.egg(at(.158, s * .106, .048), (.045, .040, .042), .003)
        c.bar(at(.08, s * .118, .108), at(.235, s * .080, .092), .020, .012, .02)

        # Tilt the ear forward and hollow out the centre inside the raised rim.
        e = at(-.115, s * .190, .085)
        out = unit(f.r[0] * .45 + f.r[1] * s * .85 + f.r[2] * .20)
        ey = unit(np.cross(out, f.r[0]))
        ex = np.cross(ey, out)
        c.egg(e - out * .02, (.085, .06, .085), .03)
        rim = [e + (ex * math.cos(q) + ey * math.sin(q)) * .092 + out * .02 for q in np.linspace(0, 2 * math.pi, 15)]
        for p, q in zip(rim[:-1], rim[1:]):
            c.bar(p, q, .027, .027, .012)
        c.egg(e - out * .015, (.085, .085, .085), .010)
        c.egg(e + out * .070, (.074, .074, .074), .010, carve=True)
        c.egg(at(.462, s * .024, .010), (.012, .010, .012), .006, carve=True)


def fur(c, back):
    # Sweep the fur back from the neck and hips as if caught in the wind.
    for t, angle, long in ((.93, .50, .44), (.93, 1.15, .36), (.85, .22, .50), (.84, .80, .46), (.77, .50, .38)):
        for s in (-1, 1):
            o, aft = back.around(t, angle, s), unit(vec(-1, 0, -.16))
            r = back.at(t) + o * .125
            c.rod([r + back.way(t) * .10, r + o * .035 + aft * long * .30, r + o * .055 + aft * long * .68, r + o * .10 + aft * long + [0, 0, .06]],
                  (.085, .080, .046, .006), .012, n=8)
    for q in np.linspace(-1, 1, 5):
        r = back.at(.20 - .03 * abs(q)) + back.around(.2, 0) * .20 + [0, q * .16, 0]
        c.rod([r, r + [-.18, 0, .06], r + [-.36, q * .03, .02], r + [-.50, q * .05, .06]], (.060, .050, .030, .006), .018, n=6)

    # A raised ridge on each side outlines the throat.
    for s in (-1, 1):
        c.rod([back.at(t) + back.around(t, math.pi - angle, s) * [1, .9, 1] * r for t, angle, r in
               ((.50, .70, .29), (.62, .80, .275), (.75, .85, .262), (.88, .90, .240), (.99, 1.05, .205))], (.034, .036, .034, .024), .008, n=14)


def tail(c, hips):
    """Curve the tail upwards and fan out the fur at the tip."""
    p = [flat_point(q) for q in TAIL]
    c.rod([hips] + p, (.17, .13, .10, .125, .150, .135, .06), .05, n=22)
    way = unit(p[-1] - p[-2])
    up = unit(np.cross(way, (0, 1, 0)))
    for i in range(9):
        a = i / 9 * 2 * math.pi
        o = up * math.cos(a) + vec(0, math.sin(a), 0)
        tip = p[-1] + way * (.12 + .07 * math.cos(3 * a)) + o * (.13 if i % 2 else .07) - [0, 0, .05 * (i % 3)]
        r = p[-3] + (p[-2] - p[-3]) * (.25 + .3 * (i % 2)) + o * .085
        c.rod([r, p[-2] + o * .125, lerp(p[-1], tip, .3) + o * .07, tip], (.055, .052, .034, .005), .012, n=8)


def gust(c):
    """Shape three curved ridges beneath the paws to suggest a gust of wind."""
    for s, w in ((-1, .115), (0, .14), (1, .115)):
        y = s * .19
        c.rod([(-1.62, y * .5, -1.02), (-1.20, y, -.72), (-.70, y, -.66), (-.30, y, -.71), (-.05, y * .8, -.61), (.02, y * .6, -.49)],
              (.05, w, w, w, w * .8, .045), .035, n=16)
    c.rod([(-1.58, 0, -1.12), (-1.05, 0, -1.10), (-.72, 0, -1.04), (-.38, 0, -.82)], (.09, .17, .17, .09), .10, n=9)


def carved_leaf(mb, frame, length, width, curl=.10):
    """Add a gold leaf with raised veins. In `frame`, the tip points along
    positive x and the veins face positive z."""
    t, s = np.linspace(0, 1, 7), np.linspace(-1, 1, 5)
    half = width / 2 * np.sin(np.pi * t ** .8) ** .9
    top = lambda a, b, lift=0: vec(a * length, b * np.interp(a, t, half), lift + curl * length * math.sin(math.pi * a * .9)
                                   + width * (.10 * (1 - b * b) - .22 * abs(b) * (1 - a)))
    pts = np.array([[top(a, b) for b in s] for a in t])
    mb.grid(frame(pts), None, "gilt")
    mb.grid(frame(pts - [0, 0, .022]), None, "gilt", flip=True)
    mb.tube(frame(np.array([top(a, 0, .008) for a in np.linspace(-.12, .96, 5)])), np.linspace(.020, .007, 5), "gilt", n=4)
    for a in (.26, .52):
        for q in (-1, 1):
            mb.tube(frame(np.array([top(a, 0, .006), top(a + .15, q * .72, .008)])), np.array([.011, .005]), "gilt", n=3)


def leaves(mb, start):
    """Trail six leaves back from `start` on a stem along the weasel's left side."""
    p = spline([start + q for q in ([0, 0, 0], [-.14, .33, .22], [-.55, .35, .30], [-1.00, .41, .16], [-1.42, .39, .30], [-1.70, .33, .52])], 24)
    mb.tube(p, np.linspace(.040, .012, 24), "gilt", n=5)
    for i, side, length, width in ((3, 1, .58, .26), (7, -1, .56, .25), (11, 1, .60, .27), (15, -1, .52, .23), (19, 1, .48, .22), (23, -1, .40, .18)):
        way, out = unit(p[min(i + 1, 23)] - p[i - 1]), unit(vec(.10, 1, .12))
        up = unit(np.cross(way, out))
        up = up if up[2] > 0 else -up
        x = unit(way + side * up * (.62 if i < 23 else .05))
        out = unit(out - x * (out @ x))
        carved_leaf(mb, Frame(p[i] + out * .02, x, np.cross(out, x), out), length, width)


def weasel(frame):
    """Return the weasel and its decorations as one mesh. Place the origin
    of `frame` below the weasel's chest at the bow."""
    c = Clay((-2.42, -.52, -1.62), (1.55, .52, 2.02), .018)
    back = Spine([flat_point(p) for p in SPINE])
    body(c, back)
    head(c)
    fur(c, back)
    tail(c, back.at(.06))
    mb = c.mesh(frame, 5800, fine=(flat_point(SPINE[-1]) + [.12, 0, .05], .40, .03))
    c = Clay((-1.80, -.40, -1.40), (.24, .40, -.38), .03)
    gust(c)
    mb.join(c.mesh(frame, 900))

    # Mirror only the leaves and scrolls so the paws keep their different poses.
    m = mb.mark()
    trim = Mesh()
    for x, z, size, lean, curl in ((-.30, -.92, .40, .55, 0), (-.78, -1.00, .46, .25, .9), (-1.24, -1.00, .40, .05, .9)):
        way = vec(math.cos(lean), 0, math.sin(lean))
        scroll(trim, Frame((x, .20, z), way, np.cross((0, 1, 0), way), (0, 1, 0)), size, hand=-1, width=.13, tail=curl, n=16)
    leaves(trim, shoulder(back) + [.02, .05, .12])
    mb.join(trim.transformed(frame))
    mb.mirror(m)
    return mb
