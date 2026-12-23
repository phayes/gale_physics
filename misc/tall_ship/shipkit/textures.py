"""Paint the ship's surfaces from scratch with NumPy. Each set supplies colour and
surface detail, with optional shading data packed into red for occlusion, green
for roughness and blue for metalness.

Image rows start at the bottom. Colour values run from 0 to 1."""

import math
import os

import bpy
import numpy as np

from . import design as d
from . import hull
from .kit import TILE, smooth

GOLD, BOLE = (1.00, .745, .32), (.46, .16, .09)
OCHRE, BLACK, BLUE, RED = (.71, .47, .17), (.075, .070, .068), (.055, .125, .235), (.42, .085, .055)
CREAM = (.955, .885, .735)

# Black artwork on white for the stern flag, from the first frame of `misc/gale_logo.webp`.
LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")


# -- basic tools -------------------------------------------------------------

def noise(shape, scale, seed, stretch=(1, 1), power=1.8):
    """Generate a repeating cloud pattern with values from -1 to 1. Increase `scale`
    for broader patches."""
    rng = np.random.default_rng(seed)
    h, w = shape
    fy, fx = np.fft.fftfreq(h)[:, None] * h * stretch[1], np.fft.rfftfreq(w)[None] * w * stretch[0]
    k = np.hypot(fx, fy)
    amp = 1.0 / (1.0 + (k * scale) ** 2) ** (power / 2)
    amp[0, 0] = 0
    n = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape)) * amp, s=shape)
    return np.clip(n / (n.std() * 2.5), -1, 1)


def mix(a, b, t):
    """Blend two images or colours pixel by pixel. A weight of 0 selects `a` and 1
    selects `b`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a + (b - a) * np.asarray(t, float)[..., None]


def normal_map(height, texel, wrap=True):
    """Turn surface heights into a normal map that shows bumps under changing light.
    Measure heights and the width and height of each pixel in metres."""
    if wrap:
        gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * texel[0])
        gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * texel[1])
    else:
        gy, gx = np.gradient(height, texel[1], texel[0])
    n = np.stack([-gx, -gy, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * .5 + .5


def line(x, period, width, soft):
    """Mark regularly spaced lines with values near 1, fading to 0 between them."""
    dist = np.abs((x / period + .5) % 1 - .5) * period
    return 1 - smooth((dist - width) / soft)


def stroke(mask, pts, width):
    """Paint a curve with soft edges into `mask`, using pixels for positions and
    widths."""
    h, w = mask.shape
    width = np.broadcast_to(width, (len(pts),))
    for (x, y), r in zip(pts, width):
        k = int(r + 2)
        x0, x1, y0, y1 = max(int(x) - k, 0), min(int(x) + k + 1, w), max(int(y) - k, 0), min(int(y) + k + 1, h)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        v = np.clip(r + .7 - np.hypot(xx - x, yy - y), 0, 1)
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], v)


def orm(rough, metal=0.0, ao=1.0):
    r = np.asarray(rough, float)
    return np.stack([np.broadcast_to(ao, r.shape), np.clip(r, .04, 1), np.broadcast_to(metal, r.shape)], -1)


# -- tiling materials ---------------------------------------------------------

def grain(size, seed, fine=1.0):
    """Generate grain along the horizontal texture axis with values from -1 to 1."""
    a = noise((size, size), .5, seed, (22, 1), 1.5)
    b = noise((size, size), .10 / fine, seed + 1, (30, 1), 1.2)
    return np.clip(.6 * a + .6 * b, -1, 1)


def planks(size, seed, count, dark, light, seam=.0045, seam_colour=(.05, .04, .035), butts=True):
    """Paint `count` parallel boards across each repeat of the deck or hull pattern."""
    rng = np.random.default_rng(seed)
    v, u = (np.mgrid[0:size, 0:size] + .5) / size * TILE
    w = TILE / count
    row = (v / w).astype(int) % count
    g = np.zeros((size, size))

    # Vary the grain and colour from board to board.
    base = grain(size, seed)
    for r in range(count):
        sel = row == r
        g[sel] = np.roll(base, (rng.integers(size), rng.integers(size)), (0, 1))[sel]
    tone = rng.uniform(-1, 1, count)[row]
    gap = line(v, w, seam, .003)
    if butts:
        at = rng.uniform(0, TILE, count)[row]
        gap = np.maximum(gap, 1 - smooth((np.abs((u - at + TILE / 2) % TILE - TILE / 2) - .003) / .003))
    c = mix(dark, light, np.clip(.5 + .28 * g + .22 * tone, 0, 1))
    grey = noise((size, size), .4, seed + 7)
    c = mix(c, c.mean(-1, keepdims=True) * np.array([1.02, 1, .96]), np.clip(.35 + .3 * grey, 0, 1))

    # Cover the fasteners with round wooden plugs.
    plug = np.zeros((size, size))
    for r in range(count):
        for x in np.arange(.25, TILE, .5):
            for o in (.28, .72):
                q = np.hypot((u - x - .06 * (r % 3) + 1) % TILE - 1, v - (r + o) * w)
                plug = np.maximum(plug, 1 - smooth((q - .010) / .004))
    c = mix(c, c * .72, plug)
    c = mix(c, seam_colour, gap)
    h = .0012 * g - .005 * gap + .002 * tone - .0008 * plug
    return c, normal_map(h, (TILE / size,) * 2), orm(.72 - .12 * g + .1 * gap)


def timber(size, seed, dark, light, rough=.62, depth=.0014, cracks=.4):
    """Paint continuous wood grain for a single piece of timber."""
    g = grain(size, seed)
    crack = smooth((noise((size, size), .25, seed + 3, (26, 1), 1.1) - .62) / .15) * cracks
    blot = noise((size, size), .5, seed + 5)
    c = mix(dark, light, np.clip(.5 + .33 * g + .22 * blot, 0, 1))
    c = mix(c, np.array(dark) * .35, crack)
    return c, normal_map(depth * g - .004 * crack, (TILE / size,) * 2), orm(rough - .1 * g + .15 * crack)


def paint(size, seed, colour, wood=(.36, .26, .17), wear=.5, rough=.48):
    """Leave patches of exposed wood where the brush strokes have worn away."""
    g = grain(size, seed)
    blot = noise((size, size), .35, seed + 2)
    c = np.array(colour) * (1 + .10 * g + .14 * blot)[..., None]
    chip = smooth((noise((size, size), .12, seed + 4, (5, 1), 1.3) + .3 * g - (1.05 - .45 * wear)) / .10)
    c = mix(c, np.array(wood) * (1 + .2 * g)[..., None], chip)
    return np.clip(c, 0, 1), normal_map(.0008 * g - .0012 * chip, (TILE / size,) * 2), orm(rough + .08 * blot + .25 * chip)


def gilt(size, seed):
    """Show wear in the gold leaf where the red clay beneath it shows through."""
    b, f = noise((size, size), .3, seed), noise((size, size), .05, seed + 1)
    f = noise((size, size), .015, seed + 1)
    wear = smooth((b * .35 + f * .8 - .62) / .3) * .55
    c = mix(np.array(GOLD) * (1 + .06 * b)[..., None], (.80, .54, .20), smooth((noise((size, size), .2, seed + 2) - .1) / .9) * .7)
    c = mix(c, BOLE, wear * .6)
    return np.clip(c, 0, 1), normal_map(.0007 * f, (TILE / size,) * 2), orm(.31 + .07 * b + .2 * wear, 1 - .4 * wear)


def metal(size, seed, colour, tint, rough, metalness, amount=.5):
    """Tint patches of metal to suggest rust or the green coating on aged copper."""
    b, f = noise((size, size), .25, seed), noise((size, size), .04, seed + 1)
    p = smooth((b * .6 + f * .5 - .05) / .8) * amount
    c = mix(np.array(colour) * (1 + .12 * f)[..., None], tint, p)
    return np.clip(c, 0, 1), normal_map(.0012 * f, (TILE / size,) * 2), orm(rough + .15 * b + .2 * p, metalness * (1 - .6 * p))


def copper_colour(shape, z, seed):
    """Return mottled copper colours and the pattern behind them, with more green
    near the waterline."""
    b, f = noise(shape, .10, seed, (1, 1)), noise(shape, .02, seed + 1, (1.5, 1))
    t = np.clip(.35 + .5 * b + .35 * f, 0, 1)
    c = mix((.30, .17, .11), (.44, .27, .17), t)
    green = smooth((z + 1.7) / 1.6) * .75 + .22
    return mix(c, mix((.20, .36, .30), (.40, .58, .49), t), np.clip(green * (.75 + .5 * b), 0, .95)), t


def copper(size, seed):
    v, u = (np.mgrid[0:size, 0:size] + .5) / size * TILE
    c, t = copper_colour((size, size), np.full((size, size), -.6), seed)
    seam = np.maximum(line(v, .4, .003, .004), line(u + .5 * (((v / .4).astype(int)) % 2), 1.0, .003, .004))
    return mix(c, c * .45, seam), normal_map(-.002 * seam + .001 * t, (TILE / size,) * 2), orm(.55 + .2 * t, .45)


def rope(size, seed, dark, light):
    """Twist three strands together with u running lengthwise and v around the rope."""
    v, u = (np.mgrid[0:size, 0:size] + .5) / size
    phase = (u * 24 + v * 3) % 1
    strand = np.sin(np.pi * phase) ** .7
    f = noise((size, size), .03, seed)
    c = mix(dark, light, np.clip(strand * .75 + .25 * f, 0, 1))
    return c, normal_map(.006 * strand, (TILE / size,) * 2), orm(.85 - .1 * strand)


def grating(size, seed):
    c, _, _ = timber(size, seed, (.30, .21, .13), (.50, .37, .24))
    v, u = (np.mgrid[0:size, 0:size] + .5) / size * TILE
    bar = np.maximum(line(u, .125, .024, .003), line(v, .125, .024, .003))
    return mix((.012, .01, .009), c, bar), normal_map(.006 * bar, (TILE / size,) * 2), orm(.95 - .25 * bar)


def hammocks(size, seed):
    """Show the ridges of tightly packed hammock rolls through their canvas cover."""
    v, u = (np.mgrid[0:size, 0:size] + .5) / size * TILE
    f = noise((size, size), .08, seed)
    roll = np.sin(np.pi * ((u / .2 + .05 * f) % 1)) ** .6
    tie = line(v + .01 * f, .18, .008, .01)
    c = mix((.44, .36, .26), (.86, .79, .65), np.clip(roll * .85 + .2 * f, 0, 1))
    return mix(c, (.35, .28, .20), tie * .6), normal_map(.035 * roll - .008 * tie, (TILE / size,) * 2), orm(.92 - .05 * roll)


# -- the hull's own texture ----------------------------------------------------

def vine(mask, metal_height, px, f0, f1, zc, amp, period):
    """Paint a curling gold border along the hull from `f0` to `f1`."""
    to = lambda f, z: ((f + hull.U_START) * px[0], (hull.UNDER + (z + .5) / 8.8 * (1 - hull.UNDER)) * mask.shape[0])
    f = np.arange(f0, f1, .006)
    ph = (f - f0) / period * 2 * np.pi
    stroke(mask, [to(a, zc + amp * .55 * math.sin(b)) for a, b in zip(f, ph)], 2.6)
    n = int((f1 - f0) / (period / 2))
    for i in range(n):
        s = 1 if i % 2 == 0 else -1
        c = (f0 + (i + .5) * period / 2 + .05, zc - s * amp * .12)
        t = np.linspace(0, 1, 260)
        a, r = t * 2.2 * 2 * np.pi, amp * .66 * (1 - t) ** .9
        stroke(mask, [to(c[0] + q * math.sin(b), c[1] + s * q * math.cos(b)) for q, b in zip(r, a)], 2.6 - 1.2 * t)
        stroke(mask, [to(c[0], c[1])], 5.5)
        # Branch leaves off the main curve.
        for k, g in ((.36, .8), (.46, -.7)):
            t = np.linspace(0, 1, 60)
            x0, z0 = c[0] + period * .20, zc + s * amp * .3
            pts = [to(x0 + k * period * .5 * q, z0 + s * amp * g * (q - .7 * q * q)) for q in t]
            stroke(mask, pts, 4.4 * np.sin(np.pi * np.clip(t * .9 + .08, 0, 1)) + .5)


def hull_set(w=4096, h=2048):
    """Paint one hull image for both sides of the ship."""
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    f = (u[0] + .5) / w * hull.U_LENGTH - hull.U_START
    zs = np.linspace(-5, 8.3, 4000)
    z0 = np.interp((v[:, 0] + .5) / h, hull.hull_v(zs), zs)
    F, Z0 = np.meshgrid(f, z0)
    Z = d.row_z(F, Z0)
    shape = (h, w)
    rng = np.random.default_rng(5)

    # Vary the grain and shade across boards about 28 cm wide.
    row = np.floor((Z0 + 10) / .28).astype(int)
    tones = rng.uniform(-1, 1, (64, 12))
    shift = rng.uniform(0, 7, 64)
    seg = np.floor((F + 30 + shift[row % 64]) / 7.0).astype(int) % 12
    tone = tones[row % 64, seg]
    g = np.clip(.6 * noise(shape, .02, 11, (7, 1), 1.4) + .6 * noise(shape, .10, 12, (12, 1), 1.4), -1, 1)
    seam = line(Z0 + 10, .28, .006, .010)
    butt = line(F + 30 + shift[row % 64], 7.0, .006, .012)
    seam = np.maximum(seam, butt)
    nail = (np.hypot((F % .9) - .45, (Z0 + 10) % .28 - .08) < .018) | (np.hypot((F % .9) - .52, (Z0 + 10) % .28 - .2) < .018)
    big = noise(shape, .08, 21)

    # Start the painted stripes at the thick band of reinforcing planks.
    oak = mix((.47, .27, .095), (.80, .55, .21), np.clip(.5 + .28 * g + .26 * tone, 0, 1))
    black = np.array(BLACK) * (1 + .25 * g + .25 * tone)[..., None]
    blue = np.array(BLUE) * (1 + .12 * g + .10 * tone + .15 * big)[..., None]
    c = oak
    is_black = (Z0 < 1.27) | ((Z0 > 2.95) & (Z0 < 3.40)) | ((Z0 > 4.95) & (Z0 < 5.10))
    c = np.where(is_black[..., None], black, c)
    c = np.where((Z0 >= 5.10)[..., None], blue, c)
    rough = np.where(Z0 >= 5.1, .42, np.where(is_black, .50, .46)) - .06 * g + .2 * seam
    metalness = np.zeros(shape)

    # Trace gold scrolls over the blue sides above the guns.
    leaf = np.zeros(shape)
    px = (w / hull.U_LENGTH, 0)
    vine(leaf, None, px, -24.4, d.QD_FRONT - .9, 6.02, .27, 1.5)
    vine(leaf, None, px, d.FC_BACK + .4, 21.6, 6.02, .27, 1.5)
    vine(leaf, None, px, -23.8, d.POOP_FRONT - .9, 7.35, .34, 1.8)
    for p in d.PORTS.values():
        for at in p["at"]:
            leaf *= 1 - ((np.abs(F - at) < p["width"] / 2 + .10) & (Z0 > p["sill"] - .1) & (Z0 < p["head"] + .1))
    for z_line in (5.55, 6.48, 6.92, 7.78):
        leaf = np.maximum(leaf, (np.abs(Z0 - z_line) < .012) * .9)
    rub = smooth((noise(shape, .03, 31) - .35) / .3)
    leaf_seen = leaf * (1 - .6 * rub)
    c = mix(c, np.array(GOLD) * (1 + .15 * big)[..., None], leaf_seen)
    rough = rough * (1 - leaf_seen) + .34 * leaf_seen
    metalness = np.maximum(metalness, leaf_seen * .9)

    # Cover the submerged hull with copper plates.
    cu, t = copper_colour(shape, Z, 41)
    plate_row = np.floor((Z0 + 10) / .36).astype(int)
    pu = F + .6 * (plate_row % 2)
    plate = np.random.default_rng(6).uniform(-1, 1, (40, 60))[plate_row % 40, np.floor(pu / 1.2).astype(int) % 60]
    joint = np.maximum(line(Z0 + 10, .36, .006, .012), line(pu, 1.2, .006, .012))
    cu = cu * (1 + .16 * plate)[..., None]
    cu = mix(cu, cu * .45, joint)
    under = 1 - smooth((Z - .28) / .02)
    c = mix(c, cu, under)
    rough = rough * (1 - under) + (.5 + .25 * t) * under
    metalness = metalness * (1 - under) + .4 * under

    # Darken seams and nail heads, streak the openings with grime and weather the
    # waterline with salt and algae.
    c = mix(c, c * .38, seam * (1 - under))
    c = mix(c, c * .62, nail * (1 - under) * .8)
    streak = np.zeros(shape)
    drip = noise((1, w), .004, 51, power=1.0)[0] * .5 + .5
    sources = [(p["at"], p["width"] * .55, p["sill"], 1.5) for k, p in d.PORTS.items()]
    sources += [(np.arange(-18.5, 20, 3.55), .12, 3.2, 2.2), (np.arange(-19, 19, 5.3), .16, 4.95, 1.9), ([21.0, 21.8], .3, 3.0, 2.6)]
    for ats, wd, top, length in sources:
        for at in ats:
            near = np.exp(-((F - at) / wd) ** 4)
            fall = np.clip((top - Z0) / length, 0, 1)
            streak = np.maximum(streak, near * (Z0 < top) * (1 - fall) ** 1.3 * (.35 + .65 * drip[None]))
    c = mix(c, mix(c, (.12, .09, .065), np.full(shape, .75)), streak * .62 * (1 - under * .6))
    ring = np.zeros(shape)
    for p in d.PORTS.values():
        for at in p["at"]:
            q = np.hypot(np.maximum(np.abs(F - at) - p["width"] / 2, 0), np.maximum(np.abs(Z0 - (p["sill"] + p["head"]) / 2) - (p["head"] - p["sill"]) / 2, 0))
            ring = np.maximum(ring, 1 - smooth(q / .22))
    c = mix(c, c * .55, ring * .7)
    bleach = np.clip(.5 + .8 * big, 0, 1) * smooth((Z0 - 1.3) / 3) * (1 - leaf_seen)
    c = mix(c, c * .8 + .13, bleach * .35)
    salt = np.exp(-((Z - .55 - .25 * drip[None]) / .28) ** 2) * (.4 + .6 * drip[None])
    c = mix(c, (.62, .62, .56), salt * .34)
    slime = np.exp(-((Z - .12 - .12 * drip[None]) / .16) ** 2)
    c = mix(c, (.10, .17, .09), slime * .6)
    rough = np.clip(rough + .22 * streak + .15 * salt - .2 * slime, .1, 1)

    height = .0016 * g + .004 * tone * (1 - under) - .010 * seam * (1 - under) - .004 * joint * under + .004 * leaf_seen
    texel = (hull.U_LENGTH / w, 8.8 / (h * (1 - hull.UNDER)))
    return np.clip(c, 0, 1), normal_map(height, texel, False), orm(rough, metalness)


# -- canvas and bunting ---------------------------------------------------------

def sail(width, height, seed, reefs=(), size=1024, diagonal=False, points=True, patches=2):
    """Paint seams, reinforced edges and wear for a sail sized in metres. For a
    triangular sail, set `diagonal` to align the panels with the long edge of the
    lower left triangle."""
    v, u = (np.mgrid[0:size, 0:size] + .5) / size
    x, y = (u - .5) * width, v * height
    if diagonal:
        x = (u + v - 1) * width * .72
    f, b, big = noise((size, size), .015, seed), noise((size, size), .12, seed + 1), noise((size, size), .5, seed + 2)
    rng = np.random.default_rng(seed)
    cloth = np.floor(x / .61 + 100).astype(int)
    tone = rng.uniform(-1, 1, 256)[cloth % 256]
    c = np.array(CREAM) * (1 + .035 * tone + .025 * f + .05 * b + .05 * big)[..., None]
    c = mix(c, c * np.array([.86, .76, .60]), np.clip(.30 + .8 * big + .5 * b, 0, 1) * .35)

    # Overlap adjoining panels of canvas at each seam.
    s = (x / .61 + 100) % 1 * .61
    seam = np.maximum(np.exp(-((s - .012) / .010) ** 2), np.exp(-((s - .046) / .010) ** 2))
    lap = (s < .055).astype(float)
    c = mix(c, c * [.80, .75, .68], seam * .60)
    c = mix(c, c * [.96, .945, .92], lap)
    h = .004 * lap - .002 * seam + .0015 * f

    # Add vertical strips and reinforced rows of ties for shortening the sail in strong
    # wind.
    band = np.zeros_like(x)
    for r in reefs:
        q = np.abs(v - r) * height
        band = np.maximum(band, 1 - smooth((q - .15) / .015))
        edge = np.exp(-((q - .15) / .015) ** 2)
        c = mix(c, c * .72, edge * .8)
        if points:
            hole = np.hypot((x + 50) % .61 - .30, (v - r) * height)
            c = mix(c, (.20, .15, .10), 1 - smooth((hole - .026) / .02))
            tail = (np.abs((x + 50) % .61 - .30 + .02 * np.sin(y * 9)) < .014) & ((r - v) * height > 0) & ((r - v) * height < .62)
            c = mix(c, (.46, .38, .26), tail * .9)
            h = h + .008 * tail
    # Fold and stitch the outer edge.
    edge = np.minimum(np.minimum(u, 1 - u) * width, np.minimum(v, 1 - v) * height)
    if diagonal:
        edge = np.minimum(np.minimum(u * width, v * height), np.maximum(1 - u - v, 0) * width * .72)
    band =np.maximum(band, 1 - smooth((edge - .22) / .015))
    c = mix(c, c * .75, np.exp(-((edge - .22) / .015) ** 2) * .8)
    c = mix(c, c * [.97, .94, .88], band)
    h = h + .003 * band
    c = mix(c, (.36, .28, .19), 1 - smooth((edge - .035) / .01))

    # Reinforce the corners and add signs of use, including stains and repairs.
    for cx, cy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        q = np.hypot((u - cx) * width, (v - cy) * height)
        c = mix(c, c * [.93, .88, .80], 1 - smooth((q - 1.1) / .03))
        c = mix(c, c * [.80, .68, .52], np.exp(-(q / .7) ** 2) * .7)
    mildew = smooth((noise((size, size), .06, seed + 9) * .5 + big * .5 - .25) / .5)
    c = mix(c, c * [.84, .79, .68], mildew * .28)
    rain = noise((size, size), .10, seed + 12, (.8, 10), 1.4)
    c = mix(c, c * [.86, .81, .72], np.clip(rain, 0, 1) * .32)
    for _ in range(patches):
        cx, cy, pw, ph = rng.uniform(.15, .85), rng.uniform(.15, .8), rng.uniform(.3, .55), rng.uniform(.3, .6)
        q = np.maximum(np.abs((u - cx) * width) - pw, np.abs((v - cy) * height) - ph)
        c = mix(c, np.array(CREAM) * rng.uniform(.86, 1.0) * [1, .97, .92], (1 - smooth(q / .01)) * .85)
        c = mix(c, c * .62, np.exp(-((q + .03) / .014) ** 2) * .8)
    return np.clip(c, 0, 1), normal_map(h, (width / size, height / size), False), None


def star(mask, cx, cy, r, points=8, inner=.42, turn=0.0):
    """Draw a compass star in `mask` using pixel coordinates."""
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.arctan2(yy - cy, xx - cx) + turn
    rad = np.hypot(xx - cx, yy - cy)
    sector = np.abs(((a / (2 * np.pi) * points) + .5) % 1 - .5) * 2 * np.pi / points
    # Join each tip to its neighbouring notch with a straight line.
    ang = np.pi / points
    p1, p2 = np.array([r, 0.0]), np.array([r * inner * math.cos(ang), r * inner * math.sin(ang)])
    e = p2 - p1
    nx, ny = e[1], -e[0]
    k = (nx * p1[0]) / np.maximum(nx * np.cos(sector) + ny * np.sin(sector), 1e-6)
    mask[:] = np.maximum(mask, np.clip(k - rad + .5, 0, 1))


def bunting(c, seed, width, height):
    """Add woven fibres, seams and faded patches to the flag design."""
    h, w = c.shape[:2]
    v, u = (np.mgrid[0:h, 0:w] + .5) / [[[h]], [[w]]]
    f, big = noise((h, w), .02, seed), noise((h, w), .4, seed + 1)
    seam = line(v * height, .46, .006, .012)
    c = c * (1 + .05 * f + .10 * big)[..., None]
    c = mix(c, c * .72, seam * .7)
    c = mix(c, c * .75 + .18, smooth((u - .55) / .6) * .35)
    hoist = u * width < .10
    c = np.where(hoist[..., None], np.array(CREAM) * .9, c)
    return np.clip(c, 0, 1), normal_map(.003 * seam + .001 * f, (width / w, height / h), False), None


def enlarge(a, n, axis):
    """Resize a greyscale image to `n` pixels high (`axis=0`) or wide (`axis=1`).
    Blend neighbouring pixels to keep curves smooth."""
    a = np.moveaxis(a, axis, 0)
    x = (np.arange(n) + .5) * len(a) / n - .5
    i = np.floor(x).astype(int)
    t = (x - i)[:, None]
    p = [a[np.clip(i + k, 0, len(a) - 1)] for k in (-1, 0, 1, 2)]
    out = p[1] + .5 * t * (p[2] - p[0] + t * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + t * (3 * (p[1] - p[2]) + p[3] - p[0])))
    return np.moveaxis(out, 0, axis)


def logo(width):
    """Crop the logo and resize it to `width` pixels wide, keeping its proportions.
    Rows run from bottom to top, with 1 for the drawing and 0 for the background."""
    img = bpy.data.images.load(LOGO)
    w, h = img.size
    ink = 1 - np.array(img.pixels[:], np.float32).reshape(h, w, 4)[..., 0]
    bpy.data.images.remove(img)
    rows, cols = np.nonzero(ink.max(1) > .5)[0], np.nonzero(ink.max(0) > .5)[0]
    ink = ink[rows[0] - 2:rows[-1] + 3, cols[0] - 2:cols[-1] + 3]
    scale = width / ink.shape[1]
    ink = enlarge(enlarge(ink, round(ink.shape[0] * scale), 0), width, 1)

    # Sharpen the outline so the transition spans about one pixel.
    return np.clip((ink - .5) * max(scale, 1) + .5, 0, 1)


def flag_ensign(w=2048, h=1280):
    """Paint the Gale weasel in white on the crimson flag at the stern.
    The weasel faces the pole, so the logo matches the original when the
    pole is on the right."""
    m = np.zeros((h, w))
    mark = logo(round(w * .80))[:, ::-1]
    y, x = (h - mark.shape[0]) // 2, round(w * .515 - mark.shape[1] / 2)
    m[y:y + mark.shape[0], x:x + mark.shape[1]] = mark
    return bunting(mix(np.array([.56, .055, .06]), np.array([.94, .93, .90]), m), 71, 6.8, 4.25)


def flag_blue(w=768, h=512):
    """Border the blue command flag in cream and curl a gold spiral across it."""
    c = np.tile(np.array([.05, .11, .27]), (h, w, 1))
    v, u = np.mgrid[0:h, 0:w]
    edge = np.minimum(np.minimum(u, w - u), np.minimum(v, h - v))
    c = mix(c, CREAM, edge < h * .10)
    m = np.zeros((h, w))
    for k in range(3):
        t = np.linspace(0, 1, 900)
        a, r = k * 2.094 + t * 4.4, h * .32 * t ** .8 + 3
        stroke(m, [(w * .5 + q * math.cos(b), h * .5 + q * math.sin(b)) for q, b in zip(r, a)], 3 + 15 * np.sin(np.pi * t) ** 1.2)
    return bunting(mix(c, (.93, .70, .24), m), 73, 3.6, 2.4)


def flag_checks(w=768, h=512):
    """Divide the flag into alternating cream and crimson quarters."""
    v, u = np.mgrid[0:h, 0:w]
    q = (u < w / 2) ^ (v < h / 2)
    return bunting(np.where(q[..., None], np.array([.56, .055, .06]), np.array(CREAM)), 75, 2.7, 1.8)


def flag_pennant(w=2048, h=128):
    """Place a compass star at the fixed end of a long pennant with crimson and cream
    stripes."""
    v, u = np.mgrid[0:h, 0:w]
    c = np.where((v > h / 2)[..., None], np.array([.56, .055, .06]), np.array(CREAM))
    c = np.where((u < w * .13)[..., None], np.array([.05, .11, .27]), c)
    m = np.zeros((h, w))
    star(m, w * .07, h * .5, h * .36)
    return bunting(mix(c, (.93, .70, .24), m), 77, 14.0, .9)


# -- output -----------------------------------------------------------------------

SETS = {
    "hull": hull_set,
    "deck": lambda: planks(1024, 100, 10, (.40, .32, .23), (.76, .67, .53)),
    "oak": lambda: timber(1024, 110, (.23, .135, .07), (.52, .34, .19)),
    "pine": lambda: timber(1024, 120, (.52, .31, .12), (.83, .59, .29), rough=.42, depth=.0008, cracks=.25),
    "black_paint": lambda: paint(512, 130, BLACK, wear=.35, rough=.45),
    "yellow_paint": lambda: paint(512, 135, OCHRE, wear=.35),
    "blue_paint": lambda: paint(512, 140, BLUE, wear=.25, rough=.40),
    "red_paint": lambda: paint(512, 145, RED, wear=.45),
    "cream_paint": lambda: paint(512, 150, (.80, .74, .60), wear=.35),
    "gilt": lambda: gilt(512, 160),
    "iron": lambda: metal(512, 170, (.115, .115, .12), (.23, .13, .08), .48, .65, .35),
    "bronze": lambda: metal(512, 175, (.66, .46, .24), (.25, .36, .28), .32, 1.0, .45),
    "copper": lambda: copper(512, 180),
    "tarred_rope": lambda: rope(256, 190, (.035, .028, .022), (.17, .13, .095)),
    "hemp_rope": lambda: rope(256, 195, (.30, .22, .13), (.70, .57, .39)),
    "grating": lambda: grating(512, 200),
    "hammocks": lambda: hammocks(512, 205),
    "sail_course": lambda: sail(21.5, 11.5, 300, (.84, .69), patches=3),
    "sail_topsail": lambda: sail(18.5, 13.5, 310, (.87, .76, .65), patches=2),
    "sail_topgallant": lambda: sail(12.5, 7.0, 320, (), patches=1),
    "sail_stay": lambda: sail(12.0, 12.0, 330, (), patches=2, diagonal=True),
    "sail_spanker": lambda: sail(10.5, 11.0, 340, (.14, .27), patches=1),
    "flag_ensign": flag_ensign, "flag_blue": flag_blue, "flag_checks": flag_checks, "flag_pennant": flag_pennant,
}


def save(path, pixels, colour):
    """Save a PNG with the first array row at the bottom."""
    h, w = pixels.shape[:2]
    img = bpy.data.images.new("tmp", w, h, alpha=False)
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    data = np.ones((h, w, 4), np.float32)
    data[..., :3] = pixels
    img.pixels.foreach_set(data.ravel())
    img.filepath_raw, img.file_format = path, "PNG"
    img.save()
    bpy.data.images.remove(img)


def paint_all(folder, only=None):
    """Paint sets whose colour image is missing. Pass names in `only` to repaint
    those sets even if they already exist."""
    os.makedirs(folder, exist_ok=True)
    for name, make in SETS.items():
        path = os.path.join(folder, name)
        if only is None and os.path.exists(path + "_colour.png"):
            continue
        if only is not None and name not in only:
            continue
        colour, normal, orm = make()

        # Save the colour image last, since its presence marks the set as complete.
        for suffix, pixels in (("normal", normal), ("orm", orm), ("colour", colour)):
            if pixels is not None:
                save(f"{path}_{suffix}.png", pixels, suffix == "colour")
        print("painted", name, flush=True)
