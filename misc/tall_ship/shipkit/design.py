"""Set the hull shape, deck levels, gun openings and dimensions of the poles that
carry the sails. Distances are in metres, with `f` measured forward from midship
and `z` up from the waterline.

The rise of the decks towards the ends is called sheer. Heights marked `z0` refer
to the lowest point of that curve."""

import numpy as np

from .kit import curve, lerp, smooth

NAME = "GALE"        # Ship name shown on the stern and stored in `ship.json`.
FIGUREHEAD = "weasel"  # Choose "weasel" or "horse" for the carving at the front of the ship.
F_LOW = 2.0          # Forward position where the decks are lowest.
KEEL_Z = -5.0        # Height of the lowest planks relative to the waterline.
DRAUGHT = 5.45       # Depth of the keel below the waterline.

# Base levels of the gun decks and raised decks before adding sheer.
LOWER_DECK, UPPER_DECK, QUARTER_DECK, POOP_DECK = 1.05, 3.20, 5.30, 7.35
FORECASTLE = 5.30

# Along the ship, these mark the front of the quarterdeck, the back of the
# raised bow deck (forecastle) and the front of the highest rear deck (poop).
QD_FRONT, FC_BACK, POOP_FRONT = 0.9, 12.4, -13.6

# Base heights of the sides beside the open middle deck, bow deck and two raised decks
# at the stern.
TOP_WAIST, TOP_FC, TOP_QD, TOP_POOP = 5.40, 6.60, 6.75, 8.15

# Each gun opening has a bottom and top height (`z0`), width and supporting deck level.
# The entries in `at` locate the centres along the ship.
PORTS = {
    "Lower": dict(sill=1.62, head=2.50, width=0.98, deck=LOWER_DECK,
                  at=[-14.05 + 3.55 * i for i in range(10)]),
    "Upper": dict(sill=3.80, head=4.58, width=0.86, deck=UPPER_DECK,
                  at=[-19.05] + [-15.83 + 3.55 * i for i in range(10)]),
    "Quarter": dict(sill=5.72, head=6.30, width=0.72, deck=QUARTER_DECK,
                    at=[-11.9, -9.1, -6.3, -0.9]),
    "Forecastle": dict(sill=5.72, head=6.30, width=0.70, deck=FORECASTLE, at=[13.3, 17.7]),
}

# At each height, these curves give the half-width amidships and the positions
# of the stern and bow.
_bmid = curve([-5.0, -4.93, -4.75, -4.4, -3.8, -3.0, -2.0, -0.8, 0.6, 1.5],
              [0.20, 1.60, 2.90, 4.00, 4.85, 5.45, 5.88, 6.12, 6.20, 6.20])
stern_f = curve([-5.0, 0.0, 2.6, 3.1, 3.7, 4.3, 4.8, 9.0, 12.0],
                [-21.3, -21.75, -22.0, -22.75, -23.45, -23.9, -24.1, -25.15, -25.95])
stem_f = curve([-5.0, -4.7, -4.0, -3.0, -1.5, 0.5, 3.0, 8.0],
               [16.6, 18.3, 20.0, 21.2, 22.15, 22.75, 23.1, 23.5])


def sheer(f):
    """Return the rise in metres at `f` relative to the lowest part of the deck."""
    d = np.asarray(f, float) - F_LOW
    return np.where(d < 0, 1.55 * (np.abs(d) / 24.0) ** 2.0, 1.00 * (np.abs(d) / 21.0) ** 2.1)


def row_z(f, z0):
    """Return the height of a row at `f` from its base level `z0`. The rise fades
    towards the keel."""
    return z0 + sheer(f) * smooth((np.asarray(z0, float) + 3.8) / 4.6)


def half(f, z):
    """Return the distance from the centreline to the hull at `f` and actual height
    `z`."""
    f, z = np.broadcast_arrays(np.asarray(f, float), np.asarray(z, float))
    b = _bmid(z) * (1.0 - 0.155 * smooth((z - 1.3) / 6.6))

    # The bow narrows to a finer point below the waterline.
    t = smooth((z + 5.0) / 7.5)
    xi = np.clip((f - 5.0) / (stem_f(z) - 5.0), 0.0, 1.0)
    fore = (1.0 - xi ** lerp(1.75, 2.9, t)) ** lerp(1.15, 0.60, t)

    # The stern tapers to a post below the water and widens to a flat back above it.
    wide = 0.80 * smooth((z - 0.9) / 3.4)
    t = smooth((z + 4.5) / 7.0)
    xi = np.clip((-1.0 - f) / (-1.0 - stern_f(z)), 0.0, 1.0)
    aft = wide + (1.0 - wide) * (1.0 - xi ** lerp(1.55, 2.6, t)) ** lerp(1.5, 0.85, t)
    return np.maximum(b * fore * aft, 0.17)


def side_normal(f, z0, side=1):
    """Return a unit vector perpendicular to the hull and pointing outwards. Use 1
    for port and -1 for starboard."""
    z, e = float(row_z(f, z0)), 0.05
    df = float(half(f + e, z) - half(f - e, z)) / (2 * e)
    dz = float(half(f, z + e) - half(f, z - e)) / (2 * e)
    n = np.array([-df, 1.0, -dz]) / np.sqrt(1 + df * df + dz * dz)
    return n * [1, side, 1]


def side_point(f, z0, out=0.0, side=1):
    """Locate a point on the hull at row `z0` and move it `out` metres along the
    outward normal."""
    z = row_z(f, z0)
    n = side_normal(f, z0, side)
    return np.array([float(f), side * float(half(f, z)), float(z)]) + out * n


def top_z0(f):
    """Return the base height of the side at `f` before adding sheer."""
    if f > FC_BACK:
        return TOP_FC
    if f > QD_FRONT:
        return TOP_WAIST
    return TOP_QD if f > POOP_FRONT else TOP_POOP


def deck_z(f, y, deck):
    """Return the deck height at forward position `f` and sideways offset `y`,
    including the gentle arch across the deck."""
    z = row_z(f, deck)
    return z + 0.16 * (1.0 - (np.asarray(y) / 6.2) ** 2)


# Each mast has a position at 3 m above water and a forward lean per metre of height.
# Sections give bottom height, top height and reference radius, while `top` and `trees`
# locate the platform and upper crossbars.
MASTS = {
    "Fore": dict(f=16.4, rake=0.000, sections=[(-4.3, 21.6, .39), (17.6, 33.0, .235), (31.0, 45.2, .135)],
                 top=18.0, trees=31.3),
    "Main": dict(f=-2.6, rake=-0.018, sections=[(-4.5, 24.6, .43), (20.1, 37.4, .26), (35.2, 50.6, .15)],
                 top=20.5, trees=35.5),
    "Mizzen": dict(f=-16.0, rake=-0.045, sections=[(-3.0, 19.4, .30), (16.0, 28.6, .18), (26.9, 39.5, .105)],
                   top=16.4, trees=27.1),
}
# Forward offset of each upper mast section from the one beneath it.
MAST_STEP = {"Fore": 0.62, "Main": 0.66, "Mizzen": 0.48}


def mast_f(mast, z, section=0):
    """Return the forward position of the mast centre at height `z`, counting
    sections from zero at the bottom."""
    m = MASTS[mast]
    return m["f"] + m["rake"] * (z - 3.0) + section * MAST_STEP[mast]


# Yards are the crossbars that carry square sails. Entries give mast, centre height,
# length, maximum radius, section number and angle from across the ship in degrees.
YARDS = {
    "Fore_Course": ("Fore", 16.8, 22.4, .235, 0, 26), "Fore_Topsail": ("Fore", 29.3, 16.2, .165, 1, 28),
    "Fore_Topgallant": ("Fore", 37.3, 11.0, .105, 2, 30), "Fore_Royal": ("Fore", 41.9, 7.8, .07, 2, 32),
    "Main_Course": ("Main", 19.1, 25.4, .265, 0, 26), "Main_Topsail": ("Main", 34.1, 18.2, .185, 1, 28),
    "Main_Topgallant": ("Main", 42.2, 12.4, .12, 2, 30), "Main_Royal": ("Main", 47.4, 8.8, .08, 2, 32),
    "Mizzen_Crossjack": ("Mizzen", 14.9, 16.6, .165, 0, 22), "Mizzen_Topsail": ("Mizzen", 25.9, 12.6, .125, 1, 28),
    "Mizzen_Topgallant": ("Mizzen", 32.4, 8.8, .085, 2, 30), "Mizzen_Royal": ("Mizzen", 36.7, 6.2, .06, 2, 32),
}

# Gap between the mast and yard for each section, starting at the bottom.
YARD_STAND = (.52, .24, .12)

# The bowsprit projects from its base (heel) over the bow at an angle in degrees.
BOWSPRIT = dict(heel=(17.6, 0.0, 5.15), angle=27.0, length=19.2, radius=.40)
# The jibboom extends the pole over the bow. Measure `start` along that pole from its
# inboard end.
JIBBOOM = dict(start=12.6, length=19.5, radius=.20)

# Both vectors point downwind. The flags trail further towards the stern in the air
# behind the sails.
WIND = np.array([-0.20, -0.98, 0.0])
FLAG_WIND = np.array([-0.60, -0.80, 0.0])
