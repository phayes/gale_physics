"""Assemble GALE and record where the simulation can move the parts, apply forces
and attach ropes."""

import math
from types import SimpleNamespace

import numpy as np

from . import decks, design as d, hull, rigging, sails, spars, stern
from .carving import winged_stallion
from .kit import Frame, Mesh, Scene, cached, unit, vec
from .weasel import weasel

SIDES = ((1, "Port"), (-1, "Starboard"))


def build(materials):
    """Build the ship from the supplied materials and return its scene, moving parts
    and attachment records."""
    b = SimpleNamespace(scene=Scene(materials), hinges=[], cannons=[], lanterns=[], sails=[], flags=[], ropes=[], pins={})
    build_hull(b)
    build_decks(b)
    build_guns(b)
    spars.build(b)
    sails.build(b)
    rigging.build(b)
    return b


def hinge(b, name, pivot, axis, low, high, rest=0.0):
    """Record a part's pivot, rotation axis and travel limits in degrees relative to
    its modelled position."""
    b.hinges.append(dict(object=name, pivot=np.asarray(pivot, float), axis=unit(axis), limits=[low, high], angle_as_modelled=rest))


def build_hull(b):
    # Keep the painted hull separate so both sides can use the full hull image.
    mb = Mesh()
    hull.planking(mb)
    b.scene.solid("Hull_Planking", mb, "Hull", sharp=32)

    mb = Mesh()
    hull.mouldings(mb)
    hull.transom(mb)
    hull.keel_and_stem(mb)
    hull.head(mb)
    b.scene.solid("Hull_Trim", mb, "Hull")

    mb = Mesh()
    stern.stern(mb)
    b.scene.solid("Stern_Gallery", mb, "Hull")

    carve, version = {"weasel": (weasel, 6), "horse": (winged_stallion, 1)}[d.FIGUREHEAD]
    figure = cached((d.FIGUREHEAD, version), lambda: carve(Frame((26.35, 0, 5.75), (.985, 0, .17), (0, 1, 0), (-.17, 0, .985))))
    b.scene.solid("Figurehead", figure, "Hull", sharp=60)

    mb, pivot, axis = hull.rudder()
    b.scene.solid("Rudder", mb, "Moving", pivot)
    hinge(b, "Rudder", pivot, axis, -35, 35)

    # Allow each lantern a small swing on its bracket.
    for name, foot, size in stern.lantern_places():
        b.scene.place(name, stern.lantern(size).data(name, b.scene.materials), "Moving", foot)
        b.lanterns.append(dict(object=name, light=foot + [0, 0, .76 * size], radius=.28 * size, colour=[1.0, .58, .22]))


def build_decks(b):
    mb = Mesh()
    decks.deck(mb, d.LOWER_DECK, -19.9, 21.6, under=False)
    decks.deck(mb, d.UPPER_DECK, -22.6, 21.8)
    decks.deck(mb, d.QUARTER_DECK, -23.8, d.QD_FRONT)
    decks.deck(mb, d.FORECASTLE, d.FC_BACK, 22.4)
    decks.deck(mb, d.POOP_DECK, -24.4, d.POOP_FRONT)
    decks.gangways(mb)
    decks.beam_end(mb, d.QD_FRONT, d.QUARTER_DECK, facing=1)
    decks.beam_end(mb, d.FC_BACK, d.FORECASTLE, facing=-1)
    decks.beam_end(mb, d.POOP_FRONT, d.POOP_DECK, facing=1)
    b.scene.solid("Decks", mb, "Hull")

    mb = Mesh()
    decks.balustrade(mb, d.QD_FRONT - .08, d.QUARTER_DECK, gaps=((-3.0, -2.1), (2.1, 3.0)), inset=1.3)
    decks.balustrade(mb, d.FC_BACK + .10, d.FORECASTLE, gaps=((-3.0, -2.1), (2.1, 3.0)), inset=1.3)
    decks.balustrade(mb, d.POOP_FRONT - .08, d.POOP_DECK, gaps=((-3.75, -2.85), (2.85, 3.75)))
    decks.bulkhead(mb, d.POOP_FRONT - .35, d.QUARTER_DECK, d.POOP_DECK)
    decks.bulkhead(mb, d.FC_BACK + 1.6, d.UPPER_DECK, d.FORECASTLE, facing=-1)
    decks.hammock_nettings(mb)

    # Connect the different deck levels with ladders.
    for s in (-1, 1):
        decks.ladder(mb, decks.deck_point(d.QD_FRONT + .05, s * 2.55, d.QUARTER_DECK), decks.deck_point(d.QD_FRONT + 1.45, s * 2.55, d.UPPER_DECK), .80)
        decks.ladder(mb, decks.deck_point(d.FC_BACK - .05, s * 2.55, d.FORECASTLE), decks.deck_point(d.FC_BACK - 1.45, s * 2.55, d.UPPER_DECK), .80)
        decks.ladder(mb, decks.deck_point(d.POOP_FRONT + .05, s * 3.30, d.POOP_DECK), decks.deck_point(d.POOP_FRONT + 1.45, s * 3.30, d.QUARTER_DECK), .80)

    # Arrange hatches and equipment along the centreline.
    decks.hatch(mb, 4.6, 0, d.UPPER_DECK, 2.2, 2.2)
    decks.hatch(mb, 8.6, 0, d.UPPER_DECK, 2.4, 2.4)
    decks.hatch(mb, -5.4, 0, d.QUARTER_DECK, 1.6, 1.7)
    decks.hatch(mb, -9.6, 0, d.QUARTER_DECK, 1.2, 1.7)
    decks.hatch(mb, 14.0, 0, d.FORECASTLE, 1.3, 1.6)
    decks.hatch(mb, -17.9, 0, d.POOP_DECK, 1.1, 1.2)
    decks.skylight(mb, -20.4, d.POOP_DECK)
    decks.capstan(mb, -7.6, d.QUARTER_DECK)
    decks.binnacle(mb, -11.0, d.QUARTER_DECK)
    decks.chimney(mb, 14.2, -1.75, d.FORECASTLE)

    # Fit rails with pins for tying off the ropes that control the sails and yards.
    for mast, level, half_width, depth in (("Fore", d.FORECASTLE, .95, .85), ("Main", d.QUARTER_DECK, 1.05, 1.0), ("Mizzen", d.POOP_DECK, .80, .75)):
        b.pins[mast] = decks.fife_rail(mb, mast, level, half_width, depth)
    for tag, f0, f1, level, n in (("Fore", 14.6, 16.8, d.FORECASTLE, 8), ("Main", -5.6, -2.0, d.QUARTER_DECK, 12), ("Aft", -10.9, -10.0, d.QUARTER_DECK, 4),
                                  ("Mizzen", -18.6, -15.4, d.POOP_DECK, 10)):
        for s, p in decks.side_pin_rail(mb, f0, f1, level, n).items():
            b.pins[tag, s] = p

    # Rest the boats on beams spanning the open middle deck.
    for f in (3.4, 5.9, 8.4, 10.7):
        z = float(d.row_z(f, d.QUARTER_DECK)) - .14
        w = decks.inside(f, z)
        mb.box((f, 0, z), (.26, 2 * w - 2.2, .28), "oak", bevel=.04)
    bell_at = decks.belfry(mb, d.FC_BACK + .12, d.FORECASTLE)
    centre = decks.deck_point(-12.35, 0, d.QUARTER_DECK, 1.08)
    decks.wheel_stand(mb, centre)
    level = float(d.row_z(6.5, d.QUARTER_DECK)) + .0
    decks.boat_chocks(mb, 7.0, 1.42, 9.0, level)
    decks.boat_chocks(mb, 7.0, -1.48, 7.8, level)
    b.scene.solid("Deck_Fittings", mb, "Hull")

    b.scene.place("Boat_Longboat", decks.boat(9.2, 2.65, 1.05, "red_paint", 5).data("Boat_Longboat", b.scene.materials), "Moving", (7.0, 1.42, level + .14))
    b.scene.place("Boat_Cutter", decks.boat(8.0, 2.15, .90, "blue_paint", 4).data("Boat_Cutter", b.scene.materials), "Moving", (7.0, -1.48, level + .14))

    b.scene.place("Wheel", decks.wheel().data("Wheel", b.scene.materials), "Moving", centre)
    hinge(b, "Wheel", centre, (1, 0, 0), -1260, 1260)
    b.scene.place("Bell", decks.bell().data("Bell", b.scene.materials), "Moving", bell_at)
    hinge(b, "Bell", bell_at, (1, 0, 0), -45, 45)


def build_guns(b):
    """Fit a gun into each opening and add raised covers to the two main rows of
    guns."""
    s = b.scene
    for deck, p in d.PORTS.items():
        length, bore, mat, out = decks.GUNS[deck]
        tube, muzzle = decks.barrel(length, bore, mat)
        zc = (p["sill"] + p["head"]) / 2 - .02
        height = zc - (p["deck"] + .16 * (1 - (4.4 / 6.2) ** 2))
        tube_data = tube.data(f"Gun_{deck}_Barrel", s.materials)
        car_data = decks.carriage(length, bore, height, plain=deck == "Lower").data(f"Gun_{deck}_Carriage", s.materials)
        lids = deck in ("Lower", "Upper")
        lid_data = decks.port_lid(p["width"], p["head"] - p["sill"]).data(f"PortLid_{deck}", s.materials) if lids else None

        for side, tag in SIDES:
            for i, f in enumerate(p["at"]):
                name = f"{deck}_{tag}_{i + 1:02d}"
                n = d.side_normal(f, zc, side)
                aim = unit(vec(n[0] * .75, n[1], 0))
                face = d.side_point(f, zc, 0, side)
                pivot = face + aim * (out - muzzle)
                fr = Frame.along(pivot, aim)
                s.place("Gun_" + name, tube_data, "Guns", pivot, fr)
                s.place("Carriage_" + name, car_data, "Guns", pivot, fr)
                b.cannons.append(dict(object="Gun_" + name, carriage="Carriage_" + name, deck=deck, muzzle=pivot + aim * muzzle, direction=aim,
                                      bore_radius=bore, trunnions=pivot, elevation_limits=[-5, 8], recoil=.0 if deck == "Forecastle" else 1.4))
                if not lids:
                    continue
                # Swing the cover out from the hinge across its upper edge.
                n = d.side_normal(f, p["head"], side)
                n = unit(vec(n[0], n[1], 0))
                top = d.side_point(f, p["head"] - .01, .045, side)
                along = np.cross((0, 0, 1), n)
                opened = math.radians(96)
                x = n * math.cos(opened) + vec(0, 0, 1) * math.sin(opened)
                z = np.cross(x, along)
                s.place("PortLid_" + name, lid_data, "PortLids", top, Frame(top, x, along, z))
                hinge(b, "PortLid_" + name, top, -along, -96, 4, 96)
