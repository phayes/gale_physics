# GALE: a tall ship for real-time physics

A full-rigged ship of 54 guns from the late 18th century. The design is our own.
Everything, including the textures, is made by the Python scripts in this
folder. There are no downloaded models or images. The flag at the stern carries
the Gale logo, taken from `shipkit/logo.png`.

![At sea](renders/at_sea.jpg)

| | |
| --- | --- |
| ![Stern quarter](renders/stern_quarter.jpg) | ![Stern gallery](renders/stern_gallery.jpg) |
| ![Figurehead](renders/figurehead.jpg) | ![Figurehead from the side](renders/weasel_side.jpg) |
| ![Up into the rigging](renders/aloft.jpg) | ![Side view](renders/side.jpg) |
| ![Figurehead from ahead](renders/weasel_front.jpg) | ![On deck](renders/deck.jpg) |
| ![The ensign](renders/flag.jpg) | |

The weasel at the bow is a prototype.

| File | Contents |
| --- | --- |
| `gale.glb` | The ship as an ordinary glTF 2.0 file, without extensions. |
| `ship.json` | What a simulation needs: sails, flags, ropes, hinges, guns, lanterns and a hull for buoyancy. |
| `renders/` | Finished pictures. |
| `shipkit/`, `build.py` | The scripts that make the ship. |
| `render.py`, `check.py`, `verify.py` | Pictures and tests. |
| `pack_demo.py` | Turns `gale.glb` and `ship.json` into the smaller files in `demo/ship/` that the web demo loads. |

## Rebuild it

This needs Blender 5.0. Run these from this folder:

```sh
blender --background --python build.py
blender --background build/gale.blend --python check.py
blender --background --python verify.py
blender --background build/gale.blend --python render.py -- --sea --view hero_port --sun 6 --sky .13 --power 6 --exposure .2 --width 1800 --samples 160
```

A first build takes two to three minutes and later ones about 20 seconds. The
Blender file, the painted textures and draft pictures go to `build/`, which Git
ignores.

- To change the ship's lines, masts or yards, edit `shipkit/design.py`.
- After changing a texture, name it: `build.py -- --paint hull,gilt`.
- After changing `cloth.py`, `carving.py` or `weasel.py`, delete `build/cache`.
- To bring back the winged horse at the bow, set `FIGUREHEAD = "horse"` in
  `shipkit/design.py`.

`check.py` lists sails that cut through other parts, ropes that pass through
something, and rope ends that touch nothing. `verify.py` compares the glTF file
with the JSON. Both should report no problems.

Then update the web demo with ordinary Python, which needs NumPy and Pillow:

```sh
python3 pack_demo.py
```

## Axes and units

Metres, at true size. In the glTF file and in `ship.json`, +Y is up, +Z points
to the bow and +X to port. The origin is amidships, at the waterline.

All nodes hang below `Ship`, in groups such as `Sails` or `Guns` that do not
move or turn their contents. A node's position in the file is therefore its
position on the ship.

## Object names

| Name | Part |
| --- | --- |
| `Hull_*`, `Stern_Gallery`, `Decks`, `Deck_Fittings`, `Channels`, `Catheads`, `Figurehead` | Fixed parts |
| `Mast_<Fore, Main, Mizzen>_<Lower, Topmast, Topgallant>`, `Top_*`, `Crosstrees_*`, `Bowsprit`, `Jibboom` | Masts |
| `Yard_<mast>_<sail>`, `Gaff_Spanker`, `Boom_Spanker` | Spars that swing |
| `Sail_*`, `Flag_*`, `Pennant_Main` | Cloth |
| `Rope_*` | One rope each |
| `Ratlines_*` | The rope steps on one side of a mast, as one object |
| `Gun_<deck>_<side>_<nn>`, `Carriage_*`, `PortLid_*` | Guns, numbered from the stern |
| `Rudder`, `Wheel`, `Bell`, `Lantern_*`, `Boat_*`, `Anchor_*` | Other parts that can move |
| `Block_*`, `Deadeyes_*`, `Coil_*` | Small rigging parts that share three meshes |

Guns, carriages, lids, anchors and small rigging parts share meshes, so draw
them as instances. Without instancing the ship takes about 1,700 draw calls.

## Sails and flags

Each is one grid of at most 512 points, and its vertices keep the grid's order:
point `(i, j)` is vertex `i * grid[1] + j`, in both files.

- `points` is the shape in the wind, and what the glTF mesh shows.
- `as_cut` is the flat piece of cloth in metres. Take rest lengths from it. The
  morph target `as_cut` shows the same shape laid flat in place. In `points`, no
  thread between neighbouring grid points is more than 5% longer than in
  `as_cut` or 10% shorter.
- `held_points` lists the grid points that are tied to something. `corners` and
  `edges` say to what.

`layout` explains which way the grid runs. Square sails run from port to
starboard and from head to foot. Triangular sails need care: they use all four
corners of the grid, with the fourth halfway up the free edge between clew and
head. No points coincide and all cells have a similar size, but the cell at
that corner is nearly a triangle. Split it along the diagonal that starts at the
corner, or one of its halves has no area.

## Ropes

A rope is a line of `points` with a `radius`. `start` and `end` name the objects
it is tied to, with the position on the ship and in that object's own
coordinates. `via` lists points where it runs through something on the way.
`kind` is `standing` for ropes that hold up the masts, `running` for those that
work the sails and yards.

Shrouds end at a pair of deadeyes, which are separate small objects.

## Hinges, guns and buoyancy

- `hinges` give a pivot, an axis and limits in degrees, counted from the pose in
  the file. Turning is right-handed about the axis.
- `cannons` give the muzzle, the direction of fire and the trunnions that the
  barrel tilts on.
- `hull` holds the measurements. The mass is that of the water the hull
  displaces. The centre of mass is an estimate that gives a plausible, stable
  ship. It was not worked out from the weight of the parts.
- `buoyancy_hull` is a closed, coarse hull, about 3% smaller than the real one.
- `wind` is the wind that the sails and flags were shaped by.

## Limits

- The brightness of corners and hollows is baked into the vertex colours
  (`COLOR_0`) of fixed parts, without sails or ropes. Multiply the base colour by it,
  as glTF viewers do.
- Canvas glows against the light in the pictures. That is a render setting which
  plain glTF cannot store.
- The interior is empty apart from decks and guns.
- Rigging is simplified: there are no bowlines, reef tackles or studding sails, and
  some falls end at the nearest rail.
