# Tall ship

Combine floating objects, rigging and cloth into a sailing ship. The wind fills her sails, the
sails pull on her yards and masts, and the masts push her hull through the waves.

<figure class="gale-demo">
<iframe src="demo/ship.html?embed" title="Gale demo: a tall ship under sail on open sea" loading="lazy"></iframe>
<figcaption>

Change the strength and direction of the wind, and watch the crew trim the sails.
[Open the demo fullscreen](demo/ship.html). It needs a browser with WebGPU.

</figcaption>
</figure>

Start with [a boat on open sea](open_sea.md#float-a-boat). This page adds the parts that are
special to a ship with masts.

## Choose the parts

| To make | Use |
|---|---|
| The hull | [`effects::floating`](reference/effects/floating.md) and [`dynamics::rigid_body`](reference/dynamics/rigid_body.md) |
| Masts, yards and the ropes that hold them | [`effects::rigging`](reference/effects/rigging.md) |
| Sails and flags | [`effects::cloth`](reference/effects/cloth.md) |
| The feel of a moving deck | [`dynamics::moving_frame`](reference/dynamics/moving_frame.md) |

## Rig a ship

[`effects::rigging`](reference/effects/rigging.md) simulates masts and yards as stiff poles, held
together by joints and taut ropes. One workgroup simulates the rigging of one ship.

- **Measure everything from the hull.** Give the poles' positions from the hull's centre of mass,
  along the hull's axes. Work out how the hull's motion feels on board with
  [`moving_frame_3d`](reference/dynamics/moving_frame.md#moving_frame_3d).
- **Push the yards with the sails.** Simulate each sail as cloth and
  [pass its pull on to the yard](connected_objects.md#let-a-sail-push-its-yard). Without simulated
  sails, add up the wind's force on each sail and use that as the load instead. Never add both.
- **Let the ropes hold up the masts.** Each has a length and a little stretch. Remove a stay,
  and the mast leans. The highest masts are thin, so give them ropes to the ship's sides too.
- **Work out the order once.** Ropes and joints on the same pole must be solved one after another.
  The example
  [`build_rigging.rs`](https://github.com/phayes/gale_physics/tree/master/examples/build_rigging.rs)
  sorts them for a mast with four yards and 61 ropes, and fills the buffers.
- **Replace neighbouring ropes with one.** Ropes side by side between the same two parts each add
  a turn to that order. Simulate one as strong as all of them together, and draw them all.
- **Push the hull with the rigging.** Turn the load that comes back into the scene and add it to
  the hull's other loads in its next step. If the hull's mass includes the masts, first subtract
  [`moving_frame_rigid_load_3d`](reference/dynamics/moving_frame.md#moving_frame_rigid_load_3d) for
  each pole.

The wind, the poles, the hull's motion and the load can all stay in GPU buffers. Later passes can
then draw the masts and move the hull without waiting for the CPU.

Start with 480 steps per second. For ropes that hang loose, use
[`effects::rope`](reference/effects/rope.md).

## Hang the sails

- **Tie the corners with springs.** A real sail hangs on ropes that stretch. If you hold its
  corners rigidly, a gust pulls on the masts with huge forces and the ship shakes herself apart.
- **Take in sails before the wind gets too strong.** Shorten the cloth towards its yard over a few
  seconds, highest sails first. A ship with every sail set in a storm falls over.
- **Swap forces twice per frame.** Move the sails, then the rigging, then both again. The masts
  then answer to a gust sooner, and shake less.

## Run a frame

The demo runs these passes in order:

1. Make the waves, as in [Open sea](open_sea.md#run-a-frame).
2. Find the water at each box of the hull.
3. Move the hull. Turn the rudder and choose the angles of the yards.
4. Move the sails, one workgroup each, and then the rigging. Do both twice.
5. Draw the sea, the ship and her ropes.

The demo simulates the hull, 26 masts, yards and other poles, 85 ropes, 20 sails and 4 flags. The
other ropes follow the parts they are tied to and are only drawn. The bow wave and the wake are
drawn onto the water, so they do not rock the ship.

The [example shaders](https://github.com/phayes/gale_physics/tree/master/examples/shaders) whose
names start with `ship_` hold the whole demo. The ship herself is
[in the repository](https://github.com/phayes/gale_physics/tree/master/misc/tall_ship) too.
