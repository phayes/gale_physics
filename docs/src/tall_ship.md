# Tall ship

Combine floating objects, rigging and cloth into a sailing ship. The wind fills her sails, the
sails pull on her yards and masts, and the masts push her hull through the waves.

<figure class="gale-demo">
<iframe src="demo/ship.html?embed" title="Gale demo: a tall ship under sail on open sea" loading="lazy"></iframe>
<figcaption>

You are the crew: trim the sails, steer, and take in sail before a storm breaks the masts.
[Open the demo fullscreen](demo/ship.html). It needs a browser with WebGPU.

</figcaption>
</figure>

## Sail her

- **From** is where the wind comes from, in degrees clockwise from the course she starts on. She
  can't sail straight into the wind.
- **Fore yards** and **Main yards** turn the sails. Swing them until the sails fill. If the wind
  gets in front of them, they press against the masts and stop her.
- **Hold course** steers for you. Moving the rudder yourself turns it off.
- **Sails** takes in part of every sail.
- **Speed** is how fast she moves forwards, and drops below zero when she drifts backwards.
  **Heading** is where her bow points, measured like **From**.

To turn her through the wind, which sailors call tacking, start with the wind at 12 m/s from 295°
and both sets of yards at −38°. Let her gather speed, then:

1. Set the rudder to −35°. She turns into the wind.
2. When the wind is almost straight ahead, swing the main yards to 38°. If you do it sooner, she
   stops.
3. If she starts to drift backwards, set the rudder to 35°. It works the other way round now.
4. When the wind is well over on the other side, swing the fore yards to 38°.
5. Set the rudder to 0°.

This takes about two minutes.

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
- **Shorten sails gradually.** Pull the cloth in towards its yard over a few seconds. A
  ship with every sail set in a storm rolls far over and loses her masts.
- **Swap forces twice per frame.** Move the sails, then the rigging, then both again. The masts
  then answer to a gust sooner, and shake less.
- **Stop the sails at the masts, yards and ropes.** Treat each as a capsule, a
  cylinder with rounded ends. Nibe's `sdf_capsule_grad_3d` gives the distance to one, and
  [`surface_from_grad_3d`](reference/collision/surface.md#surface_from_grad_3d) turns that into a
  surface to collide with. For each sail, first pick out the few that are close enough to touch
  it. Pass the push on to the mast or yard, or a sail that blows back against its mast won't slow
  the ship.
- **Keep each square sail in front of its mast.** Cloth collides only at its grid points, so a sail
  pressed back hard can slip round the mast and stay there. The demo fills the space behind the
  mast and its side ropes with a wedge that pushes the sail forward again. It stops once the mast,
  the yard or the sail's top corners break.

## Let her break

Gale reports how hard each part is loaded, and your application decides what breaks. See
[Let things break](reference/effects/rigging.md#let-things-break).

- **Ropes** part when they stretch too far. Until then, a yard that falls overboard drags behind the
  ship on its braces, the ropes that turned it, and pulls her round. Leave braces slack while the
  yard is in place, because its joint already holds it.
- **Ropes that you only draw** need a rule too, or they stretch for ever. The demo breaks one when
  the parts at its two ends come away from each other.
- **Masts** snap when they bend too far. **Yards** snap when the torque in their joint is too
  great. The broken part hangs on at first, and tears off if the pull on it grows too strong.
- **Sails** rip away from a point that pulls too hard.
- **Fallen parts** land on the deck and the rails with
  [`rigging_relax_contact`](reference/effects/rigging.md#rigging_relax_contact). Those that miss
  the ship float. In the demo, they don't hit each other.

Average the load on each joint over about 0.05 seconds, or a single jolt breaks the ship. When a
yard comes loose, add the mass of its canvas to it, but not the weight, which the sail's pull
already includes. Otherwise the sail can throw the light yard about.

## Run a frame

The demo runs these passes in order:

1. Make the waves, as in [Open sea](open_sea.md#run-a-frame).
2. Find the water at each box of the hull.
3. Move the hull, the rudder and the sails' share of canvas.
4. Do this twice: move the sails, one workgroup each. Add up how hard they press on each mast and
   yard. Move the rigging, and break what is overloaded.
5. Place the ropes.
6. Draw the sea, the ship and her ropes.

The demo simulates the hull, 26 masts, yards and other poles, 109 ropes, 20 sails and 4 flags. The
other ropes follow the parts they are tied to and are only drawn. The bow wave and the wake are
drawn onto the water, so they do not rock the ship.

The [example shaders](https://github.com/phayes/gale_physics/tree/master/examples/shaders) whose
names start with `ship_` hold the whole demo. The ship herself is
[in the repository](https://github.com/phayes/gale_physics/tree/master/misc/tall_ship) too.
