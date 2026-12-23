# Open sea

Use Gale to make a sea that reaches the horizon, from a flat calm to a storm, with boats and
barrels that float on it.

<figure class="gale-demo">
<iframe src="demo/ocean.html?embed" title="Gale demo: a motorboat and barrels on open sea" loading="lazy"></iframe>
<figcaption>

Click the scene, then steer with the arrow keys or WASD.
[Open the demo fullscreen](demo/ocean.html). It needs a browser with WebGPU.

</figcaption>
</figure>

For a pond or a puddle, use
[`effects::ripples`](grids.md) instead. Ripples react to objects and stay within
their shore. The open sea does neither, so a boat leaves no wake on it.

## Choose the parts

| To make | Use | You store |
|---|---|---|
| Waves | [`effects::ocean`](reference/effects/ocean.md) | 48 bytes per grid point, and textures of the finished surface |
| Lingering foam | [`ocean_foam_step`](reference/effects/ocean.md#ocean_foam_step) | One number per grid point |
| Boats and barrels | [`effects::floating`](reference/effects/floating.md) and [`dynamics::rigid_body`](reference/dynamics/rigid_body.md) | 64 bytes per object |

Measure distances in metres, time in seconds and mass in kilograms. The y axis points up.

## Run a frame

The demo draws three tiles of 256 by 256 grid points, which cover waves from 25 cm to 800 m.
Each frame runs these passes in order:

1. If the wind has changed, compute [`ocean_start`](reference/effects/ocean.md#ocean_start) for
   every grid point again. Change the wind gradually, and the waves grow or calm down smoothly.
2. Transform every row of every tile, then every column. The
   [module's introduction](reference/effects/ocean.md) has the shader. Write the surface to
   textures.
3. Make smaller copies of the textures. Distant water shimmers without them.
4. Move the floating objects.
5. Fade the old foam and add new foam where crests fold.
6. Draw. Move each point of a flat mesh by the displacement at that point.

The sea depends only on the time. Wrap your clock at the `repeat_time` that you pass to
[`ocean_fields`](reference/effects/ocean.md#ocean_fields), and it runs forever without a jump.

## Float a boat

Describe the hull as a few boxes. Store
[one divided by its mass and by its moments of inertia](reference/dynamics/rigid_body.md#rigidbody_3d).
In every step, find the water at
each box, add up the loads and call
[`rigid_step_3d`](reference/dynamics/rigid_body.md#rigid_step_3d).

- **Find the height of the water** at a fixed place with the repeated guess that the
  [ocean's introduction](reference/effects/ocean.md) describes.
- **Find the velocity of the water** by keeping the displacement of the previous frame. Read both
  at the same rest position, and divide the difference by the time between them. Without this, the
  boat drags against waves that should carry it.
- **Leave out waves shorter than a box.** Read a smaller copy of the displacement whose grid
  spacing is about half the box. Tiny ripples can't move a hull.
- **Drive it** with [`rigid_force_at_3d`](reference/dynamics/rigid_body.md#rigid_force_at_3d) at the
  propeller. Turn the force to steer. Let the force fade when the propeller leaves the water.
- **Use steps of 1/120 s or shorter.** If a frame takes longer, split it into equal steps, and
  blend the height of the water between the previous frame and this one.

When you draw the water, leave out the part inside the hull. Otherwise, waves show through the
deck.

To give a boat masts and sails, continue with [Tall ship](tall_ship.md).

The [example shaders](https://github.com/phayes/gale_physics/tree/master/examples/shaders) whose
names start with `ocean_` hold the whole demo.
