# Building a frame

## Units

Time is in seconds. Lengths may use any unit, as long as everything shares it:
positions, velocities, radii and distances. The numbers in the examples are in
metres.

Gravity is not built in. Pass it as an acceleration, about 9.8 metres per second
squared, in the unit you use.

## Order

In each frame:

1. Advance the wind once, with [`wind_advance`](reference/fields/wind.md#wind_advance),
   and share it between all effects.
2. Add up the accelerations on each object: gravity, and forces such as
   [`radial_acceleration`](reference/fields/force.md#radial_acceleration).
3. Move the object with a step function. Wind is not an acceleration. Pass it as
   the velocity of the medium, and drag makes the object follow it.
4. Sample the surface at the new position.
5. Resolve the contact.

Contact comes last. If something moves the object after its contact, it can end up
inside the surface when it is drawn.

When an object touches several surfaces, either pick the nearest with
[`surface_nearest_3d`](reference/collision/surface.md#surface_nearest_3d), or resolve
them one after another and sample each one again at the latest position.

## Surfaces

A contact needs three things: the distance to the surface, the direction away from
it, and how fast the surface moves. A
[`SurfaceSample_3d`](reference/collision/surface.md#surfacesample_3d) holds them. The
distance is negative inside the shape.

Nibe's [distance functions with gradients](https://github.com/phayes/nibe/blob/master/docs/lib/sdf.md)
give the first two for spheres, boxes, capsules and their combinations. Pass their
result to [`surface_from_grad_3d`](reference/collision/surface.md#surface_from_grad_3d).

For a complicated shape, such as a rock or a statue, calculate its distances once and
store them in a 3D grid. To sample the grid, blend the eight distances around a point
with Nibe's `trilinear_grad`. For points outside the grid, sample the nearest place
inside and pass the result to `sdf_extend_grad_3d`. The grid must contain the whole
shape, with a margin wider than the contact radius of the largest object that touches
it. Outside the grid, directions are only rough. The
[rock example](https://github.com/phayes/gale/tree/master/examples/shaders/rock.wesl)
shows both steps.

Give moving shapes their velocity. Without it a shape still pushes objects out of the
way, but doesn't carry them along or knock them away.

## Step length

The step functions follow springs and drag exactly, so they stay stable at any
ordinary frame rate. Contact is different: it is only noticed where a step ends.

- **Fast objects can pass through thin shapes.** An object must not travel further
  in one step than its radius plus half the thickness of the shape. At 60 frames per
  second, rain at 8 metres per second moves 13 centimetres per frame.
- **Objects sink in a little before they are pushed out.** The faster they are, the
  deeper.

When that shows, split the frame into substeps: divide `dt` by their number, then move
and resolve the contact in each one. If a point barely moves through a swirl of air
(an eddy) during the frame, sample the wind once at the point's starting position
and reuse that air velocity for all substeps. Recalculate drag at each substep.
See [the cost of wind](reference/fields/wind.md#cost).

If only a few fast objects pass through thin shapes, keep the long step for the rest and
follow the path of those few with a [sweep](reference/collision/sweep.md). It also works
with other tests, such as Nibe's sweep for boxes or a ray test.

Limit `dt` as well, for example to 1/30 of a second. After a pause, such as a hidden
browser tab, the next frame could otherwise last many seconds.

## Limits on contact

Two values keep a deep contact from throwing objects across the scene:

- `max_correction` in [`ContactMaterial`](reference/collision/contact.md#contactmaterial)
  is the furthest one contact may move a particle.
- [`GrassContactLimits`](reference/effects/grass.md#grasscontactlimits) does the same for
  the tip of a blade of grass, and also limits the change of its velocity.

Small values look calm, but a fast shape can stay inside an object for several frames.
Large values clear the shape at once, but can look abrupt. The size of the object itself
is a good start for a particle, and a fifth of its length for a blade.
