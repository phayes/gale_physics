# Ropes, cloth and plants

A blade of grass or a raindrop can be simulated on its own. The points of a rope
cannot: pulling one end moves all the others. This page helps you choose between
Gale's functions for connected objects, and set them up.

## Choose an effect

| To make | Use | One workgroup handles |
|---|---|---|
| Grass, seen by the thousand | [`effects::grass`](reference/effects/grass.md) | Many blades |
| Ferns, flowers, reeds, bushes | [`effects::plant`](reference/effects/plant.md) | Many stems |
| Trees whose branches curve | [`effects::rigged_tree`](reference/effects/rigged_tree.md) | One tree of up to 256 points |
| Ropes, cables, vines, tails | [`effects::rope`](reference/effects/rope.md) | One rope |
| Flags, curtains, capes, sails | [`effects::cloth`](reference/effects/cloth.md) | One sheet |
| Jelly, cushions, fruit, rubber toys | [`constraints::shape_match`](reference/constraints/shape_match.md) | Many small objects |
| The same with too many points for one invocation | [`effects::soft_body`](reference/effects/soft_body.md) | One object |

`grass` and `plant` treat each stem as one spring. They are the cheapest, and need
no special browser or device features.

For short hair or many small strands, one invocation can simulate a whole strand
with the functions in [`constraints`](reference/constraints.md). The
[hair example](https://github.com/phayes/gale/tree/master/examples/shaders/hair.wesl)
shows how.

## Two ways to stay in shape

**Springs** turn a stem or branch back towards its rest direction. `grass`,
`plant` and `rigged_tree` work this way. They stay stable with one step per frame,
for stiff and soft plants alike, even in a storm. When the wind overpowers a branch of
a `rigged_tree`, the branch takes a few frames longer to lean into it.

**Constraints** hold points at the right distance from each other. `rope` and
`cloth` work this way. The solver moves every point a little closer to where it
should be, and repeats that in the next step. It needs several short steps per
frame to keep a rope from looking like elastic.

## Choose the number of steps

Divide each frame into equal steps and solve once per step. For ropes and cloth,
start with 600 steps per second, or 10 steps per frame at 60 frames per second.
For large sails, start with 1200 steps per second.

Use more steps for long ropes or if you see too much stretch. Doubling the number
of steps per second reduces the extra stretch to about a quarter for a hanging
rope or sheet and to less than half for a sail in strong wind.

All the steps can run in one dispatch. Read your buffers before the first step and
write them after the last. Move colliders smoothly through the steps. Otherwise a
fast one jumps ahead and can pass through the rope.

Skip the update when the time step is zero, such as when your application is
paused.

## Choose the compliance

Compliance is how far something gives per unit of force, the opposite of stiffness. For
ropes and cloth, zero is rigid. Use zero along their length, and larger values for
bending. Start with the values in the examples and multiply or divide by 10 until it
looks right. To make a rigid rope stretch, start from a small value such as `1e-6`.

The bones of a `rigged_tree` need a compliance above zero.

Compliance describes the material, so you don't need to change it when you change
the number of steps. Change it when you change the distance between points, because
bending also depends on that.

## Cut cloth to shape

Pass `cloth_begin` the shape of the cloth laid flat and unstretched. Use the
dimensions of the original pattern. A sail billowing in the wind looks narrower
than the cloth it was cut from.

- For a rectangular flag, pass the width and height to `cloth_rectangle` as a
  `vec2f`.
- For a tapered sail, pass four corners to `cloth_cut`. Give the two ends of the
  first row, then the two ends of the last row, in the same direction.
- For a triangle with corners `a`, `b` and `c`, put the fourth grid corner halfway
  between `b` and `c` with `cloth_cut(a, b, c, 0.5 * (b + c))`.
- To curve an edge, set its bulge to the offset from the straight edge's midpoint
  to the desired midpoint. For example, `cut.last_row_bulge` curves the last row.

Set `ClothMaterial.mass_per_area` to the mass of one square unit of fabric, for
example 0.8 kg/m² for sailcloth. Where the pattern narrows, each grid point
represents less fabric and has less mass.

## Let a sail push its yard

A square sail hangs from a crossbar called a *yard*. As wind fills the sail, the sail
pushes the yard and the yard pushes the mast. Use `cloth_pull` to measure the force at
each attachment point. The sail and yard can exchange forces and positions on the GPU.

1. In the sail shader, call `cloth_begin_with`. Set `max_pins` in its `ClothOptions` to
   the largest number of points you will pin.
2. Read the yard's position and orientation at both ends of the frame from a buffer.
   In each step, use `cloth_move_pin` to move each attachment point through its share
   of the frame's motion.
3. After the last step, save every point's position and velocity, including those of
   the pins. Write each pin's `cloth_pull` result to a separate force buffer.
4. In a later pass, have the yard shader read only the forces at pins on that yard.
   Another yard or ropes hold the lower corners. Use `rigid_force_at_3d` at each pin
   to get the force and its turning effect (torque). Add these loads together.
5. Advance the yard under the combined load. If you use
   [`effects::rigging`](reference/effects/rigging.md), pass the load to `rigging_move`.
   Give the sail the yard's new position and orientation in the next frame.

The average force over the frame already includes the cloth's weight and the wind
acting on it. Adding either to the yard again would count it twice.

The forces use the same axes as the stored sail positions. If you use the hull's axes,
pass the load directly to `effects::rigging`. If you use the scene's axes, rotate both
the force and the torque into the hull's axes first.

With either choice, measure positions from an origin near the sail that moves with
the hull. At 30 m from the origin, rounding can change the measured weight by more than
a tenth. Acceleration of the origin acts like a change in gravity. The introduction to
[`effects::cloth`](reference/effects/cloth.md) shows how to account for that motion.

For a support fixed to the hull, apply its share of the pull directly to the hull.
`rigging_move` ignores loads on fixed supports.

With one exchange per frame, the yard responds one frame late. That delay can make a
light yard shake. At 60 frames per second, start with one exchange per frame if the
yard has at least four times the sail's mass. For a lighter yard, run the sail shader
followed by the yard shader two or four times per frame. Divide each shader's steps
evenly among its runs. In all cases, apply a little damping to slow the yard. See
[`effects::cloth`](reference/effects/cloth.md) for exchange rates by mass and sail slack.

Avoid averaging across several frames. The extra delay makes the shaking worse.

## Keep positions near the origin

Store the points of a rope or cloth relative to something nearby, such as the fixed
end. In one short step a point moves only a few micrometres. A 32-bit number can't
hold such a small change to a position hundreds of metres from the origin, and the
object freezes or moves unevenly. The introduction to
[`effects::rope`](reference/effects/rope.md) gives the limits.

## Give the workgroup enough memory

`rope`, `cloth` and `rigged_tree` keep their points in memory that the whole
workgroup shares, through the
[`workgroup`](https://github.com/phayes/workgroup) package. Set `SCRATCH_SIZE` when
you create the pipeline. It is counted in words of 4 bytes:

| Effect | Words | Example |
|---|---|---|
| `rope` | 3 per point | 32 points: 96 |
| `rigged_tree` | 7 per point | 32 points: 224 |
| `cloth` | 6 per point, plus 1 for every 32 points, rounded up | 32 × 16 points: 3,088 |
| `cloth` pull | Add `ceil(points / 32) + 3 × min(max_pins, points) + 1` | 23 × 22, 25 pins: 3,144 |
| `cloth` that tears | Add 1 per point | 32 × 16 points: 3,600 |

Every WebGPU device offers at least 16,384 bytes of workgroup memory. The allocator
uses 32 of them, so `SCRATCH_SIZE` can be up to 4,088 if your shader declares no other
workgroup variables. Above the device's limit, creating the pipeline fails.

If `SCRATCH_SIZE` is too small for an object, its `_ok` function returns false, and your
shader should leave the buffers as they are.

`rope` and `rigged_tree` also need one invocation per point, so set `WORKGROUP_SIZE` to at
least the number of points. Many devices allow no more than 256 invocations. `cloth` works
with any workgroup size.

These three effects need the WGSL language feature
`unrestricted_pointer_parameters`. In a browser, check for it first:

```js
navigator.gpu.wgslLanguageFeatures.has('unrestricted_pointer_parameters')
```

## Let every invocation take part

In these three effects, the invocations of a workgroup work together and wait for
each other. Every one must make the same calls in the same order, even those that
have no point to look after. Don't return early, and don't put the calls inside an
`if` whose result differs between invocations. Each module's introduction lists the
functions this applies to.
