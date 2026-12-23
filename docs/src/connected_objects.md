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

`grass` and `plant` treat each stem as one spring. They are the cheapest, and need
no special browser or device features.

For short hair or many small strands, one invocation can simulate a whole strand
with the functions in [`constraints`](reference/constraints.md). The
[hair example](https://github.com/phayes/gale_physics/tree/master/examples/shaders/hair.wesl)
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

For ropes and cloth, divide the frame into equal steps and solve once in each. Aim
for 600 steps per second, which is 10 steps per frame at 60 frames per second. Use
more for long ropes, or if the object stretches too much. Doubling the steps cuts
the extra stretch of a hanging rope or sheet to about a quarter, and of a sail in strong
wind to less than half. For large sails, start with 1200 steps per second.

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

A flag is a rectangle, but a sail narrows towards the top or is a triangle. Tell
`cloth_begin` how the sheet looks when it lies flat:

- `cloth_rectangle` takes the width and height.
- `cloth_cut` takes four corners. For a triangle, put the fourth corner halfway along
  one of the edges.
- To curve an edge, set how far its middle lies from the straight line between its
  corners.

The cut also decides how heavy each point is. Give the material its mass per area, such
as 0.8 kg/m² for sailcloth, and points where the sheet is narrow become lighter.

Use the flat pattern of the cloth, not a flattened picture of its shape in use. A sail
filled by the wind is curved, so it looks smaller than the piece it was cut from.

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
