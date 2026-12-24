# Constraints

A [constraint](https://en.wikipedia.org/wiki/Constraint_%28mechanics%29)
limits how parts of an object can move relative to one another. A door
can swing on its hinges, but the hinged edge stays against the post.

For a strand of hair, two constraints do different jobs. One keeps
neighbouring points the same distance apart. The other straightens a
kink. A strand that bends easily can still be hard to stretch.

Gale's constraints work in 3D. One invocation can handle a short strand.
For a whole rope or sheet of cloth, Gale also has
[effects](../connected_objects.md) that share the work across a workgroup.

Soft objects such as jelly need no links between their points.
[Shape matching](constraints/shape_match.md) pulls the whole group back
into its original shape at once.

## Modules

- distance
- bend
- shape
- shape_match
- joint
- tether

## Hold a strand at its root

The first two points are fixed. One lies just below the root and the
other at the root, so together they set the direction the hair grows.
The third is free to move. Bending draws it back towards that direction.
The distance constraint keeps it 3.5 cm from the root.

```wesl
import gale_physics::constraints::bend::{PointTriple_3d, bend_xpbd_3d};
import gale_physics::constraints::distance::{PointPair_3d, distance_xpbd_3d};

fn first_link(root: vec3f, direction: vec3f, tip: vec3f, dt: f32) -> vec3f {
    let below = root - 0.035 * direction;
    let points = PointTriple_3d(below, root, tip);
    let inverse_mass = vec3f(0.0, 0.0, 1000.0);
    let bent = bend_xpbd_3d(points, inverse_mass, 2.0, dt);
    return distance_xpbd_3d(PointPair_3d(bent.b, bent.c), inverse_mass.yz, 0.035, 0.0, dt).b;
}
```

Pass a unit direction and the predicted tip position for one short step
of `dt` seconds. An inverse mass of zero holds a point fixed.
The [hair example](https://github.com/phayes/gale/blob/master/examples/shaders/hair.wesl)
continues along the strand to the last point.
