# Gale

Gale is a library of shader functions for effects that respond physically to a
scene: grass that bends around a character, leaves in the wind, rain that
bounces, and a campfire that leans with every gust. You import its functions into your own
[WESL](https://wesl-lang.dev/) compute shaders. Your application keeps control
of the buffers, the dispatches and the rendering.

<figure class="gale-demo">
<iframe src="demo/index.html?embed" title="Gale demo: a windy meadow with a campfire, a pond, a flag and a tree" loading="lazy"></iframe>
<figcaption>

Drag in the scene to move the capsule, or
[open the demo fullscreen](demo/index.html). It needs a browser with WebGPU.

</figcaption>
</figure>

Most functions take plain values and return plain values. A step takes a state
and a time step, and returns the new state. You decide how to store it. Ropes,
cloth and rigged trees also use memory shared by a workgroup, as
[Ropes, cloth and plants](connected_objects.md) explains. So does
[rigging](reference/effects/rigging.md).

## Make a ball bounce

This shader moves balls through the air and bounces them off the ground:

```wesl
import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};

@group(0) @binding(0) var<uniform> dt: f32;
@group(0) @binding(1) var<storage, read_write> balls: array<ParticleState_3d>;

@compute @workgroup_size(64)
fn step_balls(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&balls) {
        return;
    }

    // Fall through still air, with a little drag.
    let moved = particle_step_3d(balls[id.x], vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.1, dt);

    // Bounce off flat ground at height 0. Each ball has a radius of 0.1.
    let ground = SurfaceSample_3d(moved.position.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    balls[id.x] = contact_resolve_3d(moved, 0.1, ground, ContactMaterial(0.7, 0.5, 0.6, 0.1));
}
```

## Find what you need

| To make | Start with |
|---|---|
| Something that swings back to its place | [`dynamics::spring`](reference/dynamics/spring.md) |
| Particles, dust, falling leaves | [`dynamics::particle`](reference/dynamics/particle.md) |
| Fast objects slowed by the air | [`dynamics::drag`](reference/dynamics/drag.md) |
| Stiff objects that move, turn and hang from each other | [`dynamics::rigid_body`](reference/dynamics/rigid_body.md) |
| Doors, chains of planks and other joined objects | [`constraints::joint`](reference/constraints/joint.md) |
| Taut ropes and pulleys between stiff objects | [`constraints::tether`](reference/constraints/tether.md) |
| Things carried by a moving vehicle or ship | [`dynamics::moving_frame`](reference/dynamics/moving_frame.md) |
| Masts, cranes and other structures of poles and ropes | [`effects::rigging`](reference/effects/rigging.md) |
| Wind with gusts | [`fields::wind`](reference/fields/wind.md) |
| Explosions, magnets, whirlwinds | [`fields::force`](reference/fields/force.md) |
| Hot air above a fire | [`fields::plume`](reference/fields/plume.md) |
| Collisions with shapes | [`collision::surface`](reference/collision/surface.md), then [`collision::contact`](reference/collision/contact.md) |
| Bullets, pebbles and other fast objects that hit thin shapes | [`collision::sweep`](reference/collision/sweep.md) |
| Grass | [`effects::grass`](reference/effects/grass.md) |
| Ferns, flowers and bushes | [`effects::plant`](reference/effects/plant.md) |
| Trees with branches that curve | [`effects::rigged_tree`](reference/effects/rigged_tree.md) |
| Ropes, cables and vines | [`effects::rope`](reference/effects/rope.md) |
| Flags and curtains | [`effects::cloth`](reference/effects/cloth.md) |
| Jelly, cushions and other soft objects | [`constraints::shape_match`](reference/constraints/shape_match.md) |
| Ripples and wakes on water | [`effects::ripples`](reference/effects/ripples.md) |
| Open sea with wind waves and foam | [`effects::ocean`](reference/effects/ocean.md) |
| Boats and barrels that float | [`effects::floating`](reference/effects/floating.md) |
| Tracks in snow, sand and mud | [`effects::soft_ground`](reference/effects/soft_ground.md) |
| Large fields of distant plants | [`effects::vegetation`](reference/effects/vegetation.md) |
| Flames of candles, torches and campfires | [`effects::flame`](reference/effects/flame.md) |
| Embers and glowing hot objects | [`effects::ember`](reference/effects/ember.md) |
| Thin trails of smoke | [`effects::smoke`](reference/effects/smoke.md) |
| Smoke that billows and flows around objects | [`solvers::gas`](reference/solvers/gas.md) |
| Your own connected objects | [`solvers::xpbd`](reference/solvers/xpbd.md) and [`constraints`](reference/constraints.md) |

[Building a frame](building_a_frame.md) explains units, the order of the steps in
a frame, and what limits the length of a step.
[Water, tracks and fields of grass](grids.md) explains effects that belong to a place.
[Open sea](open_sea.md) shows how to float a boat on waves,
[Tall ship](tall_ship.md) how to give her masts and sails, and
[Smoke and fire](smoke_and_fire.md) how to build a campfire.
The [example shaders](https://github.com/phayes/gale/tree/master/examples/shaders)
put everything together: grass, leaves, rain, hair, ferns, a tree with a rope swing, a flag,
a pond, snow, a rock and a campfire that share a scene with one moving shape.

Effects react to your scene, but never push back on it. For gameplay physics, use
an engine such as Rapier or Jolt.
