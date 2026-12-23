# Fields

A [field](https://en.wikipedia.org/wiki/Field_%28physics%29) gives a
value at each point in space. A wind field tells you which way the air
is moving and how fast. A patch of grass and the dust above it can feel
the same gust, while a flag farther downwind still hangs limp.

Gale's fields take positions in 3D. Some give a velocity, others an
acceleration. A whirlwind moves the air, and drag carries leaves around
with it. An explosion can push the leaves outwards directly. Above a
fire, the same column of hot air can lift sparks and slow their cooling.
See [Smoke and fire](../smoke_and_fire.md#update-a-campfire).

## Modules

- wind
- force
- plume

## Blow dust out of a doorway

Suppose a blast at a doorway scatters dust into a windy street. During
the blast, dust within five metres of the door gets an outward push.
Beyond that distance the wind still carries it along.

```wesl
import gale_physics::fields::wind::{Wind, wind_velocity};
import gale_physics::fields::force::radial_acceleration;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};

fn scatter(dust: ParticleState_3d, door: vec3f, wind: Wind, dt: f32) -> ParticleState_3d {
    let air = wind_velocity(dust.position, wind);
    let push = radial_acceleration(dust.position - door, 10.0, 5.0);
    return particle_step_3d(dust, push, air, 3.0, dt);
}
```

Use the same updated `Wind` for every mote this frame.
[Building a frame](../building_a_frame.md#order) shows where to advance it.
