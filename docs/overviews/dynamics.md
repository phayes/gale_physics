# Dynamics

Dynamics describes how forces change motion over time. Gravity speeds
up a falling drop. Air resistance slows its fall until the two balance
and the drop falls at a steady speed.

A particle has a position and a velocity. That's enough to follow a
raindrop. A spring can pull a hanging lantern back towards its resting
place when the wind dies down. If you need to follow both
ends of a tumbling plank, a [rigid body](https://en.wikipedia.org/wiki/Rigid_body)
keeps track of how the plank turns as well as where it goes.

Particles, drag and springs work in 2D and 3D. Rigid bodies and moving
frames work in 3D only. [Tall ship](../tall_ship.md#rig-a-ship) uses a
moving frame to follow the masts from the deck as the hull rolls.

## Modules

- particle
- drag
- spring
- rigid_body
- moving_frame

## Let rain reach a steady speed

For a drop falling at 8 m/s in still air, a drag coefficient of
`9.8 / (8 * 8)` per metre makes drag balance gravity. In a crosswind the
drop also picks up speed sideways. The speed that matters for drag is
the drop's speed relative to the air.

```wesl
import gale_physics::dynamics::drag::quadratic_drag_rate_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};

fn fall(drop: ParticleState_3d, wind: vec3f, dt: f32) -> ParticleState_3d {
    let rate = quadratic_drag_rate_3d(drop.velocity - wind, 9.8 / 64.0);
    return particle_step_3d(drop, vec3f(0.0, -9.8, 0.0), wind, rate, dt);
}
```

The rate holds for one step. The
[rain example](https://github.com/phayes/gale_physics/blob/master/examples/shaders/rain.wesl)
takes four steps per frame and checks for contact after each one.
