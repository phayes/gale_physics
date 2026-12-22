//! Share one campfire between the embers, the leaves and the light in the scene.

import gale_physics::effects::ember::PopState;
import gale_physics::effects::flame::{Flame, FlameState, flame_light};
import gale_physics::fields::plume::{Plume, plume_velocity};
import gale_physics::fields::wind::wind_velocity;
import package::scene::Scene;

/// The state of the fire. Occupies 40 bytes. Start with zeros.
public struct Campfire {
    /// The motion of the flames. The hot air above them leans the same way.
    flames: FlameState,
    /// Extra brightness after a pop, which fades within a fraction of a second.
    flash: f32,
    /// Number of pops since the fire was lit.
    pop_total: u32,
    /// When the fire pops next, and how often it popped in this frame.
    pops: PopState,
}

/// The state after this frame's update by `step_campfire`.
@group(0) @binding(14) var<storage> campfire: Campfire;

/// Centre of the fire bed in world space, in metres.
public const campfire_centre = vec3f(-1.95, 0.05, 4.5);

/// Radius of the fire bed in metres. The logs and stones scale with it.
public const campfire_radius = 0.33;

/// The flames of the fire.
public const campfire_flame = Flame(campfire_radius, 1.1, 2.7, 2080.0, 3u);

/// Distance in metres from the capsule within which the flames part and follow it.
public const campfire_reach = 0.3;

// Radius of the ring of stones in metres, measured to their outer edge.
const ring_radius = 2.25 * campfire_radius;

/// Returns the wind velocity at `position`, slowed near the ground, plus the hot air above the fire
/// while it burns.
@must_use
public fn campfire_air(scene: Scene, position: vec3f) -> vec3f {
    let wind = campfire_wind(scene, position);
    if scene.has_fire == 0u {
        return wind;
    }
    return wind + plume_velocity(position - campfire_centre, campfire_plume());
}

/// Returns the column of hot air above the fire.
@must_use
public fn campfire_plume() -> Plume {
    return Plume(campfire.flames.lean.position, campfire_radius, campfire_flame.rise_speed, 900.0);
}

/// Returns the wind velocity at `position` without the fire. Grass slows it in the lowest metre.
@must_use
public fn campfire_wind(scene: Scene, position: vec3f) -> vec3f {
    return smoothstep(-0.2, 1.0, position.y) * wind_velocity(position, scene.wind);
}

/// Returns the centre of the firelight in world space, in metres.
@must_use
public fn campfire_light_centre() -> vec3f {
    return campfire_centre + flame_light(campfire_flame, campfire.flames).centre;
}

/// Returns the brightness of the firelight. At 1, it lights a surface one metre away about as
/// brightly as the sun does.
@must_use
public fn campfire_light_strength(scene: Scene) -> f32 {
    let flicker = flame_light(campfire_flame, campfire.flames).strength;
    return select(0.0, 7.0 * flicker + 6.0 * campfire.flash, scene.has_fire != 0u);
}

/// Returns whether the fire is lit and the ground point at `place` lies inside its ring of stones.
@must_use
public fn campfire_covers(scene: Scene, place: vec2f) -> bool {
    return scene.has_fire != 0u && distance(place, campfire_centre.xz) < ring_radius;
}
