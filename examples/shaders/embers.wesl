//! Send a steady stream of glowing embers up from the campfire and a burst with each pop.
//! Embers drift with the air, cool down and bounce off solid objects.
//!
//! Start with a zeroed buffer. Run after `step_campfire`.

import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_physics::dynamics::drag::quadratic_drag_rate_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
import gale_physics::effects::ember::ember_cool;
import gale_physics::fields::plume::plume_heating;
import nibe_gpu::rand::sample::cone_direction;
import package::campfire::{campfire, campfire_air, campfire_centre, campfire_plume, campfire_radius};
import package::obstacles::obstacle_surface;
import package::scene::{Scene, gravity, random};

/// One ember. Each array element occupies 32 bytes.
public struct Ember {
    /// Centre in world space, in metres.
    position: vec3f,
    /// Temperature in kelvin. Embers below `coldest_ember` are dark and wait to be reused.
    temperature: f32,
    /// World velocity in metres per second.
    velocity: vec3f,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> embers: array<Ember>;

/// Temperature in kelvin below which an ember no longer glows.
public const coldest_ember = 850.0;

// Reserve the first 40 slots for rising embers. Cycle through 10 groups of 8 for bursts.
const rising_embers = 40u;
const burst_size = 8u;
const burst_count = 10u;

// Check for collisions four times per frame so fast embers are less likely to skip a pond wall.
const substeps = 4u;
// Approximate the ember as a sphere of this radius in metres for contact.
const ember_radius = 0.01;
// Temperature of the air away from the fire, in kelvin (17 °C).
const air_temperature = 290.0;

// Start an ember somewhere in the fire bed.
fn new_ember(index: u32, direction: vec3f, speed: f32) -> Ember {
    let place = random(index, scene.frame, 6u);
    let around = 6.2831853 * place.x;
    let away = 0.8 * campfire_radius * sqrt(place.y);
    let position = campfire_centre + vec3f(cos(around) * away, 0.1 + 0.2 * place.z, sin(around) * away);
    return Ember(position, mix(1400.0, 1800.0, random(index, scene.frame, 7u).x), direction * speed);
}

// Advance one ember and store the result for drawing and the next frame.
@compute @workgroup_size(64)
fn step_embers(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&embers) {
        return;
    }
    var ember = embers[id.x];
    let chance = random(id.x, scene.frame, 22u);
    if id.x < rising_embers {
        // Wait a random time before reusing a cold ember, about one second on average.
        if ember.temperature < coldest_ember {
            if chance.x < 1.0 - exp(-scene.dt) {
                embers[id.x] = new_ember(id.x, vec3f(0.0, 1.0, 0.0), 1.0);
            }
            return;
        }
    } else {
        // Each pop uses the next group in turn. All embers in a group fly out in roughly the same
        // direction.
        let group = (id.x - rising_embers) / burst_size;
        if (campfire.pop_total + burst_count - 1u - group) % burst_count < campfire.pops {
            let aim = cone_direction(random(group, scene.frame, 23u).xy, 0.6).xzy;
            let direction = normalize(aim + 0.7 * (chance - 0.5));
            embers[id.x] = new_ember(id.x, direction, mix(3.0, 14.0, random(id.x, scene.frame, 7u).y));
            return;
        }
        if ember.temperature < coldest_ember {
            return;
        }
    }

    // Use the same size each frame for drag and cooling. Smaller embers slow and cool faster.
    let size = random(id.x, 0u, 24u);
    let dt = scene.dt / f32(substeps);
    var state = ParticleState_3d(ember.position, ember.velocity);
    for (var i = 0u; i < substeps; i++) {
        // Doubling the ember's speed relative to the air quadruples the drag force.
        let air = campfire_air(scene, state.position);
        let rate = quadratic_drag_rate_3d(state.velocity - air, mix(6.0, 50.0, size.x));
        state = particle_step_3d(state, gravity, air, rate, dt);

        // Check for impacts after each move. At 30 frames per second, gravity adds about
        // 0.082 m/s per substep. With a third of the approach speed retained, a bounce threshold
        // above 0.082 / (1 - 0.3) ≈ 0.12 m/s lets small bounces die out.
        let surface = obstacle_surface(scene, state.position, scene.dt - f32(i + 1u) * dt);
        let material = ContactMaterial(
            0.3, // Keep about a third of the approach speed (restitution).
            0.4, // Friction coefficient for sliding.
            0.2, // Suppress bounces at or below this speed in m/s.
            0.2, // Maximum push out of the surface in metres.
        );
        state = contact_resolve_3d(state, ember_radius, surface, material);
    }

    let air = air_temperature + plume_heating(state.position - campfire_centre, campfire_plume());
    let temperature = ember_cool(ember.temperature, air, mix(0.08, 0.3, size.x), scene.dt);
    embers[id.x] = Ember(state.position, temperature, state.velocity);
}
