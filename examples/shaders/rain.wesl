//! Make fast raindrops bounce briefly on impact before recycling them.
//!
//! At 8 m/s a drop travels over 10 cm in a 60 Hz frame. Split each frame into four
//! steps to reduce overlap with the surface. Start with a zeroed buffer so every drop
//! spawns on the first update.

import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_physics::collision::surface::surface_nearest_3d;
import gale_physics::dynamics::drag::quadratic_drag_rate_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
import gale_physics::fields::wind::wind_velocity;
import package::rock::rock_surface;
import package::scene::{Scene, field_size, gravity, random, scene_surface};

/// One raindrop or splash. Each array element occupies 32 bytes.
public struct Drop {
    /// Centre in world space, in metres.
    position: vec3f,
    /// Seconds left before this slot can start a new drop.
    time_left: f32,
    /// World velocity in metres per second.
    velocity: vec3f,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> drops: array<Drop>;

// Check contact four times per frame to catch fast impacts.
const substeps = 4u;
// Approximate the drop as a sphere of this radius in metres for contact.
const drop_radius = 0.01;
// Keep a splash visible for at most this many seconds of remaining lifetime.
const splash_time = 0.25;

// For a terminal speed near 8 m/s, use 9.8 / 8^2 ≈ 0.153 per metre.
const drag_coefficient = 0.153;

// Start 2 to 12 m above the field, falling at 8 m/s relative to the mean wind.
fn new_drop(index: u32) -> Drop {
    let place = random(index, scene.frame, 8u);
    return Drop(
        vec3f((place.x - 0.5) * field_size, mix(2.0, 12.0, place.y), (place.z - 0.5) * field_size),
        4.0,
        scene.wind.velocity + vec3f(0.0, -8.0, 0.0),
    );
}

// Sample wind once per drop and recompute drag and contact at every substep.
@compute @workgroup_size(64)
fn step_rain(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&drops) {
        return;
    }
    var drop = drops[id.x];
    if drop.time_left <= 0.0 {
        drops[id.x] = new_drop(id.x);
        return;
    }

    let wind = wind_velocity(drop.position, scene.wind);
    let dt = scene.dt / f32(substeps);
    var state = ParticleState_3d(drop.position, drop.velocity);
    var time_left = drop.time_left - scene.dt;
    for (var i = 0u; i < substeps; i++) {
        let rate = quadratic_drag_rate_3d(state.velocity - wind, drag_coefficient);
        state = particle_step_3d(state, gravity, wind, rate, dt);

        // The scene holds the capsule at frame end. Subtract the travel still to come
        // so the collision uses its position at the end of this substep.
        var now = scene;
        let remaining = scene.dt - f32(i + 1u) * dt;
        now.capsule_a -= scene.capsule_velocity * remaining;
        now.capsule_b -= scene.capsule_velocity * remaining;

        // Cap the remaining lifetime on impact. Later hits cannot extend the splash.
        var surface = scene_surface(now, state.position);
        if scene.has_rock != 0u {
            surface = surface_nearest_3d(surface, rock_surface(state.position));
        }
        if surface.distance <= drop_radius {
            time_left = min(time_left, splash_time);
        }
        let material = ContactMaterial(
            0.2, // Keep 20% of approach speed (restitution).
            0.1, // Friction coefficient for sliding.
            0.15, // Suppress bounces at or below this speed in m/s.
            0.2, // Maximum push out of the surface in metres.
        );
        state = contact_resolve_3d(state, drop_radius, surface, material);
    }
    drops[id.x] = Drop(state.position, time_left, state.velocity);
}
