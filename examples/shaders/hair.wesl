//! Grow short hair on top of the capsule and let it swing as the capsule moves.
//!
//! Each invocation simulates a whole strand, reading and writing its points in the storage
//! buffer. Allocate 32 bytes per point and start the buffer at zero. The hair then starts out
//! straight.

import gale_physics::collision::contact::contact_project_3d;
import gale_physics::constraints::bend::{PointTriple_3d, bend_xpbd_3d};
import gale_physics::constraints::distance::{PointPair_3d, distance_xpbd_3d};
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
import gale_physics::fields::wind::wind_velocity;
import nibe_gpu::rand::sample::sphere_direction;
import package::scene::{Scene, gravity, past_capsule_surface, random};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> hair_points: array<ParticleState_3d>;

/// Number of points in each strand. The first is the root. Match this value in
/// `demo/main.js`.
public const points_per_strand = 12u;

const spacing = 0.035;
const inverse_mass = 1000.0;
const bend_compliance = 2.0;
const wind_drag_rate = 3.0;
const hair_radius = 0.004;
const steps_per_frame = 8u;

// Returns the direction in which a strand grows, somewhere on the upper part of the capsule's
// rounded end.
fn root_direction(strand: u32) -> vec3f {
    let direction = sphere_direction(random(strand, 0u, 11u).xy);
    return normalize(vec3f(direction.x, abs(direction.y) + 0.15, direction.z));
}

// Update one strand. Positions in the buffer are relative to the centre of the capsule's upper
// end, where it is at the end of the frame.
@compute @workgroup_size(64)
fn step_hair(@builtin(global_invocation_id) id: vec3u) {
    let base = id.x * points_per_strand;
    if base + points_per_strand > arrayLength(&hair_points) {
        return;
    }
    let outward = root_direction(id.x);
    let root = outward * scene.capsule_radius;
    let wind = wind_velocity(scene.capsule_b + root, scene.wind);
    let dt = scene.dt / f32(steps_per_frame);

    // Start new hair straight. Move old hair back by the distance that the capsule covers in
    // this frame, because positions are relative to it.
    for (var i = 1u; i < points_per_strand; i++) {
        let position = hair_points[base + i].position;
        if all(position == vec3f(0.0)) {
            hair_points[base + i].position = root + outward * (spacing * f32(i)) - scene.capsule_velocity * scene.dt;
        } else {
            hair_points[base + i].position = position - scene.capsule_velocity * scene.dt;
        }
    }

    for (var step = 1u; step <= steps_per_frame; step++) {
        // Hold the root, and a point below it that gives the hair its direction.
        let seconds_ago = scene.dt - f32(step) * dt;
        let moved_root = root - scene.capsule_velocity * seconds_ago;
        var a = moved_root - outward * spacing;
        var b = moved_root;
        var weights = vec3f(0.0, 0.0, inverse_mass);

        // Work from the root to the tip. Only three points are needed at a time. A point is
        // finished when the next two have been solved.
        for (var i = 1u; i < points_per_strand; i++) {
            let state = hair_points[base + i];
            let velocity = particle_step_3d(state, gravity, wind, wind_drag_rate, dt).velocity;
            let c = state.position + velocity * dt;
            let bent = bend_xpbd_3d(PointTriple_3d(a, b, c), weights, bend_compliance, dt);
            let linked = distance_xpbd_3d(PointPair_3d(bent.b, bent.c), weights.yz, spacing, 0.0, dt);
            if i >= 3u {
                finish_point(base + i - 2u, bent.a, seconds_ago, dt);
            }
            a = linked.a;
            b = linked.b;
            weights = vec3f(weights.yz, inverse_mass);
        }
        finish_point(base + points_per_strand - 2u, a, seconds_ago, dt);
        finish_point(base + points_per_strand - 1u, b, seconds_ago, dt);
    }

    // Keep the root for drawing.
    hair_points[base].position = root;
}

// Keeps a solved point out of the capsule, then stores its position and velocity.
fn finish_point(slot: u32, solved: vec3f, seconds_ago: f32, dt: f32) {
    let surface = past_capsule_surface(scene, scene.capsule_b + solved, seconds_ago);
    hair_points[slot] = contact_project_3d(solved, hair_points[slot].position, hair_radius, surface, 0.2, 0.02, dt);
}
