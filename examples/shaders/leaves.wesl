//! Let leaves glide and tumble through the wind, then turn flat near a surface.
//!
//! Start with a zeroed buffer. Each expired leaf starts a new fall on its next update.

import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_physics::dynamics::particle::{ParticleState_3d, plate_step};
import gale_physics::fields::wind::wind_velocity;
import nibe_gpu::rand::sample::sphere_direction;
import nibe_gpu::transforms::quaternion::{quat_apply_rotation_vector, quat_rotate};
import package::scene::{Scene, field_size, gravity, random, scene_surface};

/// A tumbling leaf. Each array element occupies 48 bytes.
public struct Leaf {
    /// Centre in world space, in metres.
    position: vec3f,
    /// Remaining lifetime in seconds, including time spent on the ground.
    time_left: f32,
    /// World velocity in metres per second.
    velocity: vec3f,
    /// Unit quaternion that rotates the leaf's local y axis into its surface normal.
    orientation: vec4f,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> leaves: array<Leaf>;

// Approximate the leaf as a sphere of this radius in metres for contact.
const leaf_radius = 0.02;

// Drag rates per second for broadside and edgewise motion. Stronger broadside
// resistance lets a tilted leaf glide.
const flat_drag_rate = 8.0;
const edge_drag_rate = 0.8;

// Release a stationary leaf 1 to 8 m above the field with a random tilt.
fn new_leaf(index: u32) -> Leaf {
    let place = random(index, scene.frame, 3u);
    let turn = random(index, scene.frame, 4u);
    return Leaf(
        vec3f((place.x - 0.5) * field_size, mix(1.0, 8.0, place.y), (place.z - 0.5) * field_size),
        mix(8.0, 20.0, turn.z),
        vec3f(0.0),
        quat_apply_rotation_vector(vec4f(0.0, 0.0, 0.0, 1.0), 3.0 * sphere_direction(turn.xy)),
    );
}

// Update one leaf. Hold its orientation fixed during travel, then apply spin.
@compute @workgroup_size(64)
fn step_leaves(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&leaves) {
        return;
    }
    var leaf = leaves[id.x];
    if leaf.time_left <= 0.0 {
        leaves[id.x] = new_leaf(id.x);
        return;
    }

    // Fade out the wind within a metre of the ground so a leaf can settle.
    let shelter = smoothstep(leaf_radius, 1.0, leaf.position.y);
    let wind = shelter * wind_velocity(leaf.position, scene.wind);

    // Rotate the local normal into world space to give the plate its current tilt.
    let normal = quat_rotate(leaf.orientation, vec3f(0.0, 1.0, 0.0));
    var state = ParticleState_3d(leaf.position, leaf.velocity);
    state = plate_step(state, gravity, wind, normal, flat_drag_rate, edge_drag_rate, scene.dt);

    // Resolve contact at the new position. Start flattening the leaf within two radii
    // of the ground or capsule.
    let surface = scene_surface(scene, state.position);
    let landed = surface.distance < 2.0 * leaf_radius;
    let material = ContactMaterial(
        0.0, // Suppress all bounce (restitution).
        0.6, // Friction coefficient for sliding.
        0.5, // Rest speed in m/s. Zero restitution already prevents bounce.
        0.1, // Maximum push out of the surface in metres.
    );
    state = contact_resolve_3d(state, leaf_radius, surface, material);

    // In flight, combine airflow with a fixed random spin for each leaf. Near a
    // surface, turn the closer face towards it.
    var spin = 1.2 * cross(normal, wind - state.velocity) + 3.0 * (random(id.x, 0u, 5u) - 0.5);
    if landed {
        let upright = select(-1.0, 1.0, dot(normal, surface.normal) >= 0.0);
        spin = 8.0 * cross(normal, upright * surface.normal);
    }

    leaf.position = state.position;
    leaf.velocity = state.velocity;
    leaf.orientation = quat_apply_rotation_vector(leaf.orientation, spin * scene.dt);
    leaf.time_left -= scene.dt;
    leaves[id.x] = leaf;
}
