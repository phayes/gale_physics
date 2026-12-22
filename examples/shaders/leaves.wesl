//! Let leaves glide and tumble through the wind, then turn flat near a surface.
//!
//! Start with a zeroed buffer. Each expired leaf starts a new fall on its next update.

import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_height_3d, surface_nearest_3d};
import gale_physics::dynamics::particle::{ParticleState_3d, plate_step};
import gale_physics::effects::soft_ground::GroundCell;
import gale_physics::effects::water::WaterCell;
import gale_physics::fields::wind::wind_velocity;
import nibe_gpu::math::interpolation::bilinear_f32;
import nibe_gpu::memory::index::flatten_2d;
import nibe_gpu::rand::sample::sphere_direction;
import nibe_gpu::transforms::quaternion::{quat_apply_rotation_vector, quat_rotate};
import package::pond::{pond_covers, pond_grid_place, pond_level, pond_size, pond_spacing};
import package::rock::rock_surface;
import package::scene::{Scene, field_size, gravity, random, scene_surface};
import package::snow::{snow_covers, snow_is_stored, snow_level, snow_nearest_cell, snow_slot, snow_spacing};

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
@group(0) @binding(2) var<storage> pond_cells: array<WaterCell>;
@group(0) @binding(3) var<storage> snow_cells: array<GroundCell>;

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

// Treat water as a moving surface so leaves can float on the waves.
fn water_surface(point: vec3f) -> SurfaceSample_3d {
    // Find the four cells around the point.
    let place = pond_grid_place(point.xz);
    let low = min(vec2u(place), pond_size - 2u);
    let t = place - vec2f(low);
    let first = flatten_2d(low, pond_size);
    let c00 = pond_cells[first];
    let c10 = pond_cells[first + 1u];
    let c01 = pond_cells[first + pond_size.x];
    let c11 = pond_cells[first + pond_size.x + 1u];

    // Blend wave height and vertical velocity from the four cells. The velocity omits the
    // height change caused directly by the capsule. Estimate both slopes from the same heights.
    // At or beyond an outermost centre, set the slope along that axis to zero.
    let height = pond_level + bilinear_f32(c00.height, c10.height, c01.height, c11.height, t);
    let velocity = bilinear_f32(c00.velocity, c10.velocity, c01.velocity, c11.velocity, t);
    let slope = vec2f(
        mix(c10.height - c00.height, c11.height - c01.height, t.y),
        mix(c01.height - c00.height, c11.height - c10.height, t.x),
    ) / pond_spacing;
    let between = (place > vec2f(0.0)) & (place < vec2f(pond_size - 1u));
    return surface_from_height_3d(point.y - height, select(vec2f(0.0), slope, between), vec3f(0.0, velocity, 0.0));
}

// Return snow height above the ground in metres. Repeat the nearest cell beyond the snow's edge
// and use untouched height outside the stored window.
fn snow_height(cell: vec2i) -> f32 {
    let inside = snow_nearest_cell(cell);
    if snow_is_stored(scene.snow_window, inside) {
        return snow_level + snow_cells[snow_slot(inside)].height;
    }
    return snow_level;
}

// Blend four snow heights and estimate the slope there. Treat the snow as stationary for
// contact.
fn snow_surface(point: vec3f) -> SurfaceSample_3d {
    let place = point.xz / snow_spacing - 0.5;
    let low = vec2i(floor(place));
    let t = place - floor(place);
    let c00 = snow_height(low);
    let c10 = snow_height(low + vec2i(1, 0));
    let c01 = snow_height(low + vec2i(0, 1));
    let c11 = snow_height(low + vec2i(1, 1));
    let slope = vec2f(mix(c10 - c00, c11 - c01, t.y), mix(c01 - c00, c11 - c10, t.x)) / snow_spacing;
    return surface_from_height_3d(point.y - bilinear_f32(c00, c10, c01, c11, t), slope, vec3f(0.0));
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

    // Reduce wind in the last metre above the ground, still water level or untouched snow level
    // so a leaf can settle.
    var floor_height = select(0.0, pond_level, pond_covers(scene, leaf.position.xz, 0.0));
    floor_height = select(floor_height, snow_level, snow_covers(scene, leaf.position.xz));
    let shelter = smoothstep(leaf_radius, 1.0, leaf.position.y - floor_height);
    let wind = shelter * wind_velocity(leaf.position, scene.wind);

    // Rotate the local normal into world space to give the plate its current tilt.
    let normal = quat_rotate(leaf.orientation, vec3f(0.0, 1.0, 0.0));
    var state = ParticleState_3d(leaf.position, leaf.velocity);
    state = plate_step(state, gravity, wind, normal, flat_drag_rate, edge_drag_rate, scene.dt);

    // At the new position, choose the smallest signed distance among the ground, capsule
    // and any enabled rock, water or snow here. Within two leaf radii, start turning the
    // leaf flat against that surface.
    var surface = scene_surface(scene, state.position);
    if scene.has_rock != 0u {
        surface = surface_nearest_3d(surface, rock_surface(state.position));
    }
    if pond_covers(scene, state.position.xz, 0.0) {
        surface = surface_nearest_3d(water_surface(state.position), surface);
    } else if snow_covers(scene, state.position.xz) {
        surface = surface_nearest_3d(snow_surface(state.position), surface);
    }
    let landed = surface.distance < 2.0 * leaf_radius;
    let material = ContactMaterial(
        0.0, // Suppress all bounce (restitution).
        0.6, // Friction coefficient for sliding.
        0.5, // Rest speed in m/s. Zero restitution already prevents bounce.
        0.1, // Maximum push out of the surface in metres.
    );
    state = contact_resolve_3d(state, leaf_radius, surface, material);

    // In flight, combine airflow with a random spin fixed for each leaf. Near a surface, tilt
    // the leaf towards whichever flat orientation requires less rotation.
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
