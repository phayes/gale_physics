// Exercise correction and collision response for both discs and spheres.

import gale_physics::collision::contact::{
    ContactMaterial,
    contact_correction_2d,
    contact_correction_3d,
    contact_project_3d,
    contact_resolve_2d,
    contact_resolve_3d
};
import gale_physics::collision::surface::{SurfaceSample_2d, SurfaceSample_3d};
import gale_physics::dynamics::particle::{ParticleState_2d, ParticleState_3d};

@group(0) @binding(0) var<uniform> material: ContactMaterial;
@group(0) @binding(1) var<storage, read_write> flat_states: array<ParticleState_2d>;
@group(0) @binding(2) var<storage, read_write> states: array<ParticleState_3d>;

const radius = 0.1;
const contact_dt = 1.0 / 600.0;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&flat_states), arrayLength(&states)) {
        return;
    }

    // Correct both position and velocity at the ground. At the wall at x = 0,
    // correct only the position.
    var flat = flat_states[id.x];
    flat = contact_resolve_2d(flat, radius, SurfaceSample_2d(flat.position.y, vec2f(0.0, 1.0), vec2f(0.0)), material);
    flat.position += contact_correction_2d(
        radius,
        SurfaceSample_2d(flat.position.x, vec2f(1.0, 0.0), vec2f(0.0)),
        material.max_correction,
    );
    flat_states[id.x] = flat;

    var state = states[id.x];
    state = contact_resolve_3d(
        state,
        radius,
        SurfaceSample_3d(state.position.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0)),
        material,
    );
    state.position += contact_correction_3d(
        radius,
        SurfaceSample_3d(state.position.x, vec3f(1.0, 0.0, 0.0), vec3f(0.0)),
        material.max_correction,
    );

    // Move without a solver, then derive the velocity from the distance covered.
    let moved = state.position + state.velocity * contact_dt;
    state = contact_project_3d(
        moved,
        state.position,
        radius,
        SurfaceSample_3d(moved.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0)),
        material.friction,
        material.max_correction,
        contact_dt,
    );
    states[id.x] = state;
}
