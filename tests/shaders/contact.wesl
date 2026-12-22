// Exercise correction and collision response for both discs and spheres.

import gale_physics::collision::contact::{
    ContactMaterial,
    contact_correction_2d,
    contact_correction_3d,
    contact_resolve_2d,
    contact_resolve_3d
};
import gale_physics::collision::surface::{SurfaceSample_2d, SurfaceSample_3d};
import gale_physics::dynamics::particle::{ParticleState_2d, ParticleState_3d};

@group(0) @binding(0) var<uniform> material: ContactMaterial;
@group(0) @binding(1) var<storage, read_write> flat_states: array<ParticleState_2d>;
@group(0) @binding(2) var<storage, read_write> states: array<ParticleState_3d>;

const radius = 0.1;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&flat_states), arrayLength(&states)) {
        return;
    }

    // Let the ground change position and velocity. At the wall x = 0, correct only the
    // position.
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
    states[id.x] = state;
}
