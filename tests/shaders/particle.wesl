// Step 2D and 3D particles through wind, then apply a second step with plate drag to
// the 3D result.

import gale_physics::dynamics::particle::{
    ParticleState_2d,
    ParticleState_3d,
    particle_step_2d,
    particle_step_3d,
    plate_step
};

@group(0) @binding(0) var<storage, read_write> flat_states: array<ParticleState_2d>;
@group(0) @binding(1) var<storage, read_write> states: array<ParticleState_3d>;

const dt = 0.016;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&flat_states), arrayLength(&states)) {
        return;
    }
    flat_states[id.x] = particle_step_2d(flat_states[id.x], vec2f(0.0, -9.8), vec2f(1.0, 0.0), 2.0, dt);

    let dust = particle_step_3d(states[id.x], vec3f(0.0, -9.8, 0.0), vec3f(1.0, 0.0, 0.0), 2.0, dt);
    states[id.x] = plate_step(dust, vec3f(0.0, -9.8, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), 6.0, 0.5, dt);
}
