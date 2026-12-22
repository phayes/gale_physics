// Use one set of physical spring settings to advance both 2D and 3D states.

import gale_physics::dynamics::spring::{
    SpringParams,
    anchored_spring_step_vec2f,
    anchored_spring_step_vec3f,
    spring_from_stiffness
};
import nibe_gpu::animation::spring::{SpringState_vec2f, SpringState_vec3f};

@group(0) @binding(0) var<storage, read_write> flat_states: array<SpringState_vec2f>;
@group(0) @binding(1) var<storage, read_write> states: array<SpringState_vec3f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&flat_states), arrayLength(&states)) {
        return;
    }
    let spring: SpringParams = spring_from_stiffness(24.0, 2.5, 1.0);
    flat_states[id.x] = anchored_spring_step_vec2f(flat_states[id.x], vec2f(1.0), spring, 0.016);
    states[id.x] = anchored_spring_step_vec3f(states[id.x], vec3f(1.0), spring, 0.016);
}
