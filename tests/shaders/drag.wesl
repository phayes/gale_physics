// Compute drag rates for the same relative velocity in the xy plane and in 3D.

import gale_physics::dynamics::drag::{quadratic_drag_rate_2d, quadratic_drag_rate_3d};

@group(0) @binding(0) var<storage> velocities: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> rates: array<vec2f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&velocities), arrayLength(&rates)) {
        return;
    }
    let velocity = velocities[id.x].xyz;
    rates[id.x] = vec2f(quadratic_drag_rate_2d(velocity.xy, 0.3), quadratic_drag_rate_3d(velocity, 0.3));
}
