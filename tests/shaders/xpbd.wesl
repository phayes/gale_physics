// Apply a scalar constraint to pull each point towards y = 0, then a vector
// constraint to move it to its target.

import gale_physics::solvers::xpbd::{xpbd_multiplier_change_f32, xpbd_multiplier_change_vec3f};

@group(0) @binding(0) var<storage> targets: array<vec3f>;
@group(0) @binding(1) var<storage, read_write> points: array<vec4f>;

const xpbd_dt = 1.0 / 600.0;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&targets), arrayLength(&points)) {
        return;
    }
    var position = points[id.x].xyz;
    let inverse_mass = points[id.x].w;
    position.y += inverse_mass * xpbd_multiplier_change_f32(position.y, inverse_mass, 0.001, 0.0, xpbd_dt);
    position += inverse_mass
        * xpbd_multiplier_change_vec3f(position - targets[id.x], inverse_mass, 0.0, vec3f(0.0), xpbd_dt);
    points[id.x] = vec4f(position, inverse_mass);
}
