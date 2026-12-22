// Sample an outward push from the origin and a swirl around the y axis at each point.

import gale_physics::fields::force::{radial_acceleration, vortex_velocity};

@group(0) @binding(0) var<storage> points: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> accelerations: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> flows: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&points), min(arrayLength(&accelerations), arrayLength(&flows))) {
        return;
    }
    let point = points[id.x].xyz;
    accelerations[id.x] = vec4f(radial_acceleration(point, 10.0, 5.0), 0.0);
    flows[id.x] = vec4f(vortex_velocity(point, vec3f(0.0, 1.0, 0.0), 8.0, 2.0), 0.0);
}
