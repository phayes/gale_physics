// Advance the wind by 16 ms and sample the resulting velocity at each point.

import gale_physics::fields::wind::{Wind, wind_advance, wind_velocity};

@group(0) @binding(0) var<uniform> wind: Wind;
@group(0) @binding(1) var<storage> points: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> flows: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&points), arrayLength(&flows)) {
        return;
    }
    flows[id.x] = vec4f(wind_velocity(points[id.x].xyz, wind_advance(wind, 0.016)), 0.0);
}
