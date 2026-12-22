// Sample the air velocity and extra heat above a fire at each point.

import gale_physics::fields::plume::{Plume, plume_heating, plume_velocity};

@group(0) @binding(0) var<uniform> plume: Plume;
@group(0) @binding(1) var<storage> offsets: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> air: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&offsets), arrayLength(&air)) {
        return;
    }
    let offset = offsets[id.x].xyz;
    air[id.x] = vec4f(plume_velocity(offset, plume), plume_heating(offset, plume));
}
