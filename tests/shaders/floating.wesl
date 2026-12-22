// Advance each barrel by one step on a slow swell. Apply the wind at the top of the barrel.

import gale_physics::effects::floating::{
    FloatingBody,
    FloatingPart,
    FloatingState,
    FloatingWater,
    floating_force_at,
    floating_load_add,
    floating_part_load,
    floating_part_position,
    floating_step
};

struct Swell {
    height: f32,
    time: f32,
    dt: f32,
}

@group(0) @binding(0) var<uniform> swell: Swell;
@group(0) @binding(1) var<storage, read_write> barrels: array<FloatingState>;

const barrel = FloatingBody(80.0, vec3f(8.0, 5.0, 8.0));

fn water_at(place: vec2f) -> FloatingWater {
    let phase = 0.4 * place.x - 2.0 * swell.time;
    return FloatingWater(swell.height * sin(phase), vec3f(0.0, -2.0 * swell.height * cos(phase), 0.0));
}

@compute @workgroup_size(64)
fn step_barrels(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&barrels) {
        return;
    }
    let state = barrels[id.x];
    let top = FloatingPart(vec3f(0.0, 0.4, 0.0), vec3f(0.1), vec3f(0.0), vec3f(0.0));
    let to_top = floating_part_position(state, top) - state.position;
    var load = floating_force_at(to_top, vec3f(5.0, 0.0, 0.0));
    for (var i = 0u; i < 3u; i++) {
        let part = FloatingPart(vec3f(0.0, 0.3 * f32(i) - 0.3, 0.0), vec3f(0.5, 0.3, 0.5), vec3f(1.0), vec3f(1.0));
        let water = water_at(floating_part_position(state, part).xz);
        load = floating_load_add(load, floating_part_load(state, part, water, 1000.0, 9.81));
    }
    barrels[id.x] = floating_step(state, barrel, load, 9.81, swell.dt);
}
