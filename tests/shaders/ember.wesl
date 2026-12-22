// Update each ember's temperature and write its linear RGB glow, with brightness 1 at 1600 K.

import gale_physics::effects::ember::{blackbody_brightness, blackbody_colour, ember_cool};

struct Fire {
    air_temperature: f32,
    cooling_rate: f32,
    dt: f32,
}

@group(0) @binding(0) var<uniform> fire: Fire;
@group(0) @binding(1) var<storage, read_write> temperatures: array<f32>;
@group(0) @binding(2) var<storage, read_write> light: array<vec4f>;

@compute @workgroup_size(64)
fn cool(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&temperatures), arrayLength(&light)) {
        return;
    }
    let temperature = ember_cool(temperatures[id.x], fire.air_temperature, fire.cooling_rate, fire.dt);
    temperatures[id.x] = temperature;
    light[id.x] = vec4f(blackbody_colour(temperature) * blackbody_brightness(temperature, 1600.0), 1.0);
}
