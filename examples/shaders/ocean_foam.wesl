//! Update the foam that lingers around the boat's camera.

import package::ocean_lingering::lingering_foam;

@group(0) @binding(6) var new_foam: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn step_foam(@builtin(global_invocation_id) id: vec3u) {
    let texel = vec2i(id.xy);
    textureStore(new_foam, texel, vec4f(lingering_foam(texel).foam, 0.0, 0.0, 0.0));
}
