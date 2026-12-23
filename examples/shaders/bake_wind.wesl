//! Run once before the first frame of the garden or ship demo. Each shader invocation
//! writes one texel of the wind pattern that `breeze.wesl` reads throughout the scene.

import gale_physics::fields::wind::wind_tile_texel;
import package::breeze::{wind_cells, wind_seed, wind_side};

@group(0) @binding(0) var tile_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn bake_wind(@builtin(global_invocation_id) texel: vec3u) {
    textureStore(tile_out, texel, wind_tile_texel(texel, wind_side, wind_cells, wind_seed));
}
