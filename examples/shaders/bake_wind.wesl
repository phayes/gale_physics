//! Fill the wind texture for the garden or the ship before the first frame, one texel per invocation.

import gale_physics::fields::wind::wind_tile_texel;
import package::breeze::{wind_cells, wind_seed, wind_side};

@group(0) @binding(0) var tile_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn bake_wind(@builtin(global_invocation_id) texel: vec3u) {
    textureStore(tile_out, texel, wind_tile_texel(texel, wind_side, wind_cells, wind_seed));
}
