// Advance the wind by 16 ms and sample the resulting velocity at each point. `main`
// calculates the pattern. `bake` stores a tile of it and `read` samples that tile.

import gale_physics::fields::wind::{
    Wind,
    wind_advance,
    wind_tile_texel,
    wind_tile_uv,
    wind_velocity,
    wind_velocity_from_tile
};

@group(0) @binding(0) var<uniform> wind: Wind;
@group(0) @binding(1) var<storage> points: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> flows: array<vec4f>;
@group(0) @binding(3) var tile_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var tile: texture_3d<f32>;
@group(0) @binding(5) var tile_sampler: sampler;

const tile_cells = 8;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&points), arrayLength(&flows)) {
        return;
    }
    flows[id.x] = vec4f(wind_velocity(points[id.x].xyz, wind_advance(wind, 0.016)), 0.0);
}

@compute @workgroup_size(4, 4, 4)
fn bake(@builtin(global_invocation_id) texel: vec3u) {
    textureStore(tile_out, texel, wind_tile_texel(texel, textureDimensions(tile_out).x, tile_cells, wind.seed));
}

@compute @workgroup_size(64)
fn read(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&points), arrayLength(&flows)) {
        return;
    }
    let now = wind_advance(wind, 0.016);
    let uv = wind_tile_uv(points[id.x].xyz, now, tile_cells);
    let gusts = textureSampleLevel(tile, tile_sampler, uv.gusts, 0.0);
    let eddies = textureSampleLevel(tile, tile_sampler, uv.eddies, 0.0);
    flows[id.x] = vec4f(wind_velocity_from_tile(now, gusts, eddies), 0.0);
}
