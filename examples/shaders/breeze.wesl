//! Read the garden's wind from the texture that `bake_wind` fills at startup. Every
//! effect uses this wind, so they all respond to the same gusts.

import gale_physics::fields::wind::{wind_tile_uv, wind_velocity_from_tile};
import package::scene::Scene;

/// Texels along each edge of the wind texture. Match `WIND_SIDE` in `demo/wind.js`.
public const wind_side = 64u;

/// Gusts or eddies along each edge of the wind texture. `gust_cells` and
/// `turbulence_cells` in the scene's wind must be multiples of this.
public const wind_cells = 8;

/// Selects the wind pattern stored in the texture.
public const wind_seed = 7u;

@group(0) @binding(19) var wind_tile: texture_3d<f32>;
@group(0) @binding(20) var wind_sampler: sampler;

/// Returns the wind velocity at a world position, in metres per second.
@must_use
public fn scene_wind(scene: Scene, position: vec3f) -> vec3f {
    let uv = wind_tile_uv(position, scene.wind, wind_cells);
    let gusts = textureSampleLevel(wind_tile, wind_sampler, uv.gusts, 0.0);
    let eddies = textureSampleLevel(wind_tile, wind_sampler, uv.eddies, 0.0);
    return wind_velocity_from_tile(scene.wind, gusts, eddies);
}
