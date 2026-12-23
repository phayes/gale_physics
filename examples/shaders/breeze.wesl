//! Read the wind pattern that `bake_wind` stores in a 3D texture at startup.
//! All garden effects call `scene_wind` so they feel the same passing gusts.
//! The ship's sails call `baked_wind` with the ship's wind settings.

import gale_physics::fields::wind::{Wind, wind_tile_uv, wind_velocity_from_tile};
import package::scene::Scene;

/// Number of texels along each edge. Keep this equal to `WIND_SIDE` in
/// `demo/wind.js` so the shader fills the whole texture.
public const wind_side = 64u;

/// Number of gusts or eddies along each edge. In every `Wind`, each component
/// of `gust_cells` and `turbulence_cells` must be a multiple of `wind_cells`
/// so the pattern repeats without a jump.
public const wind_cells = 8;

/// Change this seed before filling the texture to get a different wind pattern.
public const wind_seed = 7u;

@group(0) @binding(19) var wind_tile: texture_3d<f32>;
@group(0) @binding(20) var wind_sampler: sampler;

/// Returns the garden's air velocity in metres per second at world position `position`.
@must_use
public fn scene_wind(scene: Scene, position: vec3f) -> vec3f {
    return baked_wind(position, scene.wind);
}

/// Returns air velocity in metres per second at world position `position`.
/// The texture supplies the pattern, so `wind.seed` has no effect here.
@must_use
public fn baked_wind(position: vec3f, wind: Wind) -> vec3f {
    let uv = wind_tile_uv(position, wind, wind_cells);
    let gusts = textureSampleLevel(wind_tile, wind_sampler, uv.gusts, 0.0);
    let eddies = textureSampleLevel(wind_tile, wind_sampler, uv.eddies, 0.0);
    return wind_velocity_from_tile(wind, gusts, eddies);
}
