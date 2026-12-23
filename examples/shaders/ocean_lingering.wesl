//! Keep foam from breaking waves visible as the boat or ship moves.
//!
//! Wrap the grid at the texture edges so each patch of water still in range keeps its texture
//! location. Its foam can then fade over several frames.

import gale_physics::effects::ocean::{OceanFoam, OceanSurface, ocean_foam_step, ocean_fold, ocean_surface_add};
import package::ocean_sample::{stored_surface, tile_uv};
import package::ocean_scene::{OceanScene, View, foam_cells, foam_spacing};

@group(0) @binding(0) var<uniform> scene: OceanScene;
@group(0) @binding(1) var<storage, read> view: View;
@group(0) @binding(2) var slopes: texture_2d_array<f32>;
@group(0) @binding(3) var details: texture_2d_array<f32>;
@group(0) @binding(4) var repeating: sampler;
@group(0) @binding(5) var old_foam: texture_2d<f32>;
/// The foam in one cell of the sea.
public struct FoamCell {
    /// Position on the flat, undisturbed sea in metres.
    rest: vec2f,
    /// Previous texture sample, or zero for a cell that just entered the grid.
    old: vec4f,
    /// Amount of foam from breaking waves after this update.
    foam: f32,
}

/// Returns the position and foam history of the grid cell currently mapped to `texel`.
@must_use
public fn lingering_foam(texel: vec2i) -> FoamCell {
    let cell = view.foam_first + ((texel - view.foam_first) & vec2i(foam_cells - 1));
    let rest = (vec2f(cell) + 0.5) * foam_spacing;

    var surface = OceanSurface();
    for (var tile = 0u; tile < 3u; tile++) {
        let uv = tile_uv(rest, tile);
        surface = ocean_surface_add(surface, stored_surface(
            textureSampleLevel(slopes, repeating, uv, tile, 0.0),
            textureSampleLevel(details, repeating, uv, tile, 0.0),
        ));
    }

    // Ignore foam left by a previous cell when a new cell enters the grid.
    let old_offset = cell - view.old_foam_first;
    let was_inside = scene.frame > 0u && all(old_offset >= vec2i(0)) && all(old_offset < vec2i(foam_cells));
    let old = select(vec4f(0.0), textureLoad(old_foam, texel, 0), was_inside);
    let foam = ocean_foam_step(old.x, ocean_fold(surface), OceanFoam(0.62, 0.36, 4.0), scene.dt);
    return FoamCell(rest, old, foam);
}
