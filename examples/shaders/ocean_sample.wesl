//! Read the ocean's textures.

import gale_physics::effects::ocean::OceanSurface;
import nibe_gpu::math::interpolation::bilinear_vec3f;
import package::ocean_scene::{points, tiles};

fn load(displacement: texture_2d_array<f32>, texel: vec2i, tile: u32, level: u32) -> vec3f {
    let wrapped = texel & vec2i(i32(points >> level) - 1);
    return textureLoad(displacement, wrapped, tile, level).xyz;
}

fn load_smoothly(displacement: texture_2d_array<f32>, rest: vec2f, tile: u32, level: u32) -> vec3f {
    // Each texel of a smaller copy lies in the middle of the points it averages.
    let texel_size = tiles[tile].size / f32(points >> level);
    let place = rest / texel_size - 0.5 + 0.5 / f32(1u << level);
    let first = vec2i(floor(place));
    return bilinear_vec3f(
        load(displacement, first, tile, level),
        load(displacement, first + vec2i(1, 0), tile, level),
        load(displacement, first + vec2i(0, 1), tile, level),
        load(displacement, first + 1, tile, level),
        fract(place),
    );
}

/// Returns how far the water with the rest position `rest` has moved along x, y and z. Waves too
/// short to show at `spacing` metres between samples are left out. Pass 0 for all waves.
@must_use
public fn displacement_at(displacement: texture_2d_array<f32>, rest: vec2f, spacing: f32) -> vec3f {
    var total = vec3f(0.0);
    for (var tile = 0u; tile < 3u; tile++) {
        let texels = spacing * f32(points) / tiles[tile].size;
        let level = clamp(log2(max(texels, 1e-6)), 0.0, 8.0);
        let lower = u32(level);

        // The smallest copies are almost flat, so fade them out.
        if level < 6.0 {
            total += min(6.0 - level, 1.0) * mix(
                load_smoothly(displacement, rest, tile, lower),
                load_smoothly(displacement, rest, tile, lower + 1u),
                fract(level),
            );
        }
    }
    return total;
}

/// Returns the texture coordinates of `rest` in `tile`.
@must_use
public fn tile_uv(rest: vec2f, tile: u32) -> vec2f {
    return rest / tiles[tile].size + 0.5 / f32(points);
}

/// Returns the slopes and stretch stored in one sample of the `slopes` and `details` textures. The
/// displacement is zero.
@must_use
public fn stored_surface(slopes: vec4f, details: vec4f) -> OceanSurface {
    return OceanSurface(vec3f(0.0), slopes.xy, vec3f(slopes.zw, details.x));
}
