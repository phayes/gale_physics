//! Sample the repeating ocean tiles at positions on the flat, undisturbed sea.

import gale_physics::effects::floating::FloatingWater;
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

/// Returns the combined x, y and z displacement in metres at rest position `rest`. Set
/// `spacing` to the distance between samples in metres to smooth out short waves. Pass 0 for
/// full detail.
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

/// Estimates water height in metres and velocity in m/s at a fixed horizontal position `place`
/// in metres. Set `share` from 0 at `before` to 1 at `now`. Pass the positive time between
/// samples as `dt` in seconds. Waves shorter than about twice `spacing` metres are smoothed
/// out.
@must_use
public fn water_between(
    before: texture_2d_array<f32>,
    now: texture_2d_array<f32>,
    place: vec2f,
    spacing: f32,
    share: f32,
    dt: f32,
) -> FloatingWater {
    // Find the point on the flat sea that the waves move to `place`.
    var rest = place;
    var first = vec3f(0.0);
    var last = vec3f(0.0);
    for (var i = 0u; i < 5u; i++) {
        last = displacement_at(now, rest, spacing);
        first = displacement_at(before, rest, spacing);
        rest = place - mix(first, last, share).xz;
    }
    return FloatingWater(mix(first.y, last.y, share), (last - first) / dt);
}

/// Returns texture coordinates for `rest` in metres, with grid points aligned to texel
/// centres.
@must_use
public fn tile_uv(rest: vec2f, tile: u32) -> vec2f {
    return rest / tiles[tile].size + 0.5 / f32(points);
}

/// Returns slopes and stretch from matching samples of `slopes` and `details`. The result has
/// zero displacement.
@must_use
public fn stored_surface(slopes: vec4f, details: vec4f) -> OceanSurface {
    return OceanSurface(vec3f(0.0), slopes.xy, vec3f(slopes.zw, details.x));
}
