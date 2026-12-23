//! Sample the same moving wind across a scene so grass, leaves and dust respond to each
//! passing gust together.
//!
//! The average wind carries both large gusts and small swirls called eddies.
//! Gusts speed up or slow down the air along the wind's direction. Eddies move
//! air in all directions. In `wind_velocity`, the eddies neither compress nor
//! expand the air, so dust they carry stays roughly evenly spread.
//!
//! Advance the wind once per frame on the CPU or in a shader. Share the resulting
//! `Wind` across all objects.
//!
//! ```wesl
//! import gale_physics::fields::wind::{Wind, wind_advance, wind_velocity};
//!
//! // Blow along x with a pattern that repeats every 128 m. Gusts span
//! // 128 / 8 = 16 m and smaller eddies span 128 / 64 = 2 m.
//! fn breeze(seed: u32) -> Wind {
//!     return Wind(vec3f(4.0, 0.0, 0.0), 2.0, vec3f(0.0), 1.0, vec3f(128.0), seed, vec3i(8), vec3i(64));
//! }
//!
//! // Save the updated wind and reuse it at every point this frame.
//! fn next_frame(wind: Wind, dt: f32) -> Wind {
//!     return wind_advance(wind, dt);
//! }
//!
//! // Convert wind velocity to acceleration for a stationary leaf.
//! fn push(position: vec3f, wind: Wind) -> vec3f {
//!     let drag_rate = 2.0;
//!     return drag_rate * wind_velocity(position, wind);
//! }
//! ```
//!
//! ### Cost
//!
//! Each call to `wind_velocity` samples both gusts and turbulence. If you
//! split a frame into smaller steps, you can save work by sampling once at
//! each point's starting position. Reuse that air velocity for the rest of
//! the frame, but recalculate drag at each step as the point's velocity changes.
//!
//! Judge the point's motion relative to the moving wind pattern. Reuse the
//! sample if the point crosses only a small fraction of a swirl (an eddy)
//! in one frame.
//! If it travels farther, sample the wind at each step to catch local changes.
//!
//! ### Read the wind from a texture
//!
//! When thousands of grass blades or leaves need the wind, it's usually faster to
//! calculate the pattern once and read it from a 3D texture. The result is an
//! approximation because the sampler blends nearby values.
//!
//! The texture stores a cube of the pattern, called a tile, that repeats along
//! all three axes. Each cell spans one gust or one eddy, depending on which
//! pattern you read. For the `breeze` above, this example uses 8 cells and 64
//! texels (texture samples) per edge. The tile takes 2 MB.
//!
//! Fill the texture once at startup. You can change the mean velocity and both
//! strengths at any time. Refill it only if you change the seed, the number of
//! cells per edge or the texture dimensions.
//!
//! ```wesl
//! import gale_physics::fields::wind::{Wind, wind_tile_texel, wind_tile_uv, wind_velocity_from_tile};
//!
//! const tile_side = 64u;
//! const tile_cells = 8;
//!
//! // Fill a 64 × 64 × 64 texture at startup. Use seed 7 here and in `Wind`.
//! @group(0) @binding(0) var tile_out: texture_storage_3d<rgba16float, write>;
//!
//! @compute @workgroup_size(4, 4, 4)
//! fn bake_wind(@builtin(global_invocation_id) texel: vec3u) {
//!     textureStore(tile_out, texel, wind_tile_texel(texel, tile_side, tile_cells, 7u));
//! }
//!
//! // In later passes, read the same texture with linear filtering.
//! // Set the sampler to repeat on all three axes.
//! @group(0) @binding(1) var tile: texture_3d<f32>;
//! @group(0) @binding(2) var tile_sampler: sampler;
//!
//! // Call `fast_wind` wherever you would call `wind_velocity`.
//! fn fast_wind(position: vec3f, wind: Wind) -> vec3f {
//!     let uv = wind_tile_uv(position, wind, tile_cells);
//!     let gusts = textureSampleLevel(tile, tile_sampler, uv.gusts, 0.0);
//!     let eddies = textureSampleLevel(tile, tile_sampler, uv.eddies, 0.0);
//!     return wind_velocity_from_tile(wind, gusts, eddies);
//! }
//! ```
//!
//! - On every axis, make both `gust_cells` and `turbulence_cells` multiples of
//!   `tile_cells`. Otherwise the wind jumps when `drift` wraps back to the start of
//!   the period. To keep gusts the same width, increase the period and the counts
//!   by the same factor.
//! - Whatever the period, the pattern repeats after one tile. Here that means
//!   every 8 gusts or every 8 eddies. If you notice repeats, use more
//!   cells per edge and increase the number of texels too.
//! - Use one sampling method throughout the scene so objects feel the same wind.
//!   The tile and `wind_velocity` give different patterns unless both counts equal
//!   `tile_cells` on every axis.
//! - Particles may bunch up slightly. Blending nearby samples can make the air in
//!   a swirl compress or expand a little.
//! - If you need to measure how quickly velocity changes over distance, for example
//!   to find how fast the air spins, use `wind_velocity` throughout the scene.
//!   Don't estimate these slopes from nearby texture samples. Slopes change abruptly
//!   between texels, and devices differ in how they round the blend weights.
//!
//! Blending smooths out small swirls. More texels per cell preserve more detail
//! at the cost of memory. The table compares blending alone with the exact pattern
//! for the same tile. It uses root mean square (RMS) values, which give more weight
//! to larger differences. Eddy errors and speed loss are percentages of the exact
//! RMS eddy speed. Gust errors are percentages of `gust_strength`.
//!
//! | Texels per cell | Eddy error | Eddy speed lost | Gust error | Size at 8 cells per edge |
//! |---|---|---|---|---|
//! | 4 | 18% | 13% | 5% | 0.3 MB |
//! | 8 | 5% | 4% | 1.3% | 2 MB |
//! | 16 | 1.2% | 1% | 0.3% | 17 MB |
//!
//! ### Units
//!
//! Use seconds for time and one length unit for positions, distances and velocities.
//!
//! ### Accuracy
//!
//! Large coordinates and very fine patterns lose detail. For smooth motion, follow
//! these guidelines on each axis.
//!
//! - Use at most 4096 gusts or eddies per period.
//! - Stay within 10,000 gust widths and 10,000 eddy widths of the origin.
//! - Move the pattern by at most 10 periods per step.
//! - Aim for at least 0.00001 periods of movement per step when the wind is moving.
//!   Much smaller changes can round away and freeze the pattern. Advance slow winds
//!   less often with a longer `dt`.

import nibe_gpu::math::float::periodic::{wrap_to_period_centred_vec3f, wrap_to_period_vec3f};
import nibe_gpu::noise::curl::curl_noise_periodic_3d;
import nibe_gpu::noise::gradient::gradient_noise_periodic_3d;
import nibe_gpu::sampling::texel::{repeat_uv_3d, texel_centre_uv_3d};

/// Settings and current position of the wind pattern. A `Wind` occupies 80 bytes in a
/// uniform or storage buffer.
public struct Wind {
    /// Average wind velocity in length units per second. This also carries the pattern.
    velocity: vec3f,
    /// Typical change in speed during a strong gust, in length units per second. Must
    /// be nonnegative. Few gusts exceed this change and none exceeds 1.8 times it. With
    /// only one or two gusts per period, even the strongest can be much weaker
    /// depending on the seed. Gusts also weaken when the mean speed drops below this
    /// setting.
    gust_strength: f32,
    /// Displacement of the pattern in length units, wrapped at `period`. Start at zero
    /// and update with `wind_advance`.
    drift: vec3f,
    /// Approximate root mean square speed of the swirls in length units per second.
    /// Must be nonnegative. With few eddies per period the seed has more influence and
    /// speeds can be much lower.
    turbulence_strength: f32,
    /// Repeat distance in length units along each axis. Each component must be
    /// positive.
    period: vec3f,
    /// Selects the pattern. Change the seed for an unrelated wind.
    seed: u32,
    /// Number of gusts per period on each axis. Use at least 1 per axis. Increase the
    /// count to reduce each gust's width.
    gust_cells: vec3i,
    /// Number of eddies per period on each axis. Use at least 1 per axis. Increase the
    /// count to reduce each eddy's width.
    turbulence_cells: vec3i,
}

/// Returns the wind after carrying the pattern at the mean velocity for `dt` seconds. A
/// zero mean velocity leaves the pattern stationary.
///
/// `drift` wraps at each repeat distance so it stays small even after hours of motion.
/// You can change `velocity` or either strength at any time without jumping to a
/// different part of the pattern.
@must_use
public fn wind_advance(wind: Wind, dt: f32) -> Wind {
    // Remove whole periods first so a large movement doesn't round away a small drift.
    // Keep negative remainders negative. Adding almost a full period for each tiny
    // backwards step would lose precision every time.
    let remainder = wrap_to_period_centred_vec3f(wind.velocity * dt, wind.period);
    var next = wind;
    next.drift = wrap_to_period_vec3f(wind.drift + remainder, wind.period);
    return next;
}

/// Returns air velocity at `position` in length units per second. Pass it to a particle
/// step as `medium_velocity`. For an object at rest, multiply by its drag rate to get
/// acceleration from wind.
///
/// Gusts act along the mean wind. Below `gust_strength` their amplitude falls in
/// proportion to the mean speed. With no mean wind, only turbulence remains.
@must_use
public fn wind_velocity(position: vec3f, wind: Wind) -> vec3f {
    let travelling = position - wind.drift;
    let gust = gradient_noise_periodic_3d(travelling / gust_size(wind), wind.gust_cells, wind.seed);
    let eddies = curl_noise_periodic_3d(travelling / eddy_size(wind), wind.turbulence_cells, wind.seed);
    return combine(wind, gust, eddies);
}

/// Two locations in the same wind tile for one point in the scene. Each coordinate
/// component is at least 0 and less than 1. Read both locations with
/// `textureSampleLevel` at level 0, using linear filtering and repeat on all three axes.
public struct WindTileUv {
    /// Sample here for the gust value in the fourth component.
    gusts: vec3f,
    /// Sample here for the eddy velocity in the first three components.
    eddies: vec3f,
}

/// Returns the value to store at `texel` in a wind tile. The first three components
/// hold the eddy velocity and the fourth holds the gust value. Neither includes the
/// strength setting, so you can adjust both strengths without refilling the tile.
///
/// Use a cube of `rgba16float` texels. Values can be negative and eddy components
/// can exceed 1. Formats limited to 0 to 1 or −1 to 1 would clip the pattern.
///
/// - Set `side` to the number of texels along each edge. Each component of `texel`
///   must be less than `side`.
/// - Set `cells` to the number of gusts or eddies along each edge, from 1 to 4096.
///   Aim for at least 8 texels per cell for smooth wind.
/// - Choose the pattern with `seed`, as you would for `Wind`.
@must_use
public fn wind_tile_texel(texel: vec3u, side: u32, cells: i32, seed: u32) -> vec4f {
    let place = texel_centre_uv_3d(texel, vec3u(side)) * f32(cells);
    let eddies = curl_noise_periodic_3d(place, vec3i(cells), seed);
    let gust = gradient_noise_periodic_3d(place, vec3i(cells), seed);
    return vec4f(eddies, gust);
}

/// Returns the gust and eddy texture coordinates for world position `position`.
/// Use the same `cells` count you passed to `wind_tile_texel`.
///
/// On each axis, both `wind.gust_cells` and `wind.turbulence_cells` must be multiples
/// of `cells` to avoid a jump when `drift` wraps. Keep `position` within the distances
/// given under Accuracy in the module guide.
@must_use
public fn wind_tile_uv(position: vec3f, wind: Wind, cells: i32) -> WindTileUv {
    let travelling = position - wind.drift;
    return WindTileUv(
        repeat_uv_3d(travelling / (gust_size(wind) * f32(cells))),
        repeat_uv_3d(travelling / (eddy_size(wind) * f32(cells))),
    );
}

/// Returns air velocity in length units per second. Use the same `wind` you passed
/// to `wind_tile_uv`. Pass the two texture samples in order, first the one at
/// `WindTileUv.gusts`, then the one at `WindTileUv.eddies`.
///
/// Gusts and eddies affect the wind as in `wind_velocity`. The seed used to fill
/// the tile determines the pattern, so changing `wind.seed` here has no effect.
@must_use
public fn wind_velocity_from_tile(wind: Wind, gusts: vec4f, eddies: vec4f) -> vec3f {
    return combine(wind, gusts.w, eddies.xyz);
}

// Divide each repeat distance by the gust count to get the width in length units.
fn gust_size(wind: Wind) -> vec3f {
    return wind.period / vec3f(wind.gust_cells);
}

// Divide each repeat distance by the eddy count to get the width in length units.
fn eddy_size(wind: Wind) -> vec3f {
    return wind.period / vec3f(wind.turbulence_cells);
}

// Scale the gust and eddy samples by their strengths and add them to the mean wind.
fn combine(wind: Wind, gust: f32, eddies: vec3f) -> vec3f {
    // The raw gust signal has a root mean square of about 0.19. Its magnitude
    // rarely exceeds 0.5, so doubling it puts strong gusts near `gust_strength`.
    // Below that mean speed, fade gusts with the wind so they change smoothly
    // as it stops or turns.
    let speed = max(length(wind.velocity), wind.gust_strength);
    let gust_velocity = wind.velocity * (2.0 * gust * wind.gust_strength / max(speed, 1e-30));

    // When an eddy stretches along an axis, scale its velocity along that axis
    // by the same factor. This avoids adding compression or expansion. Divide by
    // the root mean square width and the typical curl speed of 1.2 to keep the
    // overall strength close to the requested value.
    let size = eddy_size(wind);
    let shape = size / max(size.x, max(size.y, size.z));
    let stretch = shape / sqrt(dot(shape, shape) / 3.0);
    let turbulence = stretch * eddies / 1.2;

    return wind.velocity + gust_velocity + turbulence * wind.turbulence_strength;
}
