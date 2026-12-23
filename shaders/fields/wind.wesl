//! Sample the same moving wind across a scene so grass, leaves and dust respond to each
//! passing gust together.
//!
//! Large gusts strengthen or weaken the wind along its mean direction. Smaller swirls
//! of turbulence move air in all directions. `wind_velocity` gives swirls that never
//! concentrate particles into clumps. The mean wind carries both patterns along.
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
//! For thousands of blades of grass or leaves, read the pattern from a 3D texture
//! instead of calculating it at every point. This is usually faster, but less exact.
//! Fill the texture once at startup. You can change the wind's velocity and both
//! strengths at any time. Fill the texture again only to change `seed`.
//!
//! The texture holds a cube of the pattern, called a tile, that repeats in every
//! direction. This tile is 8 gusts or eddies wide, with 64 texels (texture cells) on
//! each side. It takes 2 MB and suits the `breeze` above.
//!
//! ```wesl
//! import gale_physics::fields::wind::{Wind, wind_tile_texel, wind_tile_uv, wind_velocity_from_tile};
//!
//! const tile_side = 64u;
//! const tile_cells = 8;
//!
//! // Pass 1, once at startup: fill a 64 x 64 x 64 texture. Pass the same seed as in `Wind`.
//! @group(0) @binding(0) var tile_out: texture_storage_3d<rgba16float, write>;
//!
//! @compute @workgroup_size(4, 4, 4)
//! fn bake_wind(@builtin(global_invocation_id) texel: vec3u) {
//!     textureStore(tile_out, texel, wind_tile_texel(texel, tile_side, tile_cells, 7u));
//! }
//!
//! // Every later pass: use a sampler with linear filtering that repeats on all three axes.
//! @group(0) @binding(1) var tile: texture_3d<f32>;
//! @group(0) @binding(2) var tile_sampler: sampler;
//!
//! // Use this in place of `wind_velocity`.
//! fn fast_wind(position: vec3f, wind: Wind) -> vec3f {
//!     let uv = wind_tile_uv(position, wind, tile_cells);
//!     let gusts = textureSampleLevel(tile, tile_sampler, uv.gusts, 0.0);
//!     let eddies = textureSampleLevel(tile, tile_sampler, uv.eddies, 0.0);
//!     return wind_velocity_from_tile(wind, gusts, eddies);
//! }
//! ```
//!
//! - Make every component of `gust_cells` and `turbulence_cells` a multiple of the tile's
//!   cells. Otherwise the wind jumps each time `drift` wraps. To reach a multiple without
//!   resizing the gusts, increase the period and the counts together.
//! - The same gusts and eddies return after one tile, here every 8 gusts or 8 eddies,
//!   however long the period is. If you notice the repeats, use a wider tile and more
//!   texels.
//! - Read the wind the same way for everything in a scene. The texture and
//!   `wind_velocity` give different patterns unless both counts equal the tile's cells.
//! - Expect particles to bunch up slightly. Blended swirls only roughly keep the air
//!   evenly spread.
//! - Don't estimate slopes, such as the spin of the air, by comparing nearby readings.
//!   Slopes change in steps from texel to texel, and samplers also round the blend by an
//!   amount that depends on the device. If you need slopes, use `wind_velocity` for the
//!   whole scene.
//!
//! Blending between texels smooths the swirls. This table shows the error from blending
//! alone, compared with the exact pattern of the same tile. Errors are root mean square
//! values, as a share of the root mean square eddy speed and of `gust_strength`.
//!
//! | Texels per cell | Error in eddies | Loss of eddy speed | Error in gusts | Size with 8 cells |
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

/// Where to read a wind tile for one point. Pass each to `textureSampleLevel` with a
/// sampler that filters linearly and repeats on all three axes. Every component is at
/// least 0 and less than 1.
public struct WindTileUv {
    /// Texture coordinate of the gusts.
    gusts: vec3f,
    /// Texture coordinate of the smaller eddies.
    eddies: vec3f,
}

/// Returns the value to store at `texel` when filling a wind tile. The first three
/// components hold the eddies and the last holds the gusts, before either strength is
/// applied.
///
/// Use a cube of `rgba16float` texels. Values can be negative and eddies can exceed 1, so
/// formats that only hold 0 to 1 or -1 to 1 cut them off.
///
/// `side` is the number of texels along each edge. Every component of `texel` must be
/// less than `side`. `cells` is the number of gusts or eddies along each edge, from 1 to
/// 4096. Use at least 8 texels per cell for smooth wind. `seed` selects the pattern, as
/// in `Wind`.
@must_use
public fn wind_tile_texel(texel: vec3u, side: u32, cells: i32, seed: u32) -> vec4f {
    let place = texel_centre_uv_3d(texel, vec3u(side)) * f32(cells);
    let eddies = curl_noise_periodic_3d(place, vec3i(cells), seed);
    let gust = gradient_noise_periodic_3d(place, vec3i(cells), seed);
    return vec4f(eddies, gust);
}

/// Returns where to read a wind tile for the air at `position`. Pass the same `cells` as
/// in `wind_tile_texel`.
///
/// Every component of `wind.gust_cells` and `wind.turbulence_cells` must be a multiple of
/// `cells` for the wind to stay smooth when `drift` wraps. Keep `position` within the
/// distances listed under Accuracy in the module documentation.
@must_use
public fn wind_tile_uv(position: vec3f, wind: Wind, cells: i32) -> WindTileUv {
    let travelling = position - wind.drift;
    return WindTileUv(
        repeat_uv_3d(travelling / (gust_size(wind) * f32(cells))),
        repeat_uv_3d(travelling / (eddy_size(wind) * f32(cells))),
    );
}

/// Returns air velocity in length units per second from two reads of a wind tile. Pass
/// the texture's values at `WindTileUv.gusts` and `WindTileUv.eddies`, in that order. Use
/// the same `wind` as in `wind_tile_uv`.
///
/// The result follows the same rules as `wind_velocity`. `wind.seed` has no effect here.
@must_use
public fn wind_velocity_from_tile(wind: Wind, gusts: vec4f, eddies: vec4f) -> vec3f {
    return combine(wind, gusts.w, eddies.xyz);
}

// Returns the width of one gust on each axis, in length units.
fn gust_size(wind: Wind) -> vec3f {
    return wind.period / vec3f(wind.gust_cells);
}

// Returns the width of one eddy on each axis, in length units.
fn eddy_size(wind: Wind) -> vec3f {
    return wind.period / vec3f(wind.turbulence_cells);
}

// Adds unscaled gust noise and curl noise to the mean wind at the requested strengths.
fn combine(wind: Wind, gust: f32, eddies: vec3f) -> vec3f {
    // Fade gusts as the mean wind slows below the gust strength so they change smoothly
    // when the wind stops or turns. The raw noise has a root mean square of about 0.19
    // and rarely exceeds 0.5 in magnitude. Double it to set the gust scale.
    let speed = max(length(wind.velocity), wind.gust_strength);
    let gust_velocity = wind.velocity * (2.0 * gust * wind.gust_strength / max(speed, 1e-30));

    // Scale each curl component by its cell width so that stretching the eddies adds no
    // divergence. Normalize by the root mean square width and the typical curl speed of
    // 1.2 to preserve the requested strength.
    let size = eddy_size(wind);
    let shape = size / max(size.x, max(size.y, size.z));
    let stretch = shape / sqrt(dot(shape, shape) / 3.0);
    let turbulence = stretch * eddies / 1.2;

    return wind.velocity + gust_velocity + turbulence * wind.turbulence_strength;
}
