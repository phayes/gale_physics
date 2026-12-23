//! Sample the same moving wind across a scene so grass, leaves and dust respond to each
//! passing gust together.
//!
//! Large gusts strengthen or weaken the wind along its mean direction. Smaller swirls
//! of turbulence move air in all directions without concentrating particles into
//! clumps. The mean wind carries both patterns along.
//!
//! Advance the wind once per frame on the CPU or in a shader. Share the resulting
//! `Wind` across all objects.
//!
//! ```wesl
//! import gale_physics::fields::wind::{Wind, wind_advance, wind_velocity};
//!
//! // Blow along x with a pattern that repeats every 64 m. Gusts span
//! // 64 / 4 = 16 m and smaller eddies span 64 / 32 = 2 m.
//! fn breeze(seed: u32) -> Wind {
//!     return Wind(vec3f(4.0, 0.0, 0.0), 2.0, vec3f(0.0), 1.0, vec3f(64.0), seed, vec3i(4), vec3i(32));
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

    // The raw noise has a root mean square of about 0.19 and rarely exceeds 0.5 in
    // magnitude. Double it to set the gust scale.
    let gust_size = wind.period / vec3f(wind.gust_cells);
    let gust = 2.0 * gradient_noise_periodic_3d(travelling / gust_size, wind.gust_cells, wind.seed);

    // Fade gusts as the mean wind slows below the gust strength so they change smoothly
    // when the wind stops or turns.
    let speed = max(length(wind.velocity), wind.gust_strength);
    let gust_velocity = wind.velocity * (gust * wind.gust_strength / max(speed, 1e-30));

    // Scale each curl component by its cell width to keep stretched eddies free of
    // divergence. Normalize by the root mean square width and the typical curl speed of
    // 1.2 to preserve the requested strength.
    let eddy_size = wind.period / vec3f(wind.turbulence_cells);
    let shape = eddy_size / max(eddy_size.x, max(eddy_size.y, eddy_size.z));
    let stretch = shape / sqrt(dot(shape, shape) / 3.0);
    let eddies = curl_noise_periodic_3d(travelling / eddy_size, wind.turbulence_cells, wind.seed);
    let turbulence = stretch * eddies / 1.2;

    return wind.velocity + gust_velocity + turbulence * wind.turbulence_strength;
}
