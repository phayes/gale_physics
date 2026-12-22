//! Draw thin trails of smoke that widen, stretch and fade as the wind carries them away.
//!
//! Release puffs one at a time at the source. Move each puff's centre with the air and
//! draw it as a soft oval facing the camera. Neighbouring puffs overlap to form a trail.
//!
//! Keep `amount` fixed as a puff spreads. The same smoke then covers more area and looks
//! thinner. A trail that hangs in still air stays thicker than one stretched by the wind.
//!
//! ```wesl
//! import gale_physics::effects::smoke::{smoke_length, smoke_optical_depth, smoke_width};
//! import gale_physics::fields::plume::{Plume, plume_velocity};
//! import gale_physics::fields::wind::{Wind, wind_velocity};
//! import nibe_gpu::light::medium::beer_lambert;
//!
//! // Move the puff at the local air velocity, including the rising air above the fire.
//! fn drift(puff: vec3f, fire: vec3f, plume: Plume, wind: Wind, dt: f32) -> vec3f {
//!     return puff + (wind_velocity(puff, wind) + plume_velocity(puff - fire, plume)) * dt;
//! }
//!
//! // Measure `offset` from the puff's centre in metres along and across the visible trail.
//! // For `gap`, ignore any separation between puff centres along the viewing direction.
//! fn opacity(age: f32, gap: f32, offset: vec2f) -> f32 {
//!     let width = smoke_width(0.05, 0.01, age);
//!     let size = vec2f(smoke_length(width, gap), width);
//!     return beer_lambert(smoke_optical_depth(0.02, size, offset)).opacity;
//! }
//! ```
//!
//! From the centre, draw out to twice the length along the trail and twice the width across
//! it on each side. Blend with `src * opacity + dst * (1 - opacity)`. If all puffs have the
//! same colour, draw them in any order.
//!
//! ### Trails
//!
//! Release puffs at fixed intervals and reuse the oldest one each time. Fade `amount` to zero
//! over the last few seconds of each puff's life so the trail ends gradually.
//!
//! To keep smoke out of an object, pass the centre of each puff to
//! `gale_physics::collision::contact::contact_project_3d` with a friction of zero. The smoke then
//! slides along the surface.
//!
//! This suits candles, chimneys and campfires. It doesn't show thick smoke that billows.

/// Returns the puff's width in metres `age` seconds after release. Measure from the centre
/// across the trail to where the smoke is about 37% as dense as at the centre.
///
/// Give `start_width` in metres. `spread` controls how fast smoke mixes with air, in square
/// metres per second. Try 0.002 for a candle in a still room and 0.005 to 0.05 outdoors.
///
/// All three inputs must be from 0 to 10,000. A puff with zero starting width is too small
/// to draw at release. Wait until its width reaches 0.0001 m before using `smoke_optical_depth`.
@must_use
public fn smoke_width(start_width: f32, spread: f32, age: f32) -> f32 {
    // Diffusion makes the square of the width grow evenly with time.
    return sqrt(start_width * start_width + 4.0 * spread * age);
}

/// Returns the puff length in metres that lets neighbouring puffs overlap smoothly.
/// Pass the result of `smoke_width` as `width`. For `gap`, measure the distance between puff
/// centres in metres perpendicular to the viewing direction. Both inputs must be from 0 to 50,000.
///
/// For identical puffs evenly spaced in a straight line, the optical depth along the centre
/// stays within 4% of a uniform trail, even if you draw each puff only out to twice its size.
/// The trail thins near both ends.
@must_use
public fn smoke_length(width: f32, gap: f32) -> f32 {
    return length(vec2f(width, 0.7 * gap));
}

/// Returns the optical depth of a puff at `offset` from its centre. Higher values block more
/// light. Pass the result to `nibe_gpu::light::medium::beer_lambert` to get opacity.
///
/// `amount` is the smoke in the puff, given as the area in square metres that it could darken if
/// spread out thinly. It must be nonnegative. A campfire that releases 13 puffs of 0.03 m² a second
/// gives a clearly visible trail.
///
/// Set `size.x` to `smoke_length` and `size.y` to `smoke_width`. Each must be from 0.0001 to
/// 100,000 metres. Measure `offset.x` along the trail and `offset.y` across it, in metres,
/// up to 100,000 in either direction.
@must_use
public fn smoke_optical_depth(amount: f32, size: vec2f, offset: vec2f) -> f32 {
    // Spread the amount in a bell shape. The area under exp(-x^2 - y^2) is pi.
    let share = offset / size;
    return amount * exp(-dot(share, share)) / (3.1415927 * size.x * size.y);
}
