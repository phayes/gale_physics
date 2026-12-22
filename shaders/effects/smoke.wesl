//! Draw thin trails of smoke that widen, stretch and fade as the wind carries them away.
//!
//! A trail is a chain of puffs, released one after another where the smoke rises. Move the centre of
//! each puff with the air and draw it as a soft oval that faces the camera. Neighbouring puffs
//! overlap and merge into one trail.
//!
//! Every puff carries the same amount of smoke for as long as it exists. A trail that the wind
//! stretches gets thinner, and one that hangs in still air stays thick.
//!
//! ```wesl
//! import gale_physics::effects::smoke::{smoke_length, smoke_optical_depth, smoke_width};
//! import gale_physics::fields::plume::{Plume, plume_velocity};
//! import gale_physics::fields::wind::{Wind, wind_velocity};
//! import nibe_gpu::light::medium::beer_lambert;
//!
//! // Carry a puff on the wind and on the hot air above a fire. Smoke has no weight of its own, so
//! // it moves exactly with the air.
//! fn drift(puff: vec3f, fire: vec3f, plume: Plume, wind: Wind, dt: f32) -> vec3f {
//!     return puff + (wind_velocity(puff, wind) + plume_velocity(puff - fire, plume)) * dt;
//! }
//!
//! // Returns the opacity of a puff at `offset` metres from its centre, measured along the trail and
//! // across it. `gap` is the distance to the next puff as the camera sees it, without the part that
//! // points towards or away from the camera.
//! fn opacity(age: f32, gap: f32, offset: vec2f) -> f32 {
//!     let width = smoke_width(0.05, 0.01, age);
//!     let size = vec2f(smoke_length(width, gap), width);
//!     return beer_lambert(smoke_optical_depth(0.02, size, offset)).opacity;
//! }
//! ```
//!
//! Draw every puff out to about twice its size in both directions, and blend it with
//! `src * opacity + dst * (1 - opacity)`. The order of the puffs doesn't matter if they all have the
//! same colour.
//!
//! ### Trails
//!
//! Release puffs at fixed intervals and reuse the oldest one for each new release. Fade out `amount`
//! over the last seconds before a puff is reused, so the end of the trail doesn't pop out of view.
//!
//! To keep smoke out of an object, pass the centre of each puff to
//! `gale_physics::collision::contact::contact_project_3d` with a friction of zero. The smoke then
//! slides along the surface.
//!
//! This suits candles, chimneys and campfires. It doesn't show thick smoke that billows.

/// Returns the size of a puff across the trail, in metres, `age` seconds after its release. It is the
/// distance from the centre at which the smoke is 37% as dense as at the centre.
///
/// `start_width` is the size at release. `spread` is how fast the smoke mixes with the air, in square
/// metres per second. Use about 0.002 for a candle in a still room and 0.005 to 0.05 outdoors. All
/// three must be from 0 to 10,000. With a `start_width` of 0, a new puff has no size yet and can't be
/// drawn.
@must_use
public fn smoke_width(start_width: f32, spread: f32, age: f32) -> f32 {
    // Diffusion makes the square of the width grow evenly with time.
    return sqrt(start_width * start_width + 4.0 * spread * age);
}

/// Returns the size of a puff along the trail, in metres. Puffs of this size that are `gap` metres
/// apart merge into a smooth trail. Where equal puffs follow each other in a straight line, the smoke
/// stays within 4% of an even trail, even if you draw each puff only out to twice its size. It thins
/// out towards the two ends of the trail.
///
/// `width` is the result of `smoke_width`. Both must be from 0 to 50,000.
@must_use
public fn smoke_length(width: f32, gap: f32) -> f32 {
    return length(vec2f(width, 0.7 * gap));
}

/// Returns the optical depth of a puff as the camera sees it, `offset` metres from its centre. Pass
/// it to `nibe_gpu::light::medium::beer_lambert` to get the opacity.
///
/// `amount` is the smoke in the puff, given as the area in square metres that it could darken if
/// spread out thinly. It must be nonnegative. A campfire that releases 13 puffs of 0.03 m² a second
/// gives a clearly visible trail.
///
/// `size` is the size of the puff along the trail and across it, from `smoke_length` and
/// `smoke_width`. Both must be from 0.0001 to 100,000. Measure `offset` along the same two directions,
/// up to 100,000 metres.
@must_use
public fn smoke_optical_depth(amount: f32, size: vec2f, offset: vec2f) -> f32 {
    // Spread the amount in a bell shape. The area under exp(-x^2 - y^2) is pi.
    let share = offset / size;
    return amount * exp(-dot(share, share)) / (3.1415927 * size.x * size.y);
}
