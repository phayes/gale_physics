//! Draw the flames of candles, torches and campfires that flicker, lean with the wind and part
//! around objects.
//!
//! A flame is a cloud of glowing gas. `flame_sample` returns how hot and how dense it is at one
//! point. To draw it, step along each view ray through the box from `flame_bounds` and add up the
//! light. Keep one `FlameState` for each flame and update it once per step.
//!
//! Measure lengths in metres and time in seconds. The y axis points up.
//!
//! ```wesl
//! import gale_physics::effects::ember::{blackbody_brightness, blackbody_colour};
//! import gale_physics::effects::flame::{Flame, FlameState, flame_bounds, flame_sample};
//! import nibe_gpu::geom::box::box_ray_interval_3d;
//! import nibe_gpu::light::medium::beer_lambert;
//!
//! // Returns the light a flame at `base` adds to a view ray, and the share of the background that
//! // still shows through. `direction` has length 1 and `hit` is the distance to the first solid
//! // object.
//! fn draw_flame(eye: vec3f, direction: vec3f, hit: f32, base: vec3f, flame: Flame, state: FlameState) -> vec4f {
//!     const steps = 32u;
//!     let origin = eye - base;
//!     let span = box_ray_interval_3d(flame_bounds(flame, state), origin, direction, 0.0, hit);
//!     let step = max(span.y - span.x, 0.0) / f32(steps);
//!     var light = vec3f(0.0);
//!     var clear = 1.0;
//!     for (var i = 0u; i < steps && step > 0.0; i++) {
//!         let gas = flame_sample(origin + (span.x + (f32(i) + 0.5) * step) * direction, flame, state);
//!         let weights = beer_lambert(4.0 * gas.density * step);
//!         let glow = blackbody_colour(gas.temperature) * blackbody_brightness(gas.temperature, 1700.0);
//!         light += clear * weights.opacity * glow;
//!         clear *= weights.transmittance;
//!     }
//!     return vec4f(light, clear);
//! }
//! ```
//!
//! ### Wind
//!
//! Pass the air velocity at the flame to `flame_step`. Gusts tilt the flame and it swings back when
//! they pass. As it leans, it gets lower, thinner and more ragged.
//!
//! ### Objects
//!
//! Flames flow around objects but don't push them. Call `flame_part` for each sample, so the flame
//! never shows inside the object and bulges out beside it. Add `flame_push` to the air velocity, so
//! a moving object drags the flame along. Use the surface of the moving object alone. The ground
//! beneath the fire would otherwise count as the nearest object.
//!
//! ```wesl
//! import gale_physics::collision::surface::SurfaceSample_3d;
//! import gale_physics::effects::flame::{Flame, FlameGas, FlameState, flame_part, flame_sample};
//!
//! // Samples a flame at `base` that parts within 30 cm of an object. `surface` is the object's
//! // surface as seen from `point`.
//! fn sample_around(point: vec3f, base: vec3f, surface: SurfaceSample_3d, flame: Flame, state: FlameState) -> FlameGas {
//!     let parted = flame_part(point, surface, 0.3);
//!     var gas = flame_sample(parted.point - base, flame, state);
//!     gas.density *= parted.share;
//!     return gas;
//! }
//! ```
//!
//! ### Limits
//!
//! The motion is made from noise and not simulated. The noise repeats after 100 times
//! `height / rise_speed` seconds, about 40 seconds for flames 1 m high. The flicker has its own
//! rhythm, so the picture as a whole hardly ever repeats. Flames taller than about 2 m billow and
//! roll in ways this doesn't show.
//!
//! Keep the size and rise speed of a flame between 0.001 and 10,000, and wind and distances below
//! 10,000.

import gale_physics::collision::surface::SurfaceSample_3d;
import nibe_gpu::animation::spring::{SpringState_vec2f, damped_spring_vec2f};
import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::math::consts::tau;
import nibe_gpu::math::float::periodic::wrap_to_period_f32;
import nibe_gpu::noise::gradient::gradient_noise_periodic_3d;

/// The size and speed of a flame.
public struct Flame {
    /// Radius of the burning area, in metres. Must be positive.
    radius: f32,
    /// Typical height of the flames in still air, in metres. Must be positive. Single tongues reach
    /// up to 1.6 times as high.
    height: f32,
    /// Average speed at which the hot gas rises, in metres per second. Must be positive. Use about
    /// 2.6 times the square root of `height`.
    rise_speed: f32,
    /// Temperature of the hottest gas in kelvin. About 2000 K gives a pale yellow core with orange
    /// edges.
    temperature: f32,
    /// Selects the pattern. Give neighbouring flames different seeds.
    seed: u32,
}

/// The motion of one flame. Start with zeros for an upright flame.
public struct FlameState {
    /// Sideways distance (x, z) that the flame covers for each unit of height, and how fast that
    /// changes.
    lean: SpringState_vec2f,
    /// Time since the pattern last repeated, in units of `height / rise_speed`.
    time: f32,
    /// Place in the current flicker, from 0 up to 1.
    phase: f32,
}

/// The gas at one point of a flame.
public struct FlameGas {
    /// Temperature in kelvin. Only meaningful where the density is above 0.
    temperature: f32,
    /// Share of the densest gas, from 0 to 1. Multiply it by an extinction per metre to draw it.
    /// About 4 per metre suits a campfire.
    density: f32,
}

/// Where to sample a flame that parts around an object.
public struct FlamePart {
    /// The point to sample instead of the original.
    point: vec3f,
    /// Factor for the density, from 0 inside the object to 1 away from it.
    share: f32,
}

/// A flame as a light source.
public struct FlameLight {
    /// Centre of the light relative to the centre of the flame's base, in metres. It sways with the
    /// flame, so shadows dance.
    centre: vec3f,
    /// Radius of a ball about as wide as the bright part of the flame, in metres. Use it for soft
    /// shadows.
    radius: f32,
    /// Flickering brightness, about 1 on average. Multiply it by the brightness you want.
    strength: f32,
}

// Number of times the gas crosses the height of the flame before the pattern repeats. All the
// counts of noise cells below are whole numbers for this period.
const pattern_period = 100.0;
// Sideways repeat distance of the noise in cells, far beyond the edge of any flame.
const sideways_period = 4096;
// Steepest lean that the wind can hold, as sideways distance per height (about 63 degrees).
const steepest_wind_lean = 2.0;
// Steepest lean while the flame swings.
const steepest_lean = 2.5;
// Greatest distance from the leaning axis in radii, and from the base in heights.
const widest = 2.4;
const highest = 1.6;

/// Returns the state after `dt` seconds in air that moves at `air_velocity` metres per second. `dt`
/// must be 0, or from a millionth to 1,000 times `height / rise_speed`.
///
/// Sample the wind about halfway up the flame, without the hot air of the fire itself. In steady
/// wind the flame settles where it leans sideways by the wind speed divided by
/// `flame.rise_speed`, but at most by 2 (about 63 degrees). Only the horizontal part of the
/// velocity counts.
///
/// Wide flames flicker more slowly. One 10 cm across flickers about 5 times a second and one 1 m
/// across about 1.5 times.
@must_use
public fn flame_step(state: FlameState, flame: Flame, air_velocity: vec3f, dt: f32) -> FlameState {
    // Lean like a damped spring that takes about one crossing time to respond.
    let crossings_per_second = flame.rise_speed / flame.height;
    let slope = air_velocity.xz / flame.rise_speed;
    let goal = slope * min(1.0, steepest_wind_lean / max(length(slope), 1e-6));
    let lean = damped_spring_vec2f(state.lean.position, state.lean.velocity, goal, 2.6 * crossings_per_second, 0.45, dt);

    let time = wrap_to_period_f32(state.time + crossings_per_second * dt, pattern_period);

    // Drop whole flickers first, so that a long step doesn't round away the phase.
    let flicker = fract(flicker_rate(flame) * dt);
    return FlameState(lean, time, wrap_to_period_f32(state.phase + flicker, 1.0));
}

/// Returns the gas at a point. Set `offset` to the point minus the centre of the flame's base.
///
/// The density is 0 below the base and outside `flame_bounds`.
@must_use
public fn flame_sample(offset: vec3f, flame: Flame, state: FlameState) -> FlameGas {
    // Slide level slices sideways, so the base stays flat. Measure height along the leaning flame,
    // which keeps its length and so gets lower.
    let lean = limited_lean(state);
    let along = offset.y * sqrt(1.0 + dot(lean, lean)) / flame.height;
    let axis = lean * (offset.y * axis_bend(along));
    var place = (offset.xz - axis) / flame.radius;
    if along <= 0.0 || along >= highest || length(place) >= widest {
        return FlameGas(0.0, 0.0);
    }

    // Write patterns in the time the gas took to rise this far.
    let age = rise_time(along);
    let rising = age - state.time;
    let grow = min(along, 1.0);
    let ragged = min(length(lean) / steepest_wind_lean, 1.0);

    // Swing the flame from side to side, further towards the tip.
    place += swing(place, rising, flame.seed) * (1.07 + 0.54 * ragged) * grow;

    // Split the flame into tongues, each with its own slowly changing height. A bulge travels up
    // with every flicker.
    let away = length(place);
    let tongue = layer(vec3f(place * 1.65, rising).xzy, vec3f(0.0), 0.4, flame.seed + 2u);
    let puff = 1.0 + 0.15 * sin(tau * (state.phase - flicker_rate(flame) * flame.height / flame.rise_speed * age));
    let up = along / (puff * clamp(0.78 - 0.5 * away * away + 0.75 * tongue, 0.12, 1.25));

    // Narrow the flame towards the top, where it draws in the air around it.
    let edge = away / (1.05 - 0.55 * grow);
    if up >= 1.5 || edge >= 1.4 {
        return FlameGas(0.0, 0.0);
    }

    // Tear the edges with finer noise, more towards the tips and in wind.
    let coarse = layer(vec3f(place * 2.55, rising).xzy, vec3f(0.0), 1.7, flame.seed + 3u);
    let fine = layer(vec3f(place * 5.6, rising).xzy, vec3f(0.0), 3.4, flame.seed + 4u);
    let rough = (0.12 + 0.45 * min(up, 1.0) + 0.2 * ragged) * (coarse + 0.5 * fine);
    var body = min(1.0 - edge * edge, 1.15 * (1.0 - up)) + rough;

    // Fade in just above the base and out at the limits, so the edges stay soft.
    body *= clamp(along / 0.05, 0.0, 1.0) * clamp((highest - along) / 0.2, 0.0, 1.0);
    body *= clamp((1.4 - edge) / 0.2, 0.0, 1.0) * clamp((1.5 - up) / 0.2, 0.0, 1.0);
    body = clamp(body, 0.0, 1.0);

    let temperature = flame.temperature * (0.57 + 0.43 * pow(body, 0.8) - 0.06 * grow);
    return FlameGas(temperature, pow(min(2.2 * body, 1.0), 1.3));
}

/// Returns a box that contains the whole flame, relative to the centre of its base.
///
/// If you use `flame_part`, grow the box by its `reach` on every side.
@must_use
public fn flame_bounds(flame: Flame, state: FlameState) -> Box_3d_f32 {
    // Add a hair of room for rounding.
    const room = 1.00001;
    let lean = limited_lean(state);
    let top = room * highest * flame.height / sqrt(1.0 + dot(lean, lean));
    let tip = lean * (top * axis_bend(highest));
    let side = vec2f(room * widest * flame.radius);
    let low = min(tip, vec2f(0.0)) - side;
    let high = max(tip, vec2f(0.0)) + side;
    return Box_3d_f32(vec3f(low.x, 0.0, low.y), vec3f(high.x, top, high.y));
}

/// Returns where to sample a flame at `point` so that it parts around an object.
///
/// `surface` is the object's surface as seen from `point`, in the same coordinates. The flame moves
/// aside within `reach` metres of the object, which must be positive. About the radius of the
/// object works well. Multiply the density at the returned point by `share`.
///
/// If the surface has no normal, the flame doesn't move aside but still doesn't show inside the object.
@must_use
public fn flame_part(point: vec3f, surface: SurfaceSample_3d, reach: f32) -> FlamePart {
    // Show gas from inside the object just outside it, as if squeezed out.
    let near = clamp(1.0 - surface.distance / reach, 0.0, 1.0);
    let share = clamp(surface.distance / (0.1 * reach), 0.0, 1.0);
    return FlamePart(point - surface.normal * (0.8 * reach * near), share);
}

/// Returns the air velocity that a moving object adds near a flame, in metres per second. Add it to
/// the wind before `flame_step`.
///
/// `surface` is the object's surface as seen from a point about halfway up the flame. The effect is
/// strongest at the object and ends `reach` metres away from it. `reach` must be positive.
@must_use
public fn flame_push(surface: SurfaceSample_3d, reach: f32) -> vec3f {
    return surface.velocity * clamp(1.0 - surface.distance / reach, 0.0, 1.0);
}

/// Returns the flame as a flickering light. Add the centre of the flame's base to its `centre`.
@must_use
public fn flame_light(flame: Flame, state: FlameState) -> FlameLight {
    // Place the light in the bright lower half of the flame, on its axis.
    let lean = limited_lean(state);
    let height = 0.4 * flame.height / sqrt(1.0 + dot(lean, lean));
    let ragged = min(length(lean) / steepest_wind_lean, 1.0);

    // Swing with the gas at this height. `flame_sample` moves the sample, which moves the gas the
    // other way.
    let sway = swing(vec2f(0.0), rise_time(0.4) - state.time, flame.seed) * (1.07 + 0.54 * ragged) * 0.4;
    let place = lean * (height * axis_bend(0.4)) - flame.radius * sway;

    // Brighten unevenly on top of the regular flicker.
    let uneven = layer(vec3f(0.5, state.time, 0.5), vec3f(0.0), 0.7, flame.seed + 5u);
    return FlameLight(
        vec3f(place.x, height, place.y),
        0.6 * flame.radius,
        1.0 + 0.12 * sin(tau * state.phase) + 0.35 * uneven,
    );
}

// Returns the lean, limited in case the flame swings far past the wind or the state was set by hand.
fn limited_lean(state: FlameState) -> vec2f {
    let lean = state.lean.position;
    return lean * min(1.0, steepest_lean / max(length(lean), 1e-6));
}

// Returns the share of the full lean that the axis has reached. The flame starts steeper than it
// ends.
fn axis_bend(along: f32) -> f32 {
    return 0.75 + 0.25 * along;
}

// Returns the time gas takes to rise a share `along` of the flame's height, as a share of the time
// for the whole height. The gas speeds up as it rises.
fn rise_time(along: f32) -> f32 {
    return (sqrt(along + 0.05) - sqrt(0.05)) / (sqrt(1.05) - sqrt(0.05));
}

// Returns how the flame swings sideways, as two values around zero. `place` counts radii from the
// axis and `rising` crossings of the flame's height.
fn swing(place: vec2f, rising: f32, seed: u32) -> vec2f {
    let at = vec3f(0.7 * place.x, rising, 0.7 * place.y);
    return vec2f(
        layer(at, vec3f(0.0), 1.0, seed),
        layer(at, vec3f(17.3, 0.5, 9.1), 1.0, seed + 1u),
    );
}

// Returns the number of flickers per second. Measurements of fires from candles to large pools of
// burning fuel give about 1.5 / sqrt(diameter).
fn flicker_rate(flame: Flame) -> f32 {
    return 1.5 / sqrt(2.0 * flame.radius);
}

// Returns noise with a root mean square of about 0.3. `place.y` counts crossings of the flame's
// height, with `per_crossing` cells of noise in each. The noise repeats with the pattern.
fn layer(place: vec3f, shift: vec3f, per_crossing: f32, seed: u32) -> f32 {
    let cells = vec3f(place.x, place.y * per_crossing, place.z) + shift;
    let period = vec3i(sideways_period, i32(round(pattern_period * per_crossing)), sideways_period);
    return 1.6 * gradient_noise_periodic_3d(cells, period, seed);
}
