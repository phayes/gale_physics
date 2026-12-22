//! Draw flickering flames that lean with the wind and part around objects.
//!
//! For each candle, torch or campfire, keep a `FlameState` and update it with `flame_step`.
//! To draw the flame, trace a ray from the camera through each pixel. Inside the box from
//! `flame_bounds`, call `flame_sample` at regular intervals. Add up the light from the hot
//! gas, allowing for how much light the gas in front blocks.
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
//! Pass the wind halfway up the flame to `flame_step`. A gust makes the flame lean, lowers
//! its tip and roughens its edges. The flame swings back when the gust passes.
//!
//! ### Objects
//!
//! Call `flame_part` at each sample to hide gas inside an object and make the flame bulge
//! around it. To let a moving object drag the flame along, add `flame_push` to the wind
//! before calling `flame_step`. Neither function moves the object.
//!
//! Sample only the object's surface. If you include the ground under the fire, it may be
//! closer than the object and mask its effect.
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
//! The flame pattern repeats every `100 * height / rise_speed` seconds, about 40 seconds for
//! a typical 1 m flame. The flicker has its own rhythm, so the whole image rarely repeats.
//! This effect misses the rolling motion of flames taller than about 2 m.
//!
//! Keep the radius and height between 0.001 and 10,000 m and the rise speed between 0.001
//! and 10,000 m/s. Keep wind speed below 10,000 m/s and distances below 10,000 m.

import gale_physics::collision::surface::SurfaceSample_3d;
import nibe_gpu::animation::spring::{SpringState_vec2f, damped_spring_vec2f};
import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::math::consts::tau;
import nibe_gpu::math::float::periodic::wrap_to_period_f32;
import nibe_gpu::noise::gradient::gradient_noise_periodic_3d;

/// The flame's size, rise speed, temperature and pattern.
public struct Flame {
    /// Radius of the burning area, in metres. Must be positive.
    radius: f32,
    /// Typical height in still air, in metres. Must be positive. Individual tongues of flame
    /// can reach up to 1.6 times this height.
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
    /// `position` gives the sideways shift (x, z) per unit of height.
    /// `velocity` gives the change in that lean per second.
    lean: SpringState_vec2f,
    /// Time in units of `height / rise_speed` seconds. The pattern starts over at 100.
    time: f32,
    /// Fraction of the current flicker completed, from 0 up to 1.
    phase: f32,
}

/// The gas at one point of a flame.
public struct FlameGas {
    /// Temperature in kelvin. Only meaningful where the density is above 0.
    temperature: f32,
    /// Relative density, from 0 for empty space to 1 for the densest gas. For a campfire,
    /// multiply by about 4 per metre and the step length in metres to get the optical depth
    /// to pass to `beer_lambert`.
    density: f32,
}

/// Where to sample a flame that parts around an object.
public struct FlamePart {
    /// The point to sample instead of the original.
    point: vec3f,
    /// Multiply the sampled density by this factor. It rises from 0 inside the object to
    /// 1 at a distance of `0.1 * reach` outside it.
    share: f32,
}

/// A flame as a light source.
public struct FlameLight {
    /// Centre of the light relative to the centre of the flame's base, in metres. It sways with the
    /// flame, so shadows dance.
    centre: vec3f,
    /// Radius of the light source in metres. Use it to set the softness of shadows.
    radius: f32,
    /// Flickering brightness, about 1 on average. Multiply it by the brightness you want.
    strength: f32,
}

// Gas takes one crossing to rise by the flame's height. Each noise layer spans a whole
// number of cells over this many crossings, so it repeats smoothly.
const pattern_period = 100.0;
// Sideways repeat distance of the noise in cells, far beyond the edge of any flame.
const sideways_period = 4096;
// Steepest lean that the wind can hold, as sideways distance per height (about 63 degrees).
const steepest_wind_lean = 2.0;
// Limit the lean used for drawing when the flame swings past its steady angle.
const steepest_lean = 2.5;
// Greatest distance from the leaning axis in radii, and from the base in heights.
const widest = 2.4;
const highest = 1.6;

/// Returns the flame's motion and flicker after `dt` seconds. Gas takes `height / rise_speed`
/// seconds to cross the flame. Use zero or a step from one millionth to 1,000 times this
/// crossing time. Very small steps can round away as the pattern time approaches 100.
///
/// For `air_velocity`, sample the wind in metres per second halfway up the flame. Exclude
/// the fire's own rising air. Only horizontal motion affects the flame.
///
/// In steady wind, the lean settles at the horizontal wind speed divided by `flame.rise_speed`,
/// up to 2 metres sideways per metre of height (about 63 degrees from vertical).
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

/// Returns gas temperature and density at a point. For `offset`, subtract the centre of the
/// flame's base from the point, in metres.
///
/// The density is 0 below the base and outside `flame_bounds`.
@must_use
public fn flame_sample(offset: vec3f, flame: Flame, state: FlameState) -> FlameGas {
    // Shift horizontal slices sideways to keep the base flat. Measuring distance along the
    // tilt lowers the tip as the flame leans.
    let lean = limited_lean(state);
    let along = offset.y * sqrt(1.0 + dot(lean, lean)) / flame.height;
    let axis = lean * (offset.y * axis_bend(along));
    var place = (offset.xz - axis) / flame.radius;
    if along <= 0.0 || along >= highest || length(place) >= widest {
        return FlameGas(0.0, 0.0);
    }

    // Subtract elapsed time from travel time so the pattern rises with the gas.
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

/// Returns a box enclosing the flame in its current state. Both corners are in metres
/// relative to the centre of the base.
///
/// If you use `flame_part`, grow the box by its `reach` on every side.
@must_use
public fn flame_bounds(flame: Flame, state: FlameState) -> Box_3d_f32 {
    // Pad the box so rounding cannot cut off the tip or sides.
    const room = 1.00001;
    let lean = limited_lean(state);
    let top = room * highest * flame.height / sqrt(1.0 + dot(lean, lean));
    let tip = lean * (top * axis_bend(highest));
    let side = vec2f(room * widest * flame.radius);
    let low = min(tip, vec2f(0.0)) - side;
    let high = max(tip, vec2f(0.0)) + side;
    return Box_3d_f32(vec3f(low.x, 0.0, low.y), vec3f(high.x, top, high.y));
}

/// Returns a new sample point and a density multiplier to make a flame part around an object.
///
/// Sample the object's `surface` at `point` in the same coordinate system. Set `reach` to
/// the distance in metres over which the flame moves aside. It must be positive. Try the
/// object's radius.
///
/// Subtract the centre of the flame's base from the returned point before calling
/// `flame_sample`. Multiply the resulting density by `share`. If the surface has no normal,
/// the point stays put, but `share` still hides the flame inside the object.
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
/// Sample the object's `surface` halfway up the flame. The result equals the object's velocity
/// on or inside it and falls linearly to zero over `reach` metres outside. Use a positive `reach`.
@must_use
public fn flame_push(surface: SurfaceSample_3d, reach: f32) -> vec3f {
    return surface.velocity * clamp(1.0 - surface.distance / reach, 0.0, 1.0);
}

/// Returns a flickering light that moves with the flame. To place it in world space, add
/// `centre` to the world position of the centre of the flame's base.
@must_use
public fn flame_light(flame: Flame, state: FlameState) -> FlameLight {
    // Place the light in the bright lower half of the flame, on its axis.
    let lean = limited_lean(state);
    let height = 0.4 * flame.height / sqrt(1.0 + dot(lean, lean));
    let ragged = min(length(lean) / steepest_wind_lean, 1.0);

    // Move the light with the gas, opposite to the sample shift in `flame_sample`.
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

// Cap the lean for drawing, including when a caller sets the state directly.
fn limited_lean(state: FlameState) -> vec2f {
    let lean = state.lean.position;
    return lean * min(1.0, steepest_lean / max(length(lean), 1e-6));
}

// Scale the lean from 0.75 at the base to 1 at the nominal height and 1.15 at the highest tip.
fn axis_bend(along: f32) -> f32 {
    return 0.75 + 0.25 * along;
}

// Convert distance in flame heights to time in crossings. Gas speeds up as it rises,
// so it takes more than half a crossing to reach halfway.
fn rise_time(along: f32) -> f32 {
    return (sqrt(along + 0.05) - sqrt(0.05)) / (sqrt(1.05) - sqrt(0.05));
}

// Return two sideways offsets that vary around zero. Measure `place` in radii from the
// flame's axis and `rising` in crossings.
fn swing(place: vec2f, rising: f32, seed: u32) -> vec2f {
    let at = vec3f(0.7 * place.x, rising, 0.7 * place.y);
    return vec2f(
        layer(at, vec3f(0.0), 1.0, seed),
        layer(at, vec3f(17.3, 0.5, 9.1), 1.0, seed + 1u),
    );
}

// Estimate flickers per second as 1.5 / sqrt(diameter), with the diameter in metres.
// This follows measurements from candles to large pools of burning fuel.
fn flicker_rate(flame: Flame) -> f32 {
    return 1.5 / sqrt(2.0 * flame.radius);
}

// Return repeating noise with a root mean square of about 0.3. Convert `place.y` from
// crossings to noise cells using `per_crossing`.
fn layer(place: vec3f, shift: vec3f, per_crossing: f32, seed: u32) -> f32 {
    let cells = vec3f(place.x, place.y * per_crossing, place.z) + shift;
    let period = vec3i(sideways_period, i32(round(pattern_period * per_crossing)), sideways_period);
    return 1.6 * gradient_noise_periodic_3d(cells, period, seed);
}
