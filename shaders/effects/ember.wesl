//! Make embers cool, glow and burst out of a crackling fire.
//!
//! An ember is a particle with a temperature. Move it with
//! `gale_physics::dynamics::particle::particle_step_3d`, cool it with `ember_cool`, and turn its
//! temperature into light with `blackbody_colour` and `blackbody_brightness`.
//!
//! ```wesl
//! import gale_physics::effects::ember::{blackbody_brightness, blackbody_colour, ember_cool};
//! import gale_physics::fields::plume::{Plume, plume_heating};
//!
//! // Cool an ember in the hot air above a fire. The air elsewhere is at 290 K (17 °C).
//! fn cool(temperature: f32, offset: vec3f, plume: Plume, dt: f32) -> f32 {
//!     return ember_cool(temperature, 290.0 + plume_heating(offset, plume), 0.7, dt);
//! }
//!
//! // Give an ember at 1600 K a brightness of 1.
//! fn glow(temperature: f32) -> vec3f {
//!     return blackbody_colour(temperature) * blackbody_brightness(temperature, 1600.0);
//! }
//! ```
//!
//! ### Pops
//!
//! Burning wood pops at random moments and throws out a burst of embers. Draw the number of pops once
//! per step for each fire, before updating its embers, and start a burst for each. You can also use
//! the number to brighten the fire or play a sound.
//!
//! ```wesl
//! import nibe_gpu::hash::integer::hash_combine;
//! import nibe_gpu::rand::distribution::poisson;
//!
//! // Pop twice a second on average, at 30 steps per second as well as at 240. The second argument is
//! // the average number of pops per step. Above 64 it counts as 64.
//! fn pops(fire: u32, step: u32, dt: f32) -> u32 {
//!     return poisson(hash_combine(fire, step), 2.0 * dt);
//! }
//! ```

import nibe_gpu::colour::luminance::luminance;
import nibe_gpu::math::float::stable::expm1_f32;

/// Returns the temperature of a glowing object after `dt` seconds, in kelvin. It moves towards
/// `air_temperature` and never passes it, however long the step.
///
/// `cooling_rate` sets how quickly heat radiates away. An object at 1000 K in cold air loses
/// `1000 * cooling_rate` kelvin per second. Hotter objects cool much faster and cooler ones much
/// slower. Use about 0.7 for a charcoal ember 1 mm across and half that for one twice as wide.
///
/// Both temperatures are in kelvin and must be from 0 to 100,000. `cooling_rate` must be from 0 to
/// 1,000 and `dt` from 0 to 100,000.
///
/// Long steps cool hot objects too far and warm cold ones too little. At a rate of 0.7, an ember
/// starting at 1800 K should reach 763 K after one second. At 60 steps per second it ends about
/// 5 K lower, and at 30 steps per second about 9 K lower.
@must_use
public fn ember_cool(temperature: f32, air_temperature: f32, cooling_rate: f32, dt: f32) -> f32 {
    // Radiated heat grows with the fourth power of temperature. Factor the difference of fourth
    // powers into the temperature difference and a rate, then hold the rate for this step.
    let object = temperature / 1000.0;
    let air = air_temperature / 1000.0;
    let rate = cooling_rate * (object + air) * (object * object + air * air);

    // Compute the change itself, so that tiny steps add up. Rounding must not carry the result past
    // the temperature of the air.
    let next = temperature + (temperature - air_temperature) * expm1_f32(-rate * dt);
    return clamp(next, min(temperature, air_temperature), max(temperature, air_temperature));
}

/// Returns the colour of an object that glows from heat, in linear sRGB with a luminance of 1.
/// Multiply it by the brightness you want.
///
/// Pass the temperature in kelvin. Colours run from deep red at 800 K through orange near
/// 1500 K and yellow-white near 3000 K to nearly white at 6500 K. Temperatures outside 800 to
/// 6500 K return the colour of the nearest end of that range.
///
/// Glowing objects below about 1900 K are more saturated than sRGB can show. Their colour is the
/// closest one without blue, and below about 960 K without green. Each channel is accurate to
/// about 0.01.
@must_use
public fn blackbody_colour(temperature: f32) -> vec3f {
    // Fit the colour of ideal thermal radiation, as seen by the CIE 1931 standard observer, with
    // polynomials in the inverse temperature.
    let t = 1000.0 / clamp(temperature, 800.0, 6500.0);
    var colour = vec3f(-0.647705769, 0.565971612, -3.69943051);
    colour = colour * t + vec3f(3.24663487, -2.64962437, 16.6874061);
    colour = colour * t + vec3f(-6.77556699, 5.0663847, -30.2356341);
    colour = colour * t + vec3f(5.98475836, -4.58808407, 27.8265698);
    colour = colour * t + vec3f(2.21280548, 0.671012356, -13.1690971);
    colour = colour * t + vec3f(0.580997524, 0.973330489, 2.49890121);

    // Removing negative channels changes the luminance, so set it back to 1.
    let visible = max(colour, vec3f(0.0));
    return visible / luminance(visible);
}

/// Returns how bright an object glows compared with the same object at `reference` kelvin.
///
/// Brightness climbs steeply with temperature. An object at 2000 K is about 60 times as bright as
/// one at 1500 K. Choose the temperature that should have brightness 1 as `reference`, from 800
/// to 6500 K.
///
/// Objects below 800 K return 0, because they are too dim to see beside a fire. Above 6500 K the
/// brightness stays at its value for 6500 K. Results are accurate to about 1%.
@must_use
public fn blackbody_brightness(temperature: f32, reference: f32) -> f32 {
    let brightness = exp(log_brightness(temperature) - log_brightness(reference));
    return select(brightness, 0.0, temperature < 800.0);
}

// Returns the natural logarithm of the brightness, with an arbitrary constant added. The fit covers
// 800 to 6500 K.
fn log_brightness(temperature: f32) -> f32 {
    let t = 1000.0 / clamp(temperature, 800.0, 6500.0);
    return (((0.215755 * t - 0.91897093) * t + 2.60188812) * t - 26.816887) * t;
}
