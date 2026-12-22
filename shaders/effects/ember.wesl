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
//! Before updating the embers, call `pops` once per fire per step. Start a burst of embers for
//! each pop. You can use the same count to brighten the fire or play a crackling sound.
//!
//! ```wesl
//! import nibe_gpu::hash::integer::hash_combine;
//! import nibe_gpu::rand::distribution::poisson;
//!
//! // Expect two pops per second on average at both 30 and 240 steps per second.
//! // The second argument to `poisson` is the mean count per step, capped at 64.
//! fn pops(fire: u32, step: u32, dt: f32) -> u32 {
//!     return poisson(hash_combine(fire, step), 2.0 * dt);
//! }
//! ```

import nibe_gpu::colour::luminance::luminance;
import nibe_gpu::math::float::stable::expm1_f32;

/// Returns the object's temperature in kelvin after `dt` seconds. The object cools or warms
/// towards `air_temperature` without overshooting it.
///
/// At 1000 K in very cold air, the object initially loses about `1000 * cooling_rate` kelvin
/// per second. Hotter objects cool much faster. Try a `cooling_rate` of 0.7 per second for a
/// charcoal ember 1 mm across and half that for one twice as wide.
///
/// Both temperatures are in kelvin and must be from 0 to 100,000. `cooling_rate` must be from 0 to
/// 1,000 and `dt` from 0 to 100,000.
///
/// Use shorter steps for more accurate temperatures. Long steps cool hot objects too far and
/// warm cold ones too little. In air at 300 K, an ember starting at 1800 K with a rate of 0.7
/// should reach 763 K after one second. At 60 steps per second the result is about 5 K lower.
/// At 30 steps per second it is about 9 K lower.
@must_use
public fn ember_cool(temperature: f32, air_temperature: f32, cooling_rate: f32, dt: f32) -> f32 {
    // Radiated heat grows with the fourth power of temperature. Factor the difference of fourth
    // powers into the temperature difference and a rate, then hold the rate for this step.
    let object = temperature / 1000.0;
    let air = air_temperature / 1000.0;
    let rate = cooling_rate * (object + air) * (object * object + air * air);

    // Compute the small change directly to preserve tiny steps. Clamp away any overshoot
    // caused by rounding.
    let next = temperature + (temperature - air_temperature) * expm1_f32(-rate * dt);
    return clamp(next, min(temperature, air_temperature), max(temperature, air_temperature));
}

/// Returns the colour of an object that glows from heat, in linear sRGB with a luminance of 1.
/// Channels can exceed 1. Multiply the colour by `blackbody_brightness` to make hotter
/// objects glow more brightly.
///
/// Pass the temperature in kelvin. Colours run from deep red at 800 K through orange near
/// 1500 K and yellow-white near 3000 K to nearly white at 6500 K. Temperatures outside 800 to
/// 6500 K return the colour of the nearest end of that range.
///
/// Below about 1900 K the glow is more saturated than sRGB can show. The result has no blue
/// there and no green below about 960 K. Each channel is accurate to about 0.01.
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

/// Returns the brightness at `temperature` divided by the brightness at `reference`.
/// Give both temperatures in kelvin.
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

// Approximate the natural logarithm of brightness from 800 to 6500 K. The unknown additive
// constant cancels when we subtract the value at the reference temperature.
fn log_brightness(temperature: f32) -> f32 {
    let t = 1000.0 / clamp(temperature, 800.0, 6500.0);
    return (((0.215755 * t - 0.91897093) * t + 2.60188812) * t - 26.816887) * t;
}
