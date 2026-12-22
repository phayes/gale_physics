// For the reference temperatures, a separate calculation took 20,000 fourth-order steps
// using dT/dt = -700 ((T / 1000)^4 - (Ta / 1000)^4), where Ta is the air temperature.
// For colour and brightness, the reference calculation weighted Planck's spectrum by the
// CIE 1931 standard observer table at 10 nm intervals.

import gale_physics::effects::ember::{blackbody_brightness, blackbody_colour, ember_cool};
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;

// Returns the temperature after `duration` seconds, taken in equal steps.
fn cooled(start: f32, air: f32, duration: f32, steps: u32) -> f32 {
    var temperature = start;
    for (var i = 0u; i < steps; i++) {
        temperature = ember_cool(temperature, air, 0.7, duration / f32(steps));
    }
    return temperature;
}

// From 1800 K in air at 300 K, one second of cooling ends at 763.348 K. Four times as many steps
// should leave about a quarter of the error.
@expects(vec3(true))
fn test_ember_cool_in_cold_air() -> vec3<bool> {
    let coarse = 763.348 - cooled(1800.0, 300.0, 1.0, 60u);
    let fine = 763.348 - cooled(1800.0, 300.0, 1.0, 240u);
    return vec3(abs(coarse - 4.5) < 0.5, abs(fine - 1.1) < 0.2, abs(coarse / fine - 4.0) < 0.5);
}

// From 400 K in air at 1500 K, half a second of warming ends at 1457.828 K.
@expects(vec2(true))
fn test_ember_cool_in_hot_air() -> vec2<bool> {
    let warm = cooled(400.0, 1500.0, 0.5, 30u);
    return vec2(warm > 1453.0 && warm < 1457.0, abs(cooled(400.0, 1500.0, 0.5, 480u) - 1457.828) < 0.4);
}

// A single hour-long step brings both hot and cold embers to the air temperature.
// A zero time step or a zero cooling rate leaves the temperature unchanged.
@expects(vec4f(300.0, 1500.0, 1800.0, 1800.0))
fn test_ember_cool_limits() -> vec4f {
    return vec4f(
        ember_cool(1800.0, 300.0, 0.7, 3600.0),
        ember_cool(400.0, 1500.0, 0.7, 3600.0),
        ember_cool(1800.0, 300.0, 0.7, 0.0),
        ember_cool(1800.0, 300.0, 0.0, 1.0),
    );
}

// Without clamping, rounding can cool the ember to 300.09998 K in air at 300.1 K.
// Starting at 0 K in air at 1000 K with a rate of 1, the ember gains about 1000 K/s.
// Over 1000 steps of 1e-8 s each, that adds up to 0.01 K.
@expects(vec2(true))
fn test_ember_cool_rounding() -> vec2<bool> {
    var warming = 0.0;
    for (var i = 0u; i < 1000u; i++) {
        warming = ember_cool(warming, 1000.0, 1.0, 1e-8);
    }
    return vec2(ember_cool(1800.0, 300.1, 0.7, 3600.0) >= 300.1, abs(warming - 0.01) < 1e-4);
}

@expects(vec4(true))
fn test_blackbody_colour_reference() -> vec4<bool> {
    return vec4(
        approx_eq_abs_vec3f(blackbody_colour(1000.0), vec3f(4.57248, 0.03853, 0.0), 4e-3),
        approx_eq_abs_vec3f(blackbody_colour(1500.0), vec3f(3.24896, 0.43212, 0.0), 4e-3),
        approx_eq_abs_vec3f(blackbody_colour(2000.0), vec3f(2.51956, 0.64699, 0.02025), 4e-3),
        approx_eq_abs_vec3f(blackbody_colour(3000.0), vec3f(1.77030, 0.84443, 0.27167), 4e-3),
    );
}

// Beyond either end the colour stays the same. At 800 K only red is left, and a luminance of 1
// makes it 1 / 0.2126.
@expects(vec4(true))
fn test_blackbody_colour_range() -> vec4<bool> {
    return vec4(
        approx_eq_abs_vec3f(blackbody_colour(6500.0), vec3f(1.04294, 0.98381, 1.03387), 4e-3),
        approx_eq_abs_vec3f(blackbody_colour(800.0), vec3f(4.7036689, 0.0, 0.0), 1e-5),
        all(blackbody_colour(0.0) == blackbody_colour(800.0)),
        all(blackbody_colour(20000.0) == blackbody_colour(6500.0)),
    );
}

// Allow 1.5% relative error in each brightness ratio with 2000 K as the reference.
@expects(vec4(true))
fn test_blackbody_brightness_reference() -> vec4<bool> {
    return vec4(
        abs(blackbody_brightness(1000.0, 2000.0) / 5.789027e-6 - 1.0) < 0.015,
        abs(blackbody_brightness(1500.0, 2000.0) / 0.01668830 - 1.0) < 0.015,
        abs(blackbody_brightness(3000.0, 2000.0) / 65.161852 - 1.0) < 0.015,
        abs(blackbody_brightness(6500.0, 2000.0) / 6625.606 - 1.0) < 0.015,
    );
}

@expects(vec4(true))
fn test_blackbody_brightness_range() -> vec4<bool> {
    return vec4(
        blackbody_brightness(799.0, 1000.0) == 0.0,
        blackbody_brightness(801.0, 1000.0) > 0.002,
        blackbody_brightness(0.0, 1000.0) == 0.0,
        blackbody_brightness(9000.0, 2000.0) == blackbody_brightness(6500.0, 2000.0),
    );
}
