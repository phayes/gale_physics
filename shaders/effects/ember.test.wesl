// The expected temperatures come from integrating dT/dt = -700 ((T / 1000)^4 - (Ta / 1000)^4)
// separately with 20,000 fourth-order steps. The expected colours and brightnesses come from adding
// up Planck's law over the CIE 1931 standard observer table in steps of 10 nm.

import gale_physics::effects::ember::{PopState, blackbody_brightness, blackbody_colour, ember_cool, pop_step};
import nibe_gpu::hash::integer::pcg;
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

// Even an hour in one step must stop at the temperature of the air, from above and below. No time
// and no cooling leave the ember as it was.
@expects(vec4f(300.0, 1500.0, 1800.0, 1800.0))
fn test_ember_cool_limits() -> vec4f {
    return vec4f(
        ember_cool(1800.0, 300.0, 0.7, 3600.0),
        ember_cool(400.0, 1500.0, 0.7, 3600.0),
        ember_cool(1800.0, 300.0, 0.7, 0.0),
        ember_cool(1800.0, 300.0, 0.0, 1.0),
    );
}

// Rounding must not push the ember past the air. Without a limit, this step ends at 300.09998 K.
// Tiny steps must still add up: 1000 steps of 1e-8 s from 0 K in air at 1000 K, at a rate of 1, warm
// the ember by 0.01 K.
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

// Compare with ratios to the brightness at 2000 K. The fit may be off by about 1.5%.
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

// What happened over many steps with 20 pops per second on average.
struct Crackle {
    // Total number of pops.
    total: f32,
    // Variance of the number of pops in each second, divided by its mean.
    spread: f32,
}

// Runs 200 seconds with a whole number of steps per second.
fn crackle(steps_per_second: u32) -> Crackle {
    var state = PopState(1.0, 0u);
    var draw = steps_per_second;
    var total = 0.0;
    var squares = 0.0;
    for (var second = 0u; second < 200u; second++) {
        var count = 0.0;
        for (var i = 0u; i < steps_per_second; i++) {
            draw = draw * 1664525u + 1013904223u;
            state = pop_step(state, 20.0, 1.0 / f32(steps_per_second), pcg(draw));
            count += f32(state.count);
        }
        total += count;
        squares += count * count;
    }
    let mean = total / 200.0;
    return Crackle(total, (squares / 200.0 - mean * mean) / mean);
}

// Expect 4000 pops with a standard deviation of 63. Independent pops give a spread of 1, with an
// error of about 0.1. Evenly spaced pops would give 0.
fn crackles_at_random(steps_per_second: u32) -> vec2<bool> {
    let result = crackle(steps_per_second);
    return vec2(abs(result.total - 4000.0) < 250.0, abs(result.spread - 1.0) < 0.4);
}

@expects(vec2(true))
fn test_pop_step_at_10_steps_per_second() -> vec2<bool> {
    return crackles_at_random(10u);
}

@expects(vec2(true))
fn test_pop_step_at_60_steps_per_second() -> vec2<bool> {
    return crackles_at_random(60u);
}

@expects(vec2(true))
fn test_pop_step_at_240_steps_per_second() -> vec2<bool> {
    return crackles_at_random(240u);
}

// With 2 pops expected in each step, a share of e^-2 = 0.1353 of the steps has none and
// 2 e^-2 = 0.2707 has exactly two. Over 4000 steps, allow about 4 standard deviations.
@expects(vec2(true))
fn test_pop_step_counts_several() -> vec2<bool> {
    var state = PopState(1.0, 0u);
    var draw = 5u;
    var none = 0.0;
    var two = 0.0;
    for (var i = 0u; i < 4000u; i++) {
        draw = draw * 1664525u + 1013904223u;
        state = pop_step(state, 20.0, 0.1, pcg(draw));
        none += f32(state.count == 0u);
        two += f32(state.count == 2u);
    }
    return vec2(abs(none / 4000.0 - 0.1353) < 0.022, abs(two / 4000.0 - 0.2707) < 0.029);
}

// A gap of 1 lasts half a second at 2 pops per second. After a quarter of a second half of it is
// left, and pausing the fire keeps it.
@expects(vec4f(0.5, 0.0, 0.5, 1.0))
fn test_pop_step_waits() -> vec4f {
    let waiting = pop_step(PopState(1.0, 3u), 2.0, 0.25, 7u);
    let paused = pop_step(waiting, 0.0, 10.0, 7u);
    let popped = pop_step(paused, 2.0, 0.2500001, 0x100000u);
    return vec4f(waiting.wait, f32(waiting.count), paused.wait, f32(popped.count));
}

// A fire that has gone out stays silent, even in a zeroed state. A huge rate reports 8 pops and
// then waits for a new gap instead of catching up.
@expects(vec4(true))
fn test_pop_step_limits() -> vec4<bool> {
    let silent = pop_step(PopState(0.0, 0u), 0.0, 1.0, 1u);
    let first = pop_step(PopState(0.0, 0u), 0.001, 0.01, 1u);
    let flood = pop_step(PopState(1.0, 0u), 1e6, 1.0, 1u);
    return vec4(silent.count == 0u, first.count >= 1u, flood.count == 8u, flood.wait > 0.0);
}
