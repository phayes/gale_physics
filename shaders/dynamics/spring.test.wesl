// Unless a test gives a hand calculation, the reference states come from 20,000
// Runge-Kutta steps in f64 for x'' = a - 2 zeta omega x' - omega^2 x. Here zeta is the
// damping ratio and omega is the angular frequency.

import gale_physics::dynamics::spring::{
    SpringParams,
    anchored_spring_step_vec2f,
    anchored_spring_step_vec3f,
    spring_from_stiffness
};
import nibe_gpu::animation::spring::{SpringState_vec2f, SpringState_vec3f};
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec2f, approx_eq_abs_vec3f};

// For reference components below 3, allow about 16 ULP at 3 for the exponential and
// additions.
const tolerance = 4e-6;

// Above 0.5 radians of phase the step uses `sin` and `cos`. WGSL allows errors of
// 2^-11 in each. For the underdamped cases here, the velocity amplifies that error by
// at most 1.8.
const trig_tolerance = 1e-3;

// Stiffness 18 and mass 2 give omega = sqrt(18 / 2) = 3. Damping 6 gives zeta = 6 / (2
// * 2 * 3) = 0.5.
@expects(true)
fn test_spring_from_stiffness_uses_mass() -> bool {
    let spring = spring_from_stiffness(18.0, 6.0, 2.0);
    return approx_eq_abs_vec2f(vec2f(spring.omega, spring.damping_ratio), vec2f(3.0, 0.5), 1e-6);
}

// For 0.75 s at omega = 2, use (offset, velocity, acceleration) triples (0.5, -1, 3),
// (-0.25, 2, -1) and (0, 0, 2) for x, y and z.
fn start() -> SpringState_vec3f {
    return SpringState_vec3f(vec3f(0.5, -0.25, 0.0), vec3f(-1.0, 2.0, 0.0));
}

const push = vec3f(3.0, -1.0, 2.0);

@expects(vec2(true))
fn test_anchored_spring_step_underdamped_vec3f() -> vec2<bool> {
    let end = anchored_spring_step_vec3f(start(), push, SpringParams(2.0, 0.25), 0.75);
    return vec2(
        approx_eq_abs_vec3f(end.position, vec3f(0.333216733, 0.45485742, 0.371290885), trig_tolerance),
        approx_eq_abs_vec3f(end.velocity, vec3f(0.447439191, -0.190020962, 0.70485742), trig_tolerance),
    );
}

@expects(vec2(true))
fn test_anchored_spring_step_critical_vec3f() -> vec2<bool> {
    let end = anchored_spring_step_vec3f(start(), push, SpringParams(2.0, 1.0), 0.75);
    return vec2(
        approx_eq_abs_vec3f(end.position, vec3f(0.44319603, 0.0846952402, 0.2210873), tolerance),
        approx_eq_abs_vec3f(end.velocity, vec3f(0.2789127, -0.22313016, 0.33469524), tolerance),
    );
}

@expects(vec2(true))
fn test_anchored_spring_step_overdamped_vec3f() -> vec2<bool> {
    let end = anchored_spring_step_vec3f(start(), push, SpringParams(2.0, 1.5), 0.75);
    return vec2(
        approx_eq_abs_vec3f(end.position, vec3f(0.46411909, -0.00664493691, 0.171593243), tolerance),
        approx_eq_abs_vec3f(end.velocity, vec3f(0.194929207, -0.14650335, 0.243355063), tolerance),
    );
}

@expects(vec2(true))
fn test_anchored_spring_step_underdamped_vec2f() -> vec2<bool> {
    let state = SpringState_vec2f(start().position.xy, start().velocity.xy);
    let end = anchored_spring_step_vec2f(state, push.xy, SpringParams(2.0, 0.25), 0.75);
    return vec2(
        approx_eq_abs_vec2f(end.position, vec2f(0.333216733, 0.45485742), trig_tolerance),
        approx_eq_abs_vec2f(end.velocity, vec2f(0.447439191, -0.190020962), trig_tolerance),
    );
}

// Advance a unit mass for one frame at 60 Hz with stiffness 24 and damping 2.5. The x
// offset starts at 0.5 with velocity -1 and acceleration 3. The y component stays at
// rest.
@expects(vec2(true))
fn test_anchored_spring_step_one_frame() -> vec2<bool> {
    let spring = spring_from_stiffness(24.0, 2.5, 1.0);
    let state = SpringState_vec2f(vec2f(0.5, 0.0), vec2f(-1.0, 0.0));
    let end = anchored_spring_step_vec2f(state, vec2f(3.0, 0.0), spring, 1.0 / 60.0);
    return vec2(
        approx_eq_abs_vec2f(end.position, vec2f(0.482461779, 0.0), tolerance),
        approx_eq_abs_vec2f(end.velocity, vec2f(-1.10270386, 0.0), tolerance),
    );
}

// Release from offset 1 with no damping. At omega t = 2 * 0.2 = 0.4, x = cos(omega t)
// and v = -omega sin(omega t).
@expects(vec2(true))
fn test_anchored_spring_step_undamped() -> vec2<bool> {
    let state = SpringState_vec3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    let end = anchored_spring_step_vec3f(state, vec3f(0.0), SpringParams(2.0, 0.0), 0.2);
    return vec2(
        approx_eq_abs_vec3f(end.position, vec3f(0.921060994, 0.0, 0.0), tolerance),
        approx_eq_abs_vec3f(end.velocity, vec3f(-0.778836685, 0.0, 0.0), tolerance),
    );
}

// A zero step preserves offset and velocity even with an external push.
@expects(vec4f(0.5, -0.25, -1.0, 2.0))
fn test_anchored_spring_step_zero_time_vec2f() -> vec4f {
    let state = SpringState_vec2f(vec2f(0.5, -0.25), vec2f(-1.0, 2.0));
    let end = anchored_spring_step_vec2f(state, vec2f(3.0), SpringParams(2.0, 0.25), 0.0);
    return vec4f(end.position, end.velocity);
}

@expects(array<f32, 6>(0.5, -0.25, 0.0, -1.0, 2.0, 0.0))
fn test_anchored_spring_step_zero_time_vec3f() -> array<f32, 6> {
    let end = anchored_spring_step_vec3f(start(), push, SpringParams(2.0, 0.25), 0.0);
    return array<f32, 6>(
        end.position.x,
        end.position.y,
        end.position.z,
        end.velocity.x,
        end.velocity.y,
        end.velocity.z,
    );
}

// At the maximum omega * dt = 2^16, damping has removed the oscillation. The balance
// point is a / omega^2 = (0.75, -0.25, 0.5).
@expects(vec4(true))
fn test_anchored_spring_step_longest_step() -> vec4<bool> {
    let spring = SpringParams(2.0, 0.25);
    let flat = SpringState_vec2f(start().position.xy, start().velocity.xy);
    let end2 = anchored_spring_step_vec2f(flat, push.xy, spring, 32768.0);
    let end3 = anchored_spring_step_vec3f(start(), push, spring, 32768.0);
    return vec4(
        approx_eq_abs_vec2f(end2.position, vec2f(0.75, -0.25), tolerance),
        approx_eq_abs_vec2f(end2.velocity, vec2f(0.0), tolerance),
        approx_eq_abs_vec3f(end3.position, vec3f(0.75, -0.25, 0.5), tolerance),
        approx_eq_abs_vec3f(end3.velocity, vec3f(0.0), tolerance),
    );
}

// At the minimum positive omega * dt = 2^-60, the spring's effect is negligible. Even
// with a balance point 2^119 away, x ≈ 0.5 * 1^2 / 2 = 0.25 and v ≈ 0.5.
@expects(vec4(true))
fn test_anchored_spring_step_shortest_step() -> vec4<bool> {
    let spring = SpringParams(8.673617379884035e-19, 0.0);
    let end2 = anchored_spring_step_vec2f(
        SpringState_vec2f(vec2f(0.0), vec2f(0.0)),
        vec2f(0.0, 0.5),
        spring,
        1.0,
    );
    let end3 = anchored_spring_step_vec3f(
        SpringState_vec3f(vec3f(0.0), vec3f(0.0)),
        vec3f(0.5, 0.0, 0.0),
        spring,
        1.0,
    );
    return vec4(
        approx_eq_abs_vec2f(end2.position, vec2f(0.0, 0.25), 1e-6),
        approx_eq_abs_vec2f(end2.velocity, vec2f(0.0, 0.5), 1e-6),
        approx_eq_abs_vec3f(end3.position, vec3f(0.25, 0.0, 0.0), 1e-6),
        approx_eq_abs_vec3f(end3.velocity, vec3f(0.5, 0.0, 0.0), 1e-6),
    );
}

// After 1 s of free fall, x = 10 * 1^2 / 2 = 5 and v = 10. The weak spring reduces
// these by about 4e-7 and 2e-6. The distant balance point at 10 * 2^20 must leave those
// small motions visible.
@expects(vec4(true))
fn test_anchored_spring_step_weak_spring_falls_freely() -> vec4<bool> {
    let spring = SpringParams(0.0009765625, 0.0);
    let end2 = anchored_spring_step_vec2f(
        SpringState_vec2f(vec2f(0.0), vec2f(0.0)),
        vec2f(10.0, 0.0),
        spring,
        1.0,
    );
    let end3 = anchored_spring_step_vec3f(
        SpringState_vec3f(vec3f(0.0), vec3f(0.0)),
        vec3f(0.0, 0.0, 10.0),
        spring,
        1.0,
    );
    return vec4(
        approx_eq_abs_vec2f(end2.position, vec2f(5.0, 0.0), 1e-5),
        approx_eq_abs_vec2f(end2.velocity, vec2f(10.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(end3.position, vec3f(0.0, 0.0, 5.0), 1e-5),
        approx_eq_abs_vec3f(end3.velocity, vec3f(0.0, 0.0, 10.0), 1e-5),
    );
}

// A steady acceleration of 6 at omega = 2 gives equilibrium at 6 / 4 = 1.5. On release
// the spring crosses zero before settling there. Each 20 s interval leaves less than
// 2e-4 of residual motion.
@expects(vec3(true))
fn test_anchored_spring_holds_then_recovers() -> vec3<bool> {
    let spring = SpringParams(2.0, 0.25);
    var state = SpringState_vec2f(vec2f(0.0), vec2f(0.0));
    for (var i = 0u; i < 1200u; i++) {
        state = anchored_spring_step_vec2f(state, vec2f(6.0, 0.0), spring, 1.0 / 60.0);
    }
    let held = approx_eq_abs_vec2f(vec2f(state.position.x, state.velocity.x), vec2f(1.5, 0.0), 1e-3);

    var lowest = state.position.x;
    for (var i = 0u; i < 1200u; i++) {
        state = anchored_spring_step_vec2f(state, vec2f(0.0), spring, 1.0 / 60.0);
        lowest = min(lowest, state.position.x);
    }
    let recovered = approx_eq_abs_vec2f(vec2f(state.position.x, state.velocity.x), vec2f(0.0), 1e-3);

    // The first swing past zero reaches 1.5 * exp(-pi * 0.25 / sqrt(1 - 0.25^2)) ≈
    // 0.6665 in magnitude.
    return vec3(held, abs(lowest + 0.6665) <= 2e-3, recovered);
}
