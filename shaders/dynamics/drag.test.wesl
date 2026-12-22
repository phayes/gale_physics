// Derive rates by hand from vector lengths and compare motion with the exact solution
// for quadratic drag.

import gale_physics::dynamics::drag::{quadratic_drag_rate_2d, quadratic_drag_rate_3d};
import gale_physics::dynamics::particle::{ParticleState_2d, particle_step_2d};

// The speeds are sqrt(9 + 16) = 5 and sqrt(4 + 9 + 36) = 7. Multiplying by 0.5 and 0.25
// gives 2.5 and 1.75. Zero relative speed gives zero drag.
@expects(vec4(true))
fn test_quadratic_drag_rate() -> vec4<bool> {
    return vec4(
        abs(quadratic_drag_rate_2d(vec2f(3.0, -4.0), 0.5) - 2.5) <= 1e-6,
        abs(quadratic_drag_rate_3d(vec3f(2.0, -3.0, 6.0), 0.25) - 1.75) <= 1e-6,
        quadratic_drag_rate_2d(vec2f(0.0), 0.5) == 0.0,
        quadratic_drag_rate_3d(vec3f(0.0), 0.25) == 0.0,
    );
}

// A moving particle still has zero drag when its coefficient is zero.
@expects(vec2f(0.0))
fn test_quadratic_drag_rate_zero_coefficient() -> vec2f {
    return vec2f(quadratic_drag_rate_2d(vec2f(3.0, -4.0), 0.0), quadratic_drag_rate_3d(vec3f(2.0, -3.0, 6.0), 0.0));
}

// With drag alone, v' = -c v^2 gives v = v0 / (1 + c v0 t). Starting at 10 with c = 0.1
// gives speed 5 after 1 s, halving (6, 8) to (3, 4). Holding the rate for 1/1024 s at a
// time slightly overestimates drag. The f64 steps end at 4.99915. Allow about ten times
// that error for f32 rounding.
@expects(true)
fn test_quadratic_drag_rate_matches_closed_form() -> bool {
    var state = ParticleState_2d(vec2f(0.0), vec2f(6.0, 8.0));
    for (var i = 0u; i < 1024u; i++) {
        let rate = quadratic_drag_rate_2d(state.velocity, 0.1);
        state = particle_step_2d(state, vec2f(0.0), vec2f(0.0), rate, 1.0 / 1024.0);
    }
    return all(abs(state.velocity - vec2f(3.0, 4.0)) <= vec2f(0.01));
}

// At sqrt(10 / 0.1) = 10, drag balances gravity. The particle maintains that speed
// throughout the long step and falls 10 * 2 = 20.
@expects(true)
fn test_quadratic_drag_rate_holds_terminal_speed() -> bool {
    let state = ParticleState_2d(vec2f(0.0), vec2f(0.0, -10.0));
    let rate = quadratic_drag_rate_2d(state.velocity, 0.1);
    let end = particle_step_2d(state, vec2f(0.0, -10.0), vec2f(0.0), rate, 2.0);
    return all(abs(end.velocity - vec2f(0.0, -10.0)) <= vec2f(1e-5))
        && all(abs(end.position - vec2f(0.0, -20.0)) <= vec2f(2e-5));
}
