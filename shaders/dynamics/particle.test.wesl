// Unless a test gives a hand calculation, the reference states come from 20,000
// Runge-Kutta steps in f64 for x'' = a - k (x' - u). Here a is acceleration, k is the
// drag rate and u is the medium velocity.
//
// For reference components near 4, a tolerance of 4e-6 allows about 8 ULP for the
// exponential and additions.

import gale_physics::dynamics::particle::{
    ParticleState_2d,
    ParticleState_3d,
    particle_step_2d,
    particle_step_3d,
    plate_step
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec2f, approx_eq_abs_vec3f};

const tolerance = 4e-6;

fn near2(value: vec2f, expected: vec2f) -> bool {
    return approx_eq_abs_vec2f(value, expected, tolerance);
}

fn near3(value: vec3f, expected: vec3f) -> bool {
    return approx_eq_abs_vec3f(value, expected, tolerance);
}

fn start() -> ParticleState_3d {
    return ParticleState_3d(vec3f(1.0, -2.0, 0.5), vec3f(2.0, -1.0, 0.0));
}

const push = vec3f(-9.8, 0.5, 1.0);
const wind = vec3f(3.0, -3.0, 0.25);

// The solver switches methods at drag_rate * dt = 0.5. Test both sides with products
// 0.2, 0.495, 0.505 and 2.

@expects(vec4(true))
fn test_particle_step_light_drag_3d() -> vec4<bool> {
    let a = particle_step_3d(start(), push, wind, 0.4, 0.5);
    let b = particle_step_3d(start(), push, wind, 0.99, 0.5);
    return vec4(
        near3(a.position, vec3f(0.899568257, -2.53512016, 0.628773927)),
        near3(a.velocity, vec3f(-2.2598273, -1.13595194, 0.498490429)),
        near3(b.position, vec3f(1.0600248, -2.6579073, 0.633100915)),
        near3(b.velocity, vec3f(-1.47442455, -1.58367177, 0.491980094)),
    );
}

@expects(vec4(true))
fn test_particle_step_strong_drag_3d() -> vec4<bool> {
    let a = particle_step_3d(start(), push, wind, 1.01, 0.5);
    let b = particle_step_3d(start(), push, wind, 4.0, 0.5);
    return vec4(
        near3(a.position, vec3f(1.06502891, -2.66167873, 0.633225403)),
        near3(a.velocity, vec3f(-1.4506792, -1.59670448, 0.491692343)),
        near3(b.position, vec3f(1.58844096, -3.03218841, 0.64191691)),
        near3(b.velocity, vec3f(0.746236161, -2.62124634, 0.432332358)),
    );
}

// Use the x and y components of the light and strong drag reference cases.
@expects(vec4(true))
fn test_particle_step_2d() -> vec4<bool> {
    let state = ParticleState_2d(start().position.xy, start().velocity.xy);
    let light = particle_step_2d(state, push.xy, wind.xy, 0.4, 0.5);
    let strong = particle_step_2d(state, push.xy, wind.xy, 4.0, 0.5);
    return vec4(
        near2(light.position, vec2f(0.899568257, -2.53512016)),
        near2(light.velocity, vec2f(-2.2598273, -1.13595194)),
        near2(strong.position, vec2f(1.58844096, -3.03218841)),
        near2(strong.velocity, vec2f(0.746236161, -2.62124634)),
    );
}

// With u = a = k = dt = 1, terminal velocity is 2. Starting from rest gives velocity 2
// (1 - 1/e) and position 2 - 2 (1 - 1/e) = 2/e.
@expects(true)
fn test_particle_step_from_rest() -> bool {
    let end = particle_step_2d(ParticleState_2d(vec2f(0.0), vec2f(0.0)), vec2f(1.0), vec2f(1.0), 1.0, 1.0);
    return near2(end.position, vec2f(0.735758882)) && near2(end.velocity, vec2f(1.26424112));
}

// Zero drag removes the wind's influence. At t = 0.5, position x + v t + a t^2 / 2 and
// velocity v + a t are both exact here.
@expects(array<f32, 6>(2.0, 1.0, 5.0, 0.0, -8.0, 3.0))
fn test_particle_step_without_drag_follows_parabola() -> array<f32, 6> {
    let state = ParticleState_3d(vec3f(1.0, 3.0, 4.0), vec3f(4.0, 0.0, 1.0));
    let end = particle_step_3d(state, vec3f(-8.0, -16.0, 4.0), vec3f(100.0), 0.0, 0.5);
    return array<f32, 6>(
        end.position.x,
        end.position.y,
        end.position.z,
        end.velocity.x,
        end.velocity.y,
        end.velocity.z,
    );
}

// Even strong drag and acceleration leave the initial state intact at dt = 0.
@expects(array<f32, 6>(1.0, -2.0, 0.5, 2.0, -1.0, 0.0))
fn test_particle_step_zero_time() -> array<f32, 6> {
    let end = particle_step_3d(start(), push, wind, 1000.0, 0.0);
    return array<f32, 6>(
        end.position.x,
        end.position.y,
        end.position.z,
        end.velocity.x,
        end.velocity.y,
        end.velocity.z,
    );
}

@expects(vec4f(2.0, 1.0, 0.0, -8.0))
fn test_particle_step_without_drag_follows_parabola_2d() -> vec4f {
    let state = ParticleState_2d(vec2f(1.0, 3.0), vec2f(4.0, 0.0));
    let end = particle_step_2d(state, vec2f(-8.0, -16.0), vec2f(100.0), 0.0, 0.5);
    return vec4f(end.position, end.velocity);
}

@expects(vec4f(1.0, -2.0, 2.0, -1.0))
fn test_particle_step_zero_time_2d() -> vec4f {
    let state = ParticleState_2d(start().position.xy, start().velocity.xy);
    let end = particle_step_2d(state, push.xy, wind.xy, 1000.0, 0.0);
    return vec4f(end.position, end.velocity);
}

// From rest the initial acceleration is 2^-30 * 2^30 = 1. After 1 s, position and
// velocity are just below 0.5 and 1 by less than 1e-9. In f32, evaluating 1 -
// exp(-2^-30) directly could lose the change entirely.
@expects(vec2(true))
fn test_particle_step_tiny_drag() -> vec2<bool> {
    let rate = 9.313225746154785e-10;
    let gale = 1073741824.0;
    let a = particle_step_2d(ParticleState_2d(vec2f(0.0), vec2f(0.0)), vec2f(0.0), vec2f(gale, 0.0), rate, 1.0);
    let b = particle_step_3d(ParticleState_3d(vec3f(0.0), vec3f(0.0)), vec3f(0.0), vec3f(0.0, 0.0, gale), rate, 1.0);
    return vec2(
        near2(a.position, vec2f(0.5, 0.0)) && near2(a.velocity, vec2f(1.0, 0.0)),
        near3(b.position, vec3f(0.0, 0.0, 0.5)) && near3(b.velocity, vec3f(0.0, 0.0, 1.0)),
    );
}

// With k = 2^26, each velocity component starts at 1 and decays to zero, giving
// displacement 1/k. With k = 2^20 and acceleration 1, each component approaches 1/k
// from 100. Both results are smaller than the f32 spacing at the respective starting
// values.
@expects(vec2(true))
fn test_particle_step_extreme_drag_3d() -> vec2<bool> {
    let coast = particle_step_3d(ParticleState_3d(vec3f(0.0), vec3f(1.0)), vec3f(0.0), vec3f(0.0), 67108864.0, 1.0);
    let fall = particle_step_3d(ParticleState_3d(vec3f(0.0), vec3f(100.0)), vec3f(1.0), vec3f(0.0), 1048576.0, 1.0);
    return vec2(
        approx_eq_abs_vec3f(coast.position * 67108864.0, vec3f(1.0), 1e-5),
        approx_eq_abs_vec3f(fall.velocity * 1048576.0, vec3f(1.0), 1e-5),
    );
}

@expects(vec2(true))
fn test_particle_step_extreme_drag_2d() -> vec2<bool> {
    let coast = particle_step_2d(ParticleState_2d(vec2f(0.0), vec2f(1.0)), vec2f(0.0), vec2f(0.0), 67108864.0, 1.0);
    let fall = particle_step_2d(ParticleState_2d(vec2f(0.0), vec2f(100.0)), vec2f(1.0), vec2f(0.0), 1048576.0, 1.0);
    return vec2(
        all(abs(coast.position * 67108864.0 - vec2f(1.0)) <= vec2f(1e-5)),
        all(abs(fall.velocity * 1048576.0 - vec2f(1.0)) <= vec2f(1e-5)),
    );
}

// For normal (0.6, 0.8, 0), rates 6 across and 0.5 along the plate put the two
// directions on opposite sides of the solver threshold. Reversing the normal should
// leave the falling plate's path unchanged.
@expects(vec4(true))
fn test_plate_step() -> vec4<bool> {
    let state = ParticleState_3d(vec3f(1.0, 2.0, 3.0), vec3f(1.0, -2.0, 0.5));
    let gravity = vec3f(0.0, -9.8, 0.0);
    let air = vec3f(2.0, 0.0, -1.0);
    let position = vec3f(1.87362097, 1.12222345, 3.14380774);
    let velocity = vec3f(3.13475009, -2.58569762, 0.22809613);

    let front = plate_step(state, gravity, air, vec3f(0.6, 0.8, 0.0), 6.0, 0.5, 0.4);
    let back = plate_step(state, gravity, air, vec3f(-0.6, -0.8, 0.0), 6.0, 0.5, 0.4);
    return vec4(
        near3(front.position, position),
        near3(front.velocity, velocity),
        near3(back.position, position),
        near3(back.velocity, velocity),
    );
}

// Without drag, velocity (2^28, 0, 0) keeps the height at 1. The two vertical
// displacements are about ±1.3e8, where f32 spacing is 8. Adding them separately to the
// height would erase it.
@expects(true)
fn test_plate_step_keeps_height_at_high_speed() -> bool {
    let state = ParticleState_3d(vec3f(0.0, 1.0, 0.0), vec3f(268435456.0, 0.0, 0.0));
    let end = plate_step(state, vec3f(0.0), vec3f(0.0), vec3f(0.6, 0.8, 0.0), 0.0, 0.0, 1.0);
    return end.position.y == 1.0 && abs(end.position.x - 268435456.0) <= 64.0;
}

// At 45 degrees, a push along the normal gives acceleration 1 on both x and y. Each
// reaches terminal velocity 2^-14 and travels about 2^12 * 2^-14 = 0.25.
@expects(true)
fn test_plate_step_keeps_terminal_velocity_when_tilted() -> bool {
    let state = ParticleState_3d(vec3f(0.0), vec3f(0.0));
    let push = vec3f(1.0, 1.0, 0.0);
    let normal = vec3f(0.70710677, 0.70710677, 0.0);
    let end = plate_step(state, push, vec3f(0.0), normal, 16384.0, 0.0, 4096.0);
    return near3(end.position, 0.25 * push) && near3(end.velocity * 16384.0, push);
}

// Check the initial position and velocity separately for zero time and a missing
// normal.
@expects(vec4(true))
fn test_plate_step_leaves_state_unchanged() -> vec4<bool> {
    let still = plate_step(start(), push, wind, vec3f(0.6, 0.8, 0.0), 6.0, 0.5, 0.0);
    let undirected = plate_step(start(), push, wind, vec3f(0.0), 6.0, 0.5, 1.0);
    return vec4(
        near3(still.position, vec3f(1.0, -2.0, 0.5)),
        near3(still.velocity, vec3f(2.0, -1.0, 0.0)),
        all(undirected.position == vec3f(1.0, -2.0, 0.5)),
        all(undirected.velocity == vec3f(2.0, -1.0, 0.0)),
    );
}

// Push the plate from rest along its normal with acceleration 1 and rate 2^14. There is
// no drag along the plate. Terminal velocity is 2^-14. Over 2^12 s the displacement is
// 2^-2 minus the initial transient of about 2^-28.
@expects(true)
fn test_plate_step_keeps_terminal_velocity() -> bool {
    let state = ParticleState_3d(vec3f(0.0), vec3f(0.0));
    let up = vec3f(0.0, 1.0, 0.0);
    let end = plate_step(state, up, vec3f(0.0), up, 16384.0, 0.0, 4096.0);
    return near3(end.position, vec3f(0.0, 0.25, 0.0)) && near3(end.velocity * 16384.0, up);
}

// The full step has drag_rate * dt = 0.8. Each half gives 0.4, so the methods differ
// but both paths should reach the same state within rounding.
@expects(vec2(true))
fn test_particle_step_can_be_split() -> vec2<bool> {
    let whole = particle_step_3d(start(), push, wind, 1.6, 0.5);
    let half = particle_step_3d(start(), push, wind, 1.6, 0.25);
    let halves = particle_step_3d(half, push, wind, 1.6, 0.25);
    return vec2(near3(halves.position, whole.position), near3(halves.velocity, whole.velocity));
}

// Multiplying rate by velocity first would give 1e40 and overflow f32. The step has
// drag_rate * dt = 0.1, so each component retains exp(-0.1) ≈ 0.904837418 of its
// initial value.
@expects(vec2(true))
fn test_particle_step_avoids_overflow() -> vec2<bool> {
    let a = particle_step_2d(ParticleState_2d(vec2f(0.0), vec2f(1e30)), vec2f(0.0), vec2f(0.0), 1e10, 1e-11);
    let b = particle_step_3d(ParticleState_3d(vec3f(0.0), vec3f(1e30)), vec3f(0.0), vec3f(0.0), 1e10, 1e-11);
    return vec2(
        near2(a.velocity * 1e-30, vec2f(0.904837418)),
        near3(b.velocity * 1e-30, vec3f(0.904837418)),
    );
}

// In still air without gravity, the normal speed falls effectively to zero and the
// plate travels 50 / 1000 = 0.05 in that direction. Along the plate the speed falls
// from 3 to 3 exp(-0.5) ≈ 1.81959198 and the distance is 3 (1 - exp(-0.5)) / 0.5 ≈
// 2.36081604.
@expects(true)
fn test_plate_step_is_stable_at_long_steps() -> bool {
    let state = ParticleState_3d(vec3f(0.0), vec3f(3.0, 50.0, 0.0));
    let end = plate_step(state, vec3f(0.0), vec3f(0.0), vec3f(0.0, 1.0, 0.0), 1000.0, 0.5, 1.0);
    return near3(end.velocity, vec3f(1.81959198, 0.0, 0.0)) && near3(end.position, vec3f(2.36081604, 0.05, 0.0));
}
