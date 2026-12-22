//! Simulate a point that springs back to a fixed rest position.
//!
//! Track its offset from rest and its velocity. To push it with wind or another
//! external force, supply a constant acceleration for each step. The exact solution
//! keeps the motion stable even for stiff springs and long frames.
//!
//! ```wesl
//! import gale_physics::dynamics::spring::{anchored_spring_step_vec2f, spring_from_stiffness};
//! import nibe_gpu::animation::spring::SpringState_vec2f;
//!
//! // Let the wind push a lantern away from its resting place below a hook.
//! fn sway(lantern: SpringState_vec2f, wind_acceleration: vec2f, dt: f32) -> SpringState_vec2f {
//!     let spring = spring_from_stiffness(24.0, 2.5, 1.0);
//!     return anchored_spring_step_vec2f(lantern, wind_acceleration, spring, dt);
//! }
//! ```
//!
//! ### Units
//!
//! Use seconds for time and the same length unit for offsets, velocities and
//! accelerations.
//!
//! ### Limits
//!
//! Typical scenes are well within these limits. The ranges include both endpoints.
//!
//! - `omega` must be between 2^-60 and 2^60 and `damping_ratio` between 0 and 2^60.
//! - For nonzero `dt`, `omega * dt` must be between 2^-60 and 2^16.
//! - The magnitudes of the offset, `velocity / omega` and
//!   `acceleration / (omega * omega)` must each stay below 2^120 both before and after
//!   multiplication by `omega`.
//!
//! On any axis where `acceleration / (omega * omega)` has magnitude below 2^-126, the
//! acceleration may have no effect.
//!
//! Rounding at each step can slowly add or remove energy when damping is zero or very
//! small. Use some damping for long simulations.

import nibe_gpu::animation::spring::{
    SpringState_vec2f,
    SpringState_vec3f,
    damped_spring_vec2f,
    damped_spring_vec3f
};

/// Spring settings that let you specify motion without supplying a mass.
public struct SpringParams {
    /// Angular frequency without damping, in radians per second. Must be positive.
    /// Increase it for a stiffer spring that moves faster.
    omega: f32,
    /// Controls how the spring settles. Must be nonnegative. At 0 the spring keeps
    /// swinging. Between 0 and 1 the swings die away. At 1 the spring returns as
    /// quickly as possible without oscillating. Above 1 it returns more slowly.
    damping_ratio: f32,
}

/// Returns `SpringParams` for a mass attached to a spring.
///
/// Both `mass` and `stiffness` must be positive. Stiffness is the restoring force per
/// unit of displacement. Set `damping` to the resisting force per unit of velocity,
/// zero or greater. Use seconds for time and consistent units for everything else,
/// for example newtons, metres and kilograms.
///
/// Before stepping, check that the damping ratio
/// `damping / (2 * sqrt(stiffness * mass))` is at most 2^60.
@must_use
public fn spring_from_stiffness(stiffness: f32, damping: f32, mass: f32) -> SpringParams {
    let omega = sqrt(stiffness / mass);
    return SpringParams(omega, damping / (2.0 * mass * omega));
}

/// Returns the spring's offset and velocity after `dt` seconds. Each axis moves
/// independently. Pass the offset from rest as `state.position` and its rate of change
/// as `state.velocity`.
///
/// Set `acceleration` to the external force divided by mass, in length units per second
/// squared. The force stays constant throughout the step, even for long steps. It
/// shifts the balance point to `acceleration / (omega * omega)`. With damping the
/// spring settles there. Without damping it oscillates around that point.
///
/// `dt` must be nonnegative. Zero returns `state`. See the module limits. Accuracy
/// matches `nibe_gpu::animation::spring::damped_spring_vec2f`.
@must_use
public fn anchored_spring_step_vec2f(
    state: SpringState_vec2f,
    acceleration: vec2f,
    spring: SpringParams,
    dt: f32,
) -> SpringState_vec2f {
    // Use the shifted balance point as the spring's target.
    let goal = acceleration / (spring.omega * spring.omega);
    return damped_spring_vec2f(state.position, state.velocity, goal, spring.omega, spring.damping_ratio, dt);
}

/// Returns the spring's offset and velocity after `dt` seconds. Each axis moves
/// independently. Pass the offset from rest as `state.position` and its rate of change
/// as `state.velocity`.
///
/// Set `acceleration` to the external force divided by mass, in length units per second
/// squared. The force stays constant throughout the step, even for long steps. It
/// shifts the balance point to `acceleration / (omega * omega)`. With damping the
/// spring settles there. Without damping it oscillates around that point.
///
/// `dt` must be nonnegative. Zero returns `state`. See the module limits. Accuracy
/// matches `nibe_gpu::animation::spring::damped_spring_vec3f`.
@must_use
public fn anchored_spring_step_vec3f(
    state: SpringState_vec3f,
    acceleration: vec3f,
    spring: SpringParams,
    dt: f32,
) -> SpringState_vec3f {
    // Use the shifted balance point as the spring's target.
    let goal = acceleration / (spring.omega * spring.omega);
    return damped_spring_vec3f(state.position, state.velocity, goal, spring.omega, spring.damping_ratio, dt);
}
