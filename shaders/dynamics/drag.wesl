//! Estimate drag for fast objects such as sparks, raindrops and balls.
//!
//! A constant drag rate in `gale_physics::dynamics::particle` suits small or slow
//! particles such as dust. For drag that grows with speed squared, recompute the rate
//! at the start of each step.
//!
//! ```wesl
//! import gale_physics::dynamics::drag::quadratic_drag_rate_3d;
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//!
//! // Use the spark's speed relative to the wind to set drag for this step.
//! fn fly(spark: ParticleState_3d, wind: vec3f, dt: f32) -> ParticleState_3d {
//!     let rate = quadratic_drag_rate_3d(spark.velocity - wind, 0.3);
//!     return particle_step_3d(spark, vec3f(0.0, -9.8, 0.0), wind, rate, dt);
//! }
//! ```
//!
//! The rate matches the initial speed and stays fixed throughout the step. Speed stays
//! bounded even for long steps, but a slowing object can lose too much speed. An
//! accelerating object can overshoot its terminal speed and oscillate around it.
//!
//! For small errors, choose `dt` so both `rate * dt` and
//! `coefficient * length(acceleration) * dt * dt` stay well below 1.

/// Returns the drag rate per second at the current relative speed. The rate is
/// `coefficient * length(relative_velocity)`, so it vanishes when the object moves
/// with the medium.
///
/// Subtract the air or water velocity from the object's velocity to get
/// `relative_velocity` in length units per second.
///
/// `coefficient` is the deceleration due to drag divided by relative speed squared. It
/// must be nonnegative and has units of inverse length. For a physical object use
/// `0.5 * density * drag_coefficient * area / mass`. Use the medium's density and
/// measure density and area with the same length unit as velocity.
@must_use
public fn quadratic_drag_rate_2d(relative_velocity: vec2f, coefficient: f32) -> f32 {
    return coefficient * length(relative_velocity);
}

/// Returns the drag rate per second at the current relative speed. The rate is
/// `coefficient * length(relative_velocity)`, so it vanishes when the object moves
/// with the medium.
///
/// Subtract the air or water velocity from the object's velocity to get
/// `relative_velocity` in length units per second.
///
/// `coefficient` is the deceleration due to drag divided by relative speed squared. It
/// must be nonnegative and has units of inverse length. For a physical object use
/// `0.5 * density * drag_coefficient * area / mass`. Use the medium's density and
/// measure density and area with the same length unit as velocity.
@must_use
public fn quadratic_drag_rate_3d(relative_velocity: vec3f, coefficient: f32) -> f32 {
    return coefficient * length(relative_velocity);
}
