//! Solve constraints such as fixed lengths by moving points directly.
//!
//! Use this module to write a constraint, or choose one from
//! `gale_physics::constraints`. A constraint measures an error, such as the extra
//! length of a stretched link. Extended position-based dynamics (XPBD) moves points
//! to reduce the error. You then calculate their velocities from their changes in
//! position.
//!
//! ```wesl
//! import gale_physics::solvers::xpbd::xpbd_multiplier_change_f32;
//!
//! // Pull a point back towards the height y = 0 like a soft spring.
//! fn settle(position: vec3f, inverse_mass: f32, dt: f32) -> vec3f {
//!     // The error is the height. Moving up increases it at a rate of 1.
//!     let gradient = vec3f(0.0, 1.0, 0.0);
//!     let change = xpbd_multiplier_change_f32(position.y, inverse_mass, 0.001, 0.0, dt);
//!     return position + inverse_mass * change * gradient;
//! }
//! ```
//!
//! ### Write a constraint
//!
//! 1. Compute the error and each point's gradient. The gradient points in the
//!    direction that increases the error fastest. Its length tells you how fast the
//!    error grows per unit of movement.
//! 2. Add up `inverse_mass * dot(gradient, gradient)` over the points to get
//!    `weight_sum`. Use an inverse mass of zero for a point that must not move.
//! 3. Call this module for the multiplier change, then move each point by
//!    `inverse_mass * change * gradient`.
//!
//! Some constraints act in only one direction. For example, a string can pull but
//! cannot push. For a single solve, skip the constraint while the limit is satisfied.
//! For repeated solves in one step, restrict the change so the running total cannot
//! change sign. Apply only that restricted change.
//!
//! ### Use constraints in a time step
//!
//! 1. Remember each point's position. Update its velocity for gravity, wind and drag,
//!    then move it by `velocity * dt`.
//! 2. Solve the constraints.
//! 3. Set the velocity to the new position minus the remembered one, divided by `dt`. For
//!    points that can touch a surface, `gale_physics::collision::contact::contact_project_3d` does this
//!    and handles the contact.
//!
//! ### Stiffness
//!
//! Compliance is the inverse of stiffness. Zero makes the constraint rigid. When the
//! error is a length, compliance measures how far the constraint yields per unit of
//! force.
//!
//! For positive compliance, an error of `value` stores energy
//! `value * value / (2 * compliance)`. The force on a point is
//! `multiplier * gradient / (dt * dt)`. Use the total multiplier for the step.
//!
//! Compliance means the same for any `dt`, but solving once leaves some extra stretch
//! where many constraints meet, as in a rope. Shorter steps reduce it.
//!
//! ### Steps and iterations
//!
//! Solve each constraint once per step with a `multiplier` of zero, and take several short
//! steps per frame. Pass the length of the short step as `dt`, not of the frame. To repeat
//! the solve within one step instead, start each constraint's multiplier at zero, pass the
//! running total each time and add the returned change to it. Without the total, a soft
//! constraint gets stiffer with every repeat.
//!
//! ### Limits
//!
//! - `compliance / (dt * dt)` must be zero or between 2^-100 and 2^100. Its product
//!   with the multiplier must stay below 2^120 in magnitude.
//! - The magnitude of the multiplier change must stay below 2^120. Changes smaller
//!   than 2^-126 in magnitude can become zero.
//! - For a single solve with positive `weight_sum`, the magnitude of the multiplier
//!   change is at most the magnitude of the error divided by `weight_sum`.
//!
//! Corrected positions are accurate to the spacing of `f32` values at the largest
//! coordinate or error involved. Pulling a point back over a very long distance therefore
//! lands only near the target.

/// Returns the change in the multiplier for a constraint with a single error value,
/// such as a change in length. Move each point by `inverse_mass * change * gradient`.
///
/// - `value` is the error, in length units for a distance.
/// - `weight_sum` is the sum of `inverse_mass * dot(gradient, gradient)` over the points.
///   It must be nonnegative. If it is zero, no point can move and the result is zero.
/// - `compliance` is the nonnegative inverse stiffness.
/// - `multiplier` is the total change so far in this step, or zero to solve once.
/// - `dt` is the length of the step in seconds and must be positive.
@must_use
public fn xpbd_multiplier_change_f32(
    value: f32,
    weight_sum: f32,
    compliance: f32,
    multiplier: f32,
    dt: f32,
) -> f32 {
    if weight_sum <= 0.0 {
        return 0.0;
    }
    let softness = compliance / (dt * dt);
    return -(value + softness * multiplier) / (weight_sum + softness);
}

/// Returns the change in the multiplier for a vector error, such as the offset from a
/// target position. Each component gives the change along one axis.
///
/// Use this when each point's gradient is a single number that applies to all three axes.
/// For an offset from a target it is 1. Move each point by
/// `inverse_mass * change * gradient`.
///
/// - `value` is the error, in length units for an offset.
/// - `weight_sum` is the sum of `inverse_mass * gradient * gradient` over the points. It
///   must be nonnegative. If it is zero, no point can move and the result is zero.
/// - `compliance` is the nonnegative inverse stiffness.
/// - `multiplier` is the total change so far in this step, or zero to solve once.
/// - `dt` is the length of the step in seconds and must be positive.
@must_use
public fn xpbd_multiplier_change_vec3f(
    value: vec3f,
    weight_sum: f32,
    compliance: f32,
    multiplier: vec3f,
    dt: f32,
) -> vec3f {
    if weight_sum <= 0.0 {
        return vec3f(0.0);
    }
    let softness = compliance / (dt * dt);
    return -(value + softness * multiplier) / (weight_sum + softness);
}
