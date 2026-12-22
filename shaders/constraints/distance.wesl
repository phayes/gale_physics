//! Keep two points a set distance apart, as in a rope, a hair or the threads of cloth.
//!
//! The link pulls when it is too long and pushes when it is too short. Compliance sets
//! how much it gives. See `gale_physics::solvers::xpbd` for compliance and for how
//! constraints fit into a time step.
//!
//! ```wesl
//! import gale_physics::constraints::distance::{PointPair_3d, distance_xpbd_3d};
//!
//! // Hang a 0.1 kg weight (inverse mass 10) from a fixed hook on a 1 m elastic cord.
//! // At rest the cord stretches by its compliance times the weight's force, about 1 mm.
//! fn hang(hook: vec3f, weight: vec3f, dt: f32) -> vec3f {
//!     return distance_xpbd_3d(PointPair_3d(hook, weight), vec2f(0.0, 10.0), 1.0, 0.001, dt).b;
//! }
//! ```
//!
//! ### Solve many links
//!
//! Links that share a point must be solved one after the other, not at the same time.
//! Along a rope, solve every second link, then the rest. `gale_physics::effects::rope`
//! does this for a whole rope.

import gale_physics::solvers::xpbd::xpbd_multiplier_change_f32;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;

/// The positions of two linked points.
public struct PointPair_3d {
    /// Position of the first point.
    a: vec3f,
    /// Position of the second point.
    b: vec3f,
}

/// How far a link is from its rest length.
public struct DistanceError_3d {
    /// Current distance minus rest length. Positive when stretched and negative when
    /// compressed.
    value: f32,
    /// Unit vector from `a` to `b`, or zero if the points are too close to tell.
    /// Moving `b` along it lengthens the link. Moving `a` along it shortens the link.
    direction: vec3f,
}

/// Returns how far the points are from `rest_length` apart, and the direction between
/// them. All lengths share one unit.
///
/// Points closer than about 4.4e-16 have no usable direction. The result then has a zero
/// `direction`.
@must_use
public fn distance_error_3d(points: PointPair_3d, rest_length: f32) -> DistanceError_3d {
    let offset = points.b - points.a;
    return DistanceError_3d(length(offset) - rest_length, normalize_or_zero_vec3f(offset));
}

/// Returns the energy stored in a stretched or compressed link, as in a spring:
/// `value * value / (2 * compliance)`, with `value` the change in length.
///
/// Use it to check or compare solvers. `rest_length` is a nonnegative length.
/// `compliance` is the length the link gives per unit of force, and must be positive. The
/// energy itself must stay below 2^127.
@must_use
public fn distance_energy_3d(points: PointPair_3d, rest_length: f32, compliance: f32) -> f32 {
    let value = distance(points.a, points.b) - rest_length;
    return value * value / (2.0 * compliance);
}

/// Returns the positions after moving both points towards `rest_length` apart. Solve
/// each link once per step.
///
/// - `inverse_masses` holds one divided by the mass of `a`, then of `b`. The lighter
///   point moves further. Zero pins a point, which then keeps its exact position.
/// - `rest_length` is a nonnegative length.
/// - `compliance` is the length the link gives per unit of force. Zero restores the rest
///   length completely.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// The points move along the line between them and keep their centre of mass, unless one
/// is pinned. If they are too close to have a direction, or both pinned, the result is
/// `points`. The limits in `gale_physics::solvers::xpbd` apply.
@must_use
public fn distance_xpbd_3d(
    points: PointPair_3d,
    inverse_masses: vec2f,
    rest_length: f32,
    compliance: f32,
    dt: f32,
) -> PointPair_3d {
    let error = distance_error_3d(points, rest_length);
    let weight_sum = inverse_masses.x + inverse_masses.y;
    let change = xpbd_multiplier_change_f32(error.value, weight_sum, compliance, 0.0, dt);

    // The error grows as `b` moves along the direction and `a` moves against it.
    let movement = error.direction * change;
    return PointPair_3d(
        points.a - movement * inverse_masses.x,
        points.b + movement * inverse_masses.y,
    );
}
