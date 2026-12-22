//! Keep two points a set distance apart, as in a rope, a hair or the threads of cloth.
//!
//! A stretched link pulls its ends together. A compressed link pushes them apart.
//! Compliance controls how much the length changes under load. See
//! `gale_physics::solvers::xpbd` for how to use compliance and solve constraints in a
//! time step.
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

/// The stretch or compression of a link and the direction along it.
public struct DistanceError_3d {
    /// Current distance minus rest length. Positive when stretched and negative when
    /// compressed.
    value: f32,
    /// Unit vector from `a` to `b`, or zero if the points are too close to tell.
    /// Moving `b` along it lengthens the link. Moving `a` along it shortens the link.
    direction: vec3f,
}

/// Returns the distance between the points minus `rest_length`, along with the
/// direction from `a` to `b`. Use the same unit for all lengths.
///
/// If the points are closer than about 4.4e-16, `direction` is zero.
@must_use
public fn distance_error_3d(points: PointPair_3d, rest_length: f32) -> DistanceError_3d {
    let offset = points.b - points.a;
    return DistanceError_3d(length(offset) - rest_length, normalize_or_zero_vec3f(offset));
}

/// Returns the energy stored in a stretched or compressed link. For a change in
/// length of `value`, the energy is `value * value / (2 * compliance)`.
///
/// Use it to check or compare solvers. `rest_length` is a nonnegative length.
/// `compliance` is the length the link gives per unit of force, and must be positive. The
/// energy itself must stay below 2^127.
@must_use
public fn distance_energy_3d(points: PointPair_3d, rest_length: f32, compliance: f32) -> f32 {
    let value = distance(points.a, points.b) - rest_length;
    return value * value / (2.0 * compliance);
}

/// Returns the corrected positions as the link approaches `rest_length`. Solve each
/// link once per step.
///
/// - `inverse_masses` holds one divided by the mass of `a`, then of `b`. The lighter
///   point moves further. Zero pins a point, which then keeps its exact position.
/// - `rest_length` is a nonnegative length.
/// - `compliance` is the length the link gives per unit of force. Zero restores the rest
///   length completely.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// The points move along the line between them. Their centre of mass stays fixed
/// unless one point is pinned. If both are pinned or the points are too close to
/// determine a direction, the result is `points`. The limits in
/// `gale_physics::solvers::xpbd` apply.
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
