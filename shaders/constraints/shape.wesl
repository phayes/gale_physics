//! Make a plant or branch spring back to its original shape.
//!
//! Think of a stem and a twig joined at `b`. The stem runs from `a` to `b` (the
//! parent) and the twig from `b` to `c` (the child). As the stem bends, the twig's
//! target direction turns with it. The constraint tries to restore the twig's
//! original length and direction relative to the stem. The twig also pushes back on
//! the stem.
//!
//! ```wesl
//! import gale_physics::constraints::bend::PointTriple_3d;
//! import gale_physics::constraints::shape::{ShapeRest_3d, shape_xpbd_3d};
//!
//! // Restore a side twig on an upright stem. The stem's lower end is fixed.
//! fn restore(points: PointTriple_3d, dt: f32) -> PointTriple_3d {
//!     let rest = ShapeRest_3d(vec3f(0.0, 0.2, 0.0), vec3f(0.1, 0.05, 0.0));
//!     return shape_xpbd_3d(points, vec3f(0.0, 100.0, 100.0), rest, 0.001, dt);
//! }
//! ```
//!
//! For the first segment of a plant, which has no parent, use a fixed point below the
//! root as `a`. Move that point to tilt the whole plant.
//!
//! See `gale_physics::solvers::xpbd` for compliance and for how constraints fit into a
//! time step. Constraints that share a point must be solved one after the other, not at
//! the same time.
//!
//! ### Limits
//!
//! - On a plant with many branches, solving the constraints once per step and always in the
//!   same order can add energy, until the plant shakes itself apart. Use
//!   `gale_physics::effects::rigged_tree` for trees and bushes.
//! - Twist is ignored. If a plant turns about its own axis, its side branches do not turn
//!   with it correctly.
//! - When the parent points almost opposite to its rest direction, a small movement can
//!   swing its children to the other side.
//! - Nothing here keeps the parent's length. If `b` and `c` are both pinned out of place,
//!   a free `a` can move further away with every solve. Hold the parent with its own shape
//!   or distance constraint.

import gale_physics::constraints::bend::PointTriple_3d;
import gale_physics::solvers::xpbd::xpbd_multiplier_change_f32;
import nibe_gpu::math::vector::{length_squared_vec3f, normalize_or_zero_vec3f};
import nibe_gpu::transforms::quaternion::{quat_from_to, quat_rotate};

/// The two segments at rest. Measure both offsets in the same orientation, for
/// example in the original plant model.
public struct ShapeRest_3d {
    /// The parent segment, `b - a`. Only its direction matters.
    parent: vec3f,
    /// The child segment, `c - b`.
    child: vec3f,
}

/// Returns the vector from the child's target position to its current tip `c`. The
/// target is the child's rest offset rotated with the parent and added to `b`.
///
/// If the parent is shorter than about 4.4e-16 now or at rest, its direction is
/// unknown. The target is then `b + rest.child` without rotation.
@must_use
public fn shape_error_3d(points: PointTriple_3d, rest: ShapeRest_3d) -> vec3f {
    let rest_direction = normalize_or_zero_vec3f(rest.parent);
    let direction = normalize_or_zero_vec3f(points.b - points.a);
    return (points.c - points.b) - turned_offset(rest_direction, direction, rest.child);
}

/// Returns the energy stored when the child moves away from its target. It equals the
/// squared length of `shape_error_3d` divided by `2 * compliance`.
///
/// Use it to check or compare solvers. `compliance` is the length the child gives per unit
/// of force, and must be positive. The energy itself must stay below 2^127.
@must_use
public fn shape_energy_3d(points: PointTriple_3d, rest: ShapeRest_3d, compliance: f32) -> f32 {
    return length_squared_vec3f(shape_error_3d(points, rest)) / (2.0 * compliance);
}

/// Returns the three positions after one correction towards the child's target. Solve
/// each child once per step.
///
/// - `inverse_masses` holds one divided by the mass of `a`, `b` and `c`, in that order.
///   Zero pins a point, which then keeps its exact position.
/// - `compliance` is the length the child gives per unit of force. With zero, one solve
///   removes a small error almost completely. A large error takes several solves and can
///   grow in the first.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// The points keep their centre of mass, unless one is pinned. If all are pinned, or `c`
/// is within about 4.4e-16 of its place, the result is `points`. To turn the parent, one
/// solve moves its ends by at most its own length. On top of that, `b` follows the child.
/// The limits in `gale_physics::solvers::xpbd` apply. The parent segment should be at
/// least a millionth as long as the child.
@must_use
public fn shape_xpbd_3d(
    points: PointTriple_3d,
    inverse_masses: vec3f,
    rest: ShapeRest_3d,
    compliance: f32,
    dt: f32,
) -> PointTriple_3d {
    let error = shape_error_3d(points, rest);
    let away = normalize_or_zero_vec3f(error);

    // Moving `c` changes the error directly. Moving `a` or `b` also turns the target.
    let target_offset = (points.c - points.b) - error;
    let turning = turning_gradient(rest.parent, points.b - points.a, target_offset, away);
    let gradient_b = -away - turning;

    var weight_sum = inverse_masses.x * length_squared_vec3f(turning)
        + inverse_masses.y * length_squared_vec3f(gradient_b)
        + inverse_masses.z * length_squared_vec3f(away);

    // The gradient estimates only small turns. A nearly zero gradient can produce a
    // very large correction. Increase the weight to limit the movement from turning
    // to the parent's length.
    let value = length(error);
    let reach = distance(points.a, points.b);
    if reach > 0.0 {
        let turn_rate = length(turning) * (inverse_masses.x + inverse_masses.y);
        weight_sum = max(weight_sum, turn_rate * (value / reach));
    }

    let change = xpbd_multiplier_change_f32(value, weight_sum, compliance, 0.0, dt);
    return PointTriple_3d(
        points.a + turning * (change * inverse_masses.x),
        points.b + gradient_b * (change * inverse_masses.y),
        points.c + away * (change * inverse_masses.z),
    );
}

// Returns `offset` after the shortest rotation between two directions. Either direction
// may be zero, which means no rotation.
fn turned_offset(rest_direction: vec3f, direction: vec3f, offset: vec3f) -> vec3f {
    if all(rest_direction == vec3f(0.0)) || all(direction == vec3f(0.0)) {
        return offset;
    }
    return quat_rotate(quat_from_to(rest_direction, direction), offset);
}

// Returns the gradient of `dot(away, target_offset)` with respect to `b` from turning
// the parent alone. Moving `a` has the opposite effect.
fn turning_gradient(rest_parent: vec3f, parent: vec3f, target_offset: vec3f, away: vec3f) -> vec3f {
    let rest_direction = normalize_or_zero_vec3f(rest_parent);
    let direction = normalize_or_zero_vec3f(parent);
    if all(rest_direction == vec3f(0.0)) || all(direction == vec3f(0.0)) {
        return vec3f(0.0);
    }

    // Turning the parent by a small angle about an axis moves the target around it.
    let torque = cross(target_offset, away);
    var gradient = cross(torque, direction);

    // The shortest rotation also twists slightly about the parent as it changes. Its rate
    // has no limit near the opposite direction, so leave it out within 0.001 radians.
    let halfway = rest_direction + direction;
    let halfway_squared = length_squared_vec3f(halfway);
    if halfway_squared > 1e-6 {
        gradient -= cross(rest_direction, halfway) * (2.0 / halfway_squared * dot(direction, torque));
    }
    return gradient / length(parent);
}
