//! Simulate objects that keep their shape as they move and turn, such as planks and signs.
//!
//! A rigid body's pose tells you where it is and which way it faces. Its velocity and spin
//! tell you how that pose is changing. At each step, add up the forces and their turning
//! effects, then call `rigid_step_3d` once for the body.
//!
//! ```wesl
//! import gale_physics::dynamics::rigid_body::{RigidBody_3d, RigidState_3d, rigid_force_at_3d, rigid_step_3d};
//! import nibe_gpu::transforms::quaternion::quat_rotate;
//!
//! // The plank measures 2 by 0.1 by 0.3 m and has a mass of 30 kg.
//! const plank = RigidBody_3d(1.0 / vec3f(0.25, 10.225, 10.025), 1.0 / 30.0);
//!
//! // Let the plank fall as the wind pushes its right end with a force of 5 N.
//! fn fall(state: RigidState_3d, dt: f32) -> RigidState_3d {
//!     let end = quat_rotate(state.pose.orientation, vec3f(1.0, 0.0, 0.0));
//!     let wind = rigid_force_at_3d(end, vec3f(0.0, 0.0, 5.0));
//!     return rigid_step_3d(state, plank, wind, vec3f(0.0, -9.81, 0.0), dt);
//! }
//! ```
//!
//! To start at rest with the body's axes aligned with the scene's axes, use
//! `RigidState_3d(RigidPose_3d(position, vec4f(0.0, 0.0, 0.0, 1.0)), vec3f(0.0), vec3f(0.0))`.
//!
//! Choose one unit of length and one of mass. Use them throughout with seconds and radians.
//! With metres and kilograms, forces are in newtons.
//!
//! Coordinates are right-handed. The scene's axes stay fixed. The body's own axes turn with
//! it and meet at its centre of mass, the point where it would balance.
//! To find the velocity of a point on the body, use
//! `gale_physics::collision::surface::rigid_point_velocity_3d`.
//!
//! ### Hold bodies together
//!
//! A joint or rope limits how a body can move. This limit is called a constraint.
//! To enforce it with `gale_physics::solvers::xpbd`, follow these steps.
//!
//! 1. Call `rigid_step_3d` to predict where the body would move freely.
//! 2. Measure how far the body has moved past the limit. Use `rigid_inverse_mass_at_3d`
//!    in place of a point's inverse mass so the solver accounts for turning.
//! 3. Correct the pose with `rigid_push_3d` for a push or `rigid_turn_3d` for a twist.
//! 4. Call `rigid_correct_3d` once after all corrections to update velocity and spin.
//!
//! Here a hook holds the middle of a sign's upper edge. Measure `edge` from the centre of
//! mass along the sign's axes and give `hook` as a position in the scene.
//!
//! ```wesl
//! import gale_physics::constraints::distance::{PointPair_3d, distance_error_3d};
//! import gale_physics::dynamics::rigid_body::{
//!     RigidBody_3d,
//!     RigidLoad_3d,
//!     RigidState_3d,
//!     rigid_correct_3d,
//!     rigid_inverse_mass_at_3d,
//!     rigid_push_3d,
//!     rigid_step_3d
//! };
//! import gale_physics::solvers::xpbd::xpbd_multiplier_change_f32;
//! import nibe_gpu::transforms::quaternion::quat_rotate;
//!
//! // Let the sign swing from a fixed hook.
//! fn swing(state: RigidState_3d, board: RigidBody_3d, edge: vec3f, hook: vec3f, dt: f32) -> RigidState_3d {
//!     let moved = rigid_step_3d(state, board, RigidLoad_3d(), vec3f(0.0, -9.81, 0.0), dt);
//!
//!     // Measure the gap from the hook to the sign after gravity moves it.
//!     let offset = quat_rotate(moved.pose.orientation, edge);
//!     let gap = distance_error_3d(PointPair_3d(hook, moved.pose.position + offset), 0.0);
//!
//!     // Push the upper edge towards the hook and update the sign's motion.
//!     let weight = rigid_inverse_mass_at_3d(moved.pose, board, offset, gap.direction);
//!     let change = xpbd_multiplier_change_f32(gap.value, weight, 0.0, 0.0, dt);
//!     let pose = rigid_push_3d(moved.pose, board, offset, change * gap.direction);
//!     return rigid_correct_3d(moved, pose, dt);
//! }
//! ```
//!
//! For a constraint between two bodies, add their inverse masses at the attachment points
//! and apply opposite pushes. To close a joint more tightly, use
//! `rigid_inverse_mass_matrix_3d` to correct the gap along all three axes at once.
//!
//! ### Choose the step
//!
//! Choose `dt` so the turn per step, `length(spin) * dt`, stays below all applicable limits.
//! Include any spin added during the step by torque, the turning effect of a force.
//!
//! - Keep the turn below a quarter of a radian.
//! - For a long, thin body, keep the turn in radians below 0.8 times the ratio of thickness
//!   to length.
//! - In general, keep it below `0.7 * sqrt(smallest / largest)` radians. Use the smallest
//!   and largest of the body's three moments of inertia. Each moment measures how much the
//!   body resists a change in spin about one of its axes.
//!
//! These limits apply to moments of inertia that a real body can have. No moment may exceed
//! the sum of the other two. Keep this rule even if you adjust a moment to steady the body.
//!
//! Within these limits, the energy of a freely tumbling body changes by less than about 1%
//! in 1200 steps. This holds for bodies up to 100 times as long as they are thick.
//! Shorter steps help only up to a point.
//! Rounding alone can change the energy by about 1% in 5000 steps. Far above the step limits,
//! the energy can grow out of control.
//!
//! ### Limits
//!
//! - Keep bodies near the origin. When `rigid_correct_3d` divides a position change by `dt`,
//!   it also divides any rounding error by `dt`. At 1000 m from the origin with steps of
//!   1/480 s, velocity changes in jumps of 0.03 m/s.
//! - Keep magnitudes below 2^60 and, unless zero, above 2^-60. This applies to all inputs
//!   and to the resulting torques, turns, velocities, momenta and inverse masses. It also
//!   applies to the cross product of an offset and a direction.

import nibe_gpu::transforms::quaternion::{
    quat_apply_rotation_vector,
    quat_conjugate,
    quat_from_rotation_vector,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_to_mat3,
    quat_to_rotation_vector
};

/// A body's position and orientation in the scene.
public struct RigidPose_3d {
    /// Position of the centre of mass in the scene's length units.
    position: vec3f,
    /// A unit quaternion that rotates vectors from the body's axes to the scene's axes.
    /// Use `vec4f(0.0, 0.0, 0.0, 1.0)` when the two sets of axes line up.
    orientation: vec4f,
}

/// A body's pose and motion at one instant. Each state occupies 64 bytes in a buffer.
public struct RigidState_3d {
    /// The body's position and orientation in the scene.
    pose: RigidPose_3d,
    /// Velocity of the centre of mass along the scene's axes, in length units per second.
    velocity: vec3f,
    /// Points along the rotation axis in the scene. Its length is the speed in radians per
    /// second. Point your right thumb along `spin` and your fingers curl the way the body turns.
    spin: vec3f,
}

/// How readily forces change a body's velocity and spin.
///
/// Set both fields to zero for a body that no force can push or turn, such as the ground.
/// It keeps its existing velocity and spin. Set those to zero too if it must stay still.
public struct RigidBody_3d {
    /// One divided by the moment of inertia about each of the body's own axes. A larger
    /// moment means it takes more torque to change the spin at the same rate. Measure
    /// each moment in mass times length squared.
    ///
    /// The body's axes must be its principal axes, the directions about which it can spin
    /// steadily without torque. For a uniform box, use axes parallel to its edges. For a
    /// uniform cylinder, use its central axis and two perpendicular axes across it.
    ///
    /// For a uniform solid box with side lengths `s`, the moment about x is
    /// `mass / 12 * (s.y * s.y + s.z * s.z)`. For each other axis, use the two side
    /// lengths perpendicular to it.
    ///
    /// All three inverse moments must be positive or all three must be zero. Use zero
    /// to prevent torque from changing the spin.
    inverse_inertia: vec3f,
    /// One divided by the mass. Use zero to prevent pushes from moving the centre of mass.
    inverse_mass: f32,
}

/// A force and its turning effect, called torque. Express both along the scene's axes.
public struct RigidLoad_3d {
    /// The push on the body, in mass times length per second squared.
    force: vec3f,
    /// The turning effect about the centre of mass, in force times length.
    torque: vec3f,
}

/// Returns the position in the scene of a point fixed to the body.
/// Measure `point` from the centre of mass along the body's own axes, in length units.
@must_use
public fn rigid_point_position_3d(pose: RigidPose_3d, point: vec3f) -> vec3f {
    return pose.position + quat_rotate(pose.orientation, point);
}

/// Returns `force` and the torque it produces about the centre of mass.
///
/// Give both vectors along the scene's axes. Measure `offset` from the centre of mass to
/// where the force acts. A force applied at the centre produces no torque.
@must_use
public fn rigid_force_at_3d(offset: vec3f, force: vec3f) -> RigidLoad_3d {
    return RigidLoad_3d(force, cross(offset, force));
}

/// Returns one load with the total force and torque of `a` and `b` on the same body.
@must_use
public fn rigid_load_add_3d(a: RigidLoad_3d, b: RigidLoad_3d) -> RigidLoad_3d {
    return RigidLoad_3d(a.force + b.force, a.torque + b.torque);
}

/// Returns the body's position, orientation, velocity and spin after `dt` seconds.
///
/// Add the forces and torques to `load`, leaving out weight. Pass gravity separately
/// as `acceleration` in length units per second squared, for example `vec3f(0.0, -9.81, 0.0)`
/// when y points up and lengths are in metres. The body moves at its new velocity for the
/// whole step.
///
/// - With zero inverse mass, the body ignores forces and `acceleration` and keeps its velocity.
/// - With zero inverse inertia, it ignores torques and keeps its spin.
///
/// `dt` must be nonnegative. At zero, only rounding can change the state. See the module's
/// step limits for how large `dt` can be and which moments of inertia those limits cover.
@must_use
public fn rigid_step_3d(
    state: RigidState_3d,
    body: RigidBody_3d,
    load: RigidLoad_3d,
    acceleration: vec3f,
    dt: f32,
) -> RigidState_3d {
    // Move at the updated velocity to keep oscillations from growing.
    var next = state;
    if body.inverse_mass > 0.0 {
        next.velocity += dt * (load.force * body.inverse_mass + acceleration);
    }
    next.pose.position += dt * next.velocity;

    // With zero inverse inertia, any existing spin carries on at a steady rate.
    let start = state.pose.orientation;
    if all(body.inverse_inertia == vec3f(0.0)) {
        if any(state.spin != vec3f(0.0)) {
            next.pose.orientation = quat_apply_rotation_vector(start, dt * state.spin);
        }
        return next;
    }

    // Torque changes angular momentum. Even at constant momentum, a tumbling body's spin
    // can change. Use the body's starting axes to avoid rounding that can make a thin body
    // spin about its length.
    let to_own = quat_conjugate(start);
    let momentum = quat_rotate(to_own, state.spin) / body.inverse_inertia + dt * quat_rotate(to_own, load.torque);

    // Estimate the spin halfway through the step. Using the starting spin throughout
    // would make a tumbling body speed up.
    var spin = body.inverse_inertia * momentum;
    for (var i = 0u; i < 3u; i++) {
        let half_way = quat_from_rotation_vector(0.5 * dt * spin);
        spin = quat_rotate(half_way, spin_after_turn(half_way, body, momentum));
    }

    // Use the midpoint spin for the turn, then find the final spin in the scene's axes.
    let turn = quat_from_rotation_vector(dt * spin);
    next.pose.orientation = quat_normalize(quat_mul(start, turn));
    next.spin = quat_rotate(next.pose.orientation, spin_after_turn(turn, body, momentum));
    return next;
}

/// Returns the effective inverse mass at a point. It measures how easily a push along
/// `direction` moves that point in the same direction. Both the motion of the centre of
/// mass and the turn of the body count.
///
/// - Measure `offset` from the centre of mass to the point along the scene's axes.
/// - Give `direction` along the scene's axes. Usually it has length one. The result scales
///   with the square of its length, so a zero vector gives zero.
///
/// For `gale_physics::solvers::xpbd`, you can pass a constraint's gradient directly as
/// `direction`. The gradient points where the error grows fastest and its length gives the
/// rate of growth. Use the result as `weight_sum`, adding both results for two bodies.
@must_use
public fn rigid_inverse_mass_at_3d(
    pose: RigidPose_3d,
    body: RigidBody_3d,
    offset: vec3f,
    direction: vec3f,
) -> f32 {
    let turning = rigid_inverse_inertia_3d(pose, body, cross(offset, direction));
    return body.inverse_mass * dot(direction, direction) + turning;
}

/// Returns a matrix that predicts how a push at a point will move that point. For small
/// turns, multiply the matrix by the push to get the change in position.
///
/// Measure `offset` from the centre of mass to the point along the scene's axes. The matrix
/// is symmetric up to rounding. For just one direction, `rigid_inverse_mass_at_3d` costs less.
///
/// To join two bodies, close the gap along all three axes at once. This leaves a smaller
/// gap than pushing only along the line between the points.
///
/// 1. Add the matrices for the two attachment points. At least one body must have positive
///    inverse mass.
/// 2. Subtract the first point's position in the scene from the second's to get the gap.
/// 3. Pass the sum and the gap to `nibe_gpu::linalg::matrix::positive_definite_solve_3x3`.
/// 4. Use `rigid_push_3d` to apply the result to the first body and its negative to the second.
///
/// The solve loses accuracy far from the centre of a body that turns easily. Across all
/// directions at the point, keep the largest inverse mass below about a million times
/// the smallest.
@must_use
public fn rigid_inverse_mass_matrix_3d(pose: RigidPose_3d, body: RigidBody_3d, offset: vec3f) -> mat3x3f {
    // Each column of `arms` gives the point's motion per radian about one body axis.
    let axes = quat_to_mat3(pose.orientation);
    let arms = mat3x3f(cross(axes[0], offset), cross(axes[1], offset), cross(axes[2], offset));
    let turning = mat3x3f(
        body.inverse_inertia.x * arms[0],
        body.inverse_inertia.y * arms[1],
        body.inverse_inertia.z * arms[2],
    );

    // Motion of the centre contributes equally along all three axes.
    var result = turning * transpose(arms);
    result[0].x += body.inverse_mass;
    result[1].y += body.inverse_mass;
    result[2].z += body.inverse_mass;
    return result;
}

/// Returns the inverse moment of inertia about `axis`. It measures how readily a twist
/// about that axis turns the body in the same direction.
///
/// Give `axis` along the scene's axes, usually as a unit vector. The result scales with
/// the square of the vector's length.
///
/// For a constraint that only turns bodies, use the result as `weight_sum` in
/// `gale_physics::solvers::xpbd`. Add the two results if the constraint joins two bodies.
@must_use
public fn rigid_inverse_inertia_3d(pose: RigidPose_3d, body: RigidBody_3d, axis: vec3f) -> f32 {
    let own = quat_rotate(quat_conjugate(pose.orientation), axis);
    return dot(own * own, body.inverse_inertia);
}

/// Returns the pose after a push at one point moves and turns the body.
/// Use this to correct a constraint error. To move two bodies together or apart,
/// apply `push` to one and `-push` to the other.
///
/// - Measure `offset` from the centre of mass to the point along the scene's axes.
/// - Give `push` along the scene's axes in mass times length. With
///   `gale_physics::solvers::xpbd`, multiply the solver's multiplier change by the
///   constraint's gradient to get `push`.
///
/// The centre of mass moves by `inverse_mass * push`. For small turns, you can also predict
/// how far the point moves along the push. Pass the push's unit direction to
/// `rigid_inverse_mass_at_3d` and multiply the result by the length of `push`.
/// For large turns, `rigid_turn_3d` reduces the angle, so this estimate is less accurate.
@must_use
public fn rigid_push_3d(pose: RigidPose_3d, body: RigidBody_3d, offset: vec3f, push: vec3f) -> RigidPose_3d {
    let turned = rigid_turn_3d(pose, body, cross(offset, push));
    return RigidPose_3d(pose.position + body.inverse_mass * push, turned.orientation);
}

/// Returns the pose after a twist turns the body about its centre of mass. Use this to
/// correct the body's orientation without moving its centre.
///
/// Give `twist` along the scene's axes. Its direction gives the twist axis and its length
/// is in mass times length squared. With `gale_physics::solvers::xpbd`, multiply the solver's
/// multiplier change by the axis to get `twist`.
///
/// The requested turn in radians is the body's inverse inertia applied to `twist`.
/// Large corrections turn the body less to keep it from spinning around. A request for
/// 0.5 radians gives about 0.49 radians and 1 radian gives about 0.93 radians. No single
/// correction exceeds half a turn. Repeat the correction to turn further.
@must_use
public fn rigid_turn_3d(pose: RigidPose_3d, body: RigidBody_3d, twist: vec3f) -> RigidPose_3d {
    let turn = turning_response(pose.orientation, body, twist);
    return RigidPose_3d(pose.position, turned_orientation(pose.orientation, turn));
}

/// Returns the effective inverse mass for a combined push and twist. It measures how
/// readily the body moves in the direction of `load`.
///
/// Use it when one constraint acts on several points of the same body, such as a rope that
/// runs over two of its pulleys. Add up `rigid_force_at_3d(offset, gradient)` over the
/// points and pass the total. Use the result as `weight_sum` in
/// `gale_physics::solvers::xpbd`, adding the results of all bodies. For a single point,
/// `rigid_inverse_mass_at_3d` gives the same value.
///
/// Give `load` along the scene's axes. The result scales with the square of its size.
@must_use
public fn rigid_inverse_mass_along_3d(pose: RigidPose_3d, body: RigidBody_3d, load: RigidLoad_3d) -> f32 {
    return body.inverse_mass * dot(load.force, load.force) + rigid_inverse_inertia_3d(pose, body, load.torque);
}

/// Returns the state after a push and a twist correct the body's pose during a step. The
/// velocity and spin change to match.
///
/// Use this in place of `rigid_push_3d`, `rigid_turn_3d` and `rigid_correct_3d` when
/// many constraints correct a body one after another. You then don't need to keep the
/// predicted pose.
///
/// - Give `correction` along the scene's axes. Its `force` is a push in mass times length
///   and its `torque` a twist in mass times length squared. For a push at a point, use
///   `rigid_force_at_3d`.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// The velocity changes by `inverse_mass * force / dt`, and the spin by the inverse inertia
/// applied to `torque`, divided by `dt`. Opposite corrections at the same point of two
/// bodies therefore keep their total momentum. Their angular momentum can change, because
/// the spin doesn't follow the body's axes as the correction turns them. The error grows with
/// the size of the correction, with the spin and with the difference between the body's
/// moments of inertia. Shorter steps reduce it.
///
/// The pose turns as in `rigid_turn_3d`, which reduces large turns, but the spin changes by
/// the full amount.
@must_use
public fn rigid_shift_3d(
    state: RigidState_3d,
    body: RigidBody_3d,
    correction: RigidLoad_3d,
    dt: f32,
) -> RigidState_3d {
    // Derive the motion from the correction itself. The change in the stored position
    // carries that position's rounding, which dividing by `dt` would magnify.
    let movement = body.inverse_mass * correction.force;
    let turn = turning_response(state.pose.orientation, body, correction.torque);
    return RigidState_3d(
        RigidPose_3d(state.pose.position + movement, turned_orientation(state.pose.orientation, turn)),
        state.velocity + movement / dt,
        state.spin + turn / dt,
    );
}

/// Returns the corrected pose with velocity and spin adjusted to match the correction.
/// Call this once per step after the last push or turn.
///
/// - Pass the result of this step's `rigid_step_3d` call as `predicted`.
/// - Pass the pose after all pushes and turns starting from `predicted.pose` as `corrected`.
/// - Use the same step length `dt` in seconds. It must be positive.
///
/// The change in velocity is the change in position divided by `dt`. The change in spin
/// is the shortest turn from the predicted orientation to the corrected one divided by
/// `dt`. If the poses are equal, velocity and spin stay exactly the same.
@must_use
public fn rigid_correct_3d(predicted: RigidState_3d, corrected: RigidPose_3d, dt: f32) -> RigidState_3d {
    // Both signs describe the same orientation. Choose the one that gives the shorter turn.
    let before = predicted.pose.orientation;
    let after = select(corrected.orientation, -corrected.orientation, dot(corrected.orientation, before) < 0.0);

    // Subtract first so identical orientations give exactly zero spin change.
    // Dividing by a short step would magnify any rounding error.
    let turn = quat_mul(after - before, quat_conjugate(before)) + vec4f(0.0, 0.0, 0.0, 1.0);
    return RigidState_3d(
        corrected,
        predicted.velocity + (corrected.position - predicted.pose.position) / dt,
        predicted.spin + quat_to_rotation_vector(turn) / dt,
    );
}

// Returns the spin along the body's axes after the turn. Express both `turn` and
// `momentum` along the body's axes before the turn.
fn spin_after_turn(turn: vec4f, body: RigidBody_3d, momentum: vec3f) -> vec3f {
    return body.inverse_inertia * quat_rotate(quat_conjugate(turn), momentum);
}

// Returns the orientation after a requested `turn` in radians about the scene's axes.
fn turned_orientation(orientation: vec4f, turn: vec3f) -> vec4f {
    // Skip a zero turn so rounding can't change an immovable body's orientation.
    if all(turn == vec3f(0.0)) {
        return orientation;
    }

    // Normalising gives an angle of `2 * atan(angle / 2)` for a requested `angle`.
    return quat_normalize(quat_mul(vec4f(0.5 * turn, 1.0), orientation));
}

// Returns the requested turn in radians. Both the turn and `torque`, the turning part
// of the push, use the scene's axes.
fn turning_response(orientation: vec4f, body: RigidBody_3d, torque: vec3f) -> vec3f {
    // Keep `own_response` separate. Inlining it stops Naga's Metal output from compiling.
    let axes = quat_to_mat3(orientation);
    let own_response = body.inverse_inertia * (torque * axes);
    return axes * own_response;
}
