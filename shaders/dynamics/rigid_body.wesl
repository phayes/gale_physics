//! Move and turn stiff objects, such as a barrel, a mast or a swinging sign.
//!
//! A rigid body keeps its shape. It has a pose (where it is and which way it faces), a velocity
//! and a spin. In every step, add up the forces on it and call `rigid_step_3d`.
//!
//! ```wesl
//! import gale_physics::dynamics::rigid_body::{RigidBody_3d, RigidState_3d, rigid_force_at_3d, rigid_step_3d};
//! import nibe_gpu::transforms::quaternion::quat_rotate;
//!
//! // A plank of 2 by 0.1 by 0.3 m that weighs 30 kg.
//! const plank = RigidBody_3d(1.0 / vec3f(0.25, 10.225, 10.025), 1.0 / 30.0);
//!
//! // Drop the plank while the wind pushes on its right end with 5 N.
//! fn fall(state: RigidState_3d, dt: f32) -> RigidState_3d {
//!     let end = quat_rotate(state.pose.orientation, vec3f(1.0, 0.0, 0.0));
//!     let wind = rigid_force_at_3d(end, vec3f(0.0, 0.0, 5.0));
//!     return rigid_step_3d(state, plank, wind, vec3f(0.0, -9.81, 0.0), dt);
//! }
//! ```
//!
//! Start at rest with
//! `RigidState_3d(RigidPose_3d(position, vec4f(0.0, 0.0, 0.0, 1.0)), vec3f(0.0), vec3f(0.0))`.
//!
//! Use one unit of length, one of mass, seconds and radians throughout. With metres and
//! kilograms, forces are in newtons. Coordinates are right-handed. A body has its own axes, which
//! turn with it and have their origin at its centre of mass. For the velocity of a point on a
//! body, use `gale_physics::collision::surface::rigid_point_velocity_3d`.
//!
//! ### Hold bodies together
//!
//! To add a joint or a rope, move the body by `rigid_step_3d` first. Then correct its pose with
//! `rigid_push_3d` and `rigid_turn_3d`, and finish with `rigid_correct_3d`. This is the method of
//! `gale_physics::solvers::xpbd`, with `rigid_inverse_mass_at_3d` in place of a point's inverse
//! mass:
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
//! // Swing a sign that hangs from a fixed hook by the middle of its upper edge.
//! fn swing(state: RigidState_3d, board: RigidBody_3d, edge: vec3f, hook: vec3f, dt: f32) -> RigidState_3d {
//!     let moved = rigid_step_3d(state, board, RigidLoad_3d(), vec3f(0.0, -9.81, 0.0), dt);
//!
//!     // Find how far the edge has left the hook, and in which direction.
//!     let offset = quat_rotate(moved.pose.orientation, edge);
//!     let gap = distance_error_3d(PointPair_3d(hook, moved.pose.position + offset), 0.0);
//!
//!     // Push the edge back to the hook.
//!     let weight = rigid_inverse_mass_at_3d(moved.pose, board, offset, gap.direction);
//!     let change = xpbd_multiplier_change_f32(gap.value, weight, 0.0, 0.0, dt);
//!     let pose = rigid_push_3d(moved.pose, board, offset, change * gap.direction);
//!     return rigid_correct_3d(moved, pose, dt);
//! }
//! ```
//!
//! For a constraint between two bodies, add up both inverse masses and give the bodies opposite
//! pushes. For a joint, `rigid_inverse_mass_matrix_3d` closes the gap more tightly.
//!
//! ### Choose the step
//!
//! Keep the turn per step, `length(spin) * dt`, below a quarter of a radian. Count the spin that a
//! torque adds during the step. A long, thin body needs shorter steps: keep the turn below 0.8
//! times its thickness divided by its length. In general, keep it below `0.7 * sqrt(smallest / largest)` of
//! the body's three moments of inertia.
//!
//! Within these limits, the energy of a freely tumbling body changes by less than about 1% in
//! 1200 steps, for bodies up to 100 times as long as they are thick. Shorter steps help up to a
//! point: rounding alone can change the energy by about 1% in 5000 steps. Far beyond the limit the
//! energy can explode.
//!
//! These limits hold for moments of inertia that a real object can have: none is larger than the
//! sum of the other two. If you change a moment by hand to steady a body, keep to this rule.
//!
//! ### Limits
//!
//! - Keep bodies near the origin. `rigid_correct_3d` divides the rounding of a position by `dt`.
//!   At 1000 m from the origin with steps of 1/480 s, velocities then change in jumps of 0.03 m/s.
//! - Keep all inputs, and the torques, turns, velocities, momenta and inverse masses that they
//!   lead to, below 2^60 in magnitude. Those that aren't zero must be above 2^-60. This includes
//!   the cross product of an offset and a direction.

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

/// Where a body is and which way it faces.
public struct RigidPose_3d {
    /// Position of the centre of mass in the scene.
    position: vec3f,
    /// Orientation as a unit quaternion. It rotates the body's own axes into the scene's axes.
    /// Use `vec4f(0.0, 0.0, 0.0, 1.0)` for a body that isn't turned.
    orientation: vec4f,
}

/// Where a body is and how it moves. In a buffer it takes 64 bytes.
public struct RigidState_3d {
    /// Position and orientation.
    pose: RigidPose_3d,
    /// Velocity of the centre of mass in length units per second.
    velocity: vec3f,
    /// The direction gives the rotation axis in the scene. The length gives the speed in radians
    /// per second.
    spin: vec3f,
}

/// How easily a body moves and turns.
///
/// Use zero for both fields to describe a body that nothing can push, such as the ground. It
/// keeps its velocity and spin, so set those to zero to hold it still.
public struct RigidBody_3d {
    /// One divided by the moment of inertia about each of the body's own axes. The moment of
    /// inertia is the resistance to turning, in mass times length squared. The body's own axes
    /// must be its principal axes, such as the axes of symmetry of a box or a cylinder.
    ///
    /// For a uniform solid box with sides `s`, the moment about x is
    /// `mass / 12 * (s.y * s.y + s.z * s.z)`. The other two axes follow the same pattern.
    ///
    /// Either make all three positive, or set all three to zero for a body that can't be turned.
    inverse_inertia: vec3f,
    /// One divided by the mass. Zero makes a body whose centre can't be pushed.
    inverse_mass: f32,
}

/// A force and its turning effect on a body, both along the scene's axes.
public struct RigidLoad_3d {
    /// Force in mass times length per second squared.
    force: vec3f,
    /// Torque about the centre of mass in force times length.
    torque: vec3f,
}

/// Returns where a point of the body is in the scene. Pass `point` along the body's own axes,
/// measured from its centre of mass.
@must_use
public fn rigid_point_position_3d(pose: RigidPose_3d, point: vec3f) -> vec3f {
    return pose.position + quat_rotate(pose.orientation, point);
}

/// Returns the force and torque of a push at one point. Measure `offset` from the centre of mass
/// to that point. Pass both `offset` and `force` along the scene's axes.
@must_use
public fn rigid_force_at_3d(offset: vec3f, force: vec3f) -> RigidLoad_3d {
    return RigidLoad_3d(force, cross(offset, force));
}

/// Returns the combined force and torque of two loads on the same body.
@must_use
public fn rigid_load_add_3d(a: RigidLoad_3d, b: RigidLoad_3d) -> RigidLoad_3d {
    return RigidLoad_3d(a.force + b.force, a.torque + b.torque);
}

/// Returns the body's new position, orientation, velocity and spin after `dt` seconds.
///
/// Add up all forces except weight in `load`. Pass gravity as `acceleration`, such as
/// `vec3f(0.0, -9.81, 0.0)`. The body moves at its new velocity for the whole step.
///
/// A body with an inverse mass of zero ignores forces and `acceleration`. One with an inverse
/// inertia of zero ignores torques. Such a body keeps its velocity or spin.
///
/// `dt` must be nonnegative. Without a step (zero), only rounding changes the state. See the module introduction for the longest step, and for the moments
/// of inertia it applies to.
@must_use
public fn rigid_step_3d(
    state: RigidState_3d,
    body: RigidBody_3d,
    load: RigidLoad_3d,
    acceleration: vec3f,
    dt: f32,
) -> RigidState_3d {
    // Change the velocity first and move with the new one. This keeps oscillations from growing.
    var next = state;
    if body.inverse_mass > 0.0 {
        next.velocity += dt * (load.force * body.inverse_mass + acceleration);
    }
    next.pose.position += dt * next.velocity;

    // Without resistance from its inertia to consider, an immovable body turns at a steady rate.
    let start = state.pose.orientation;
    if all(body.inverse_inertia == vec3f(0.0)) {
        if any(state.spin != vec3f(0.0)) {
            next.pose.orientation = quat_apply_rotation_vector(start, dt * state.spin);
        }
        return next;
    }

    // Update angular momentum from torque. Without torque, momentum stays constant even as a
    // tumbling body's spin changes. Measure momentum and spin along the axes the body has at the
    // start. Along the scene's axes, rounding would make a long, thin body spin about its length.
    let to_own = quat_conjugate(start);
    let momentum = quat_rotate(to_own, state.spin) / body.inverse_inertia + dt * quat_rotate(to_own, load.torque);

    // Refine the estimate of spin halfway through the step. Using the initial spin for the
    // entire step would speed up a tumbling body.
    var spin = body.inverse_inertia * momentum;
    for (var i = 0u; i < 3u; i++) {
        let half_way = quat_from_rotation_vector(0.5 * dt * spin);
        spin = quat_rotate(half_way, spin_after_turn(half_way, body, momentum));
    }

    // Turn by the refined spin, and find the spin the body has at the end.
    let turn = quat_from_rotation_vector(dt * spin);
    next.pose.orientation = quat_normalize(quat_mul(start, turn));
    next.spin = quat_rotate(next.pose.orientation, spin_after_turn(turn, body, momentum));
    return next;
}

/// Returns the body's inverse mass as felt at one point: how easily a push there moves that point
/// along `direction`. It counts both the movement of the whole body and its turn.
///
/// Use it for a constraint's `weight_sum` in `gale_physics::solvers::xpbd`. For a constraint
/// between two bodies, add up the results of both.
///
/// - `offset` leads from the centre of mass to the point, along the scene's axes.
/// - `direction` is usually a unit vector along the scene's axes. For another length, the result
///   grows with the square of that length. This suits a constraint gradient of any length. A zero
///   direction gives zero.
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

/// Returns the body's inverse mass at one point for all directions at once. For small turns, a push
/// at that point moves it by the matrix times the push.
///
/// Use it to close a joint in all three directions with one push, which leaves smaller gaps than
/// pushing along the gap alone:
///
/// 1. Add up the matrices of both bodies. At least one must have a positive inverse mass.
/// 2. Subtract the first body's point from the second body's point to get the gap.
/// 3. Pass the sum and the gap to `nibe_gpu::linalg::matrix::positive_definite_solve_3x3`.
/// 4. Give the result to the first body with `rigid_push_3d`, and its negative to the second.
///
/// The solve gets less accurate for a point far from the centre of a body that turns very easily.
/// Keep the largest inverse mass at the point below about a million times the smallest.
///
/// `offset` leads from the centre of mass to the point, along the scene's axes. The matrix is
/// symmetric up to rounding. For a single direction, `rigid_inverse_mass_at_3d` is cheaper.
@must_use
public fn rigid_inverse_mass_matrix_3d(pose: RigidPose_3d, body: RigidBody_3d, offset: vec3f) -> mat3x3f {
    // Turning about each of the body's own axes moves the point along one of these arms.
    let axes = quat_to_mat3(pose.orientation);
    let arms = mat3x3f(cross(axes[0], offset), cross(axes[1], offset), cross(axes[2], offset));
    let turning = mat3x3f(
        body.inverse_inertia.x * arms[0],
        body.inverse_inertia.y * arms[1],
        body.inverse_inertia.z * arms[2],
    );

    // Add the movement of the whole body, which is the same in every direction.
    var result = turning * transpose(arms);
    result[0].x += body.inverse_mass;
    result[1].y += body.inverse_mass;
    result[2].z += body.inverse_mass;
    return result;
}

/// Returns the body's inverse moment of inertia about `axis`: how easily it turns about that axis.
///
/// Use it for a constraint's `weight_sum` in `gale_physics::solvers::xpbd` when the constraint
/// only turns bodies. For a constraint between two bodies, add up the results of both.
///
/// `axis` is usually a unit vector along the scene's axes. For another length, the result grows
/// with the square of that length.
@must_use
public fn rigid_inverse_inertia_3d(pose: RigidPose_3d, body: RigidBody_3d, axis: vec3f) -> f32 {
    let own = quat_rotate(quat_conjugate(pose.orientation), axis);
    return dot(own * own, body.inverse_inertia);
}

/// Returns the pose after a push at one point moves and turns the body. Use it to apply a
/// constraint's correction.
///
/// - `offset` leads from the centre of mass to the point, along the scene's axes.
/// - `push` is in mass times length, along the scene's axes. In
///   `gale_physics::solvers::xpbd`, it is the multiplier change times the gradient. The centre
///   of mass moves by `inverse_mass * push`.
///
/// For small turns, the point moves along a unit `direction` by the result of
/// `rigid_inverse_mass_at_3d` times the length of the push. Large turns come out smaller, as
/// `rigid_turn_3d` explains.
///
/// To push two bodies apart or together, give one `push` and the other `-push`.
@must_use
public fn rigid_push_3d(pose: RigidPose_3d, body: RigidBody_3d, offset: vec3f, push: vec3f) -> RigidPose_3d {
    let turned = rigid_turn_3d(pose, body, cross(offset, push));
    return RigidPose_3d(pose.position + body.inverse_mass * push, turned.orientation);
}

/// Returns the pose after `twist` turns the body around its centre of mass. Use it to apply the
/// correction of a constraint on a body's orientation.
///
/// The direction of `twist` is an axis along the scene's axes. Its length is in mass times length
/// squared. In `gale_physics::solvers::xpbd`, `twist` is the multiplier change times the axis. The
/// body turns by its inverse moment of inertia times `twist`, in radians.
///
/// A large turn comes out smaller, which keeps a strong correction from spinning the body around:
/// 0.5 radians become 0.49, 1 radian becomes 0.93, and no correction exceeds half a turn. Repeat
/// the correction to turn further.
@must_use
public fn rigid_turn_3d(pose: RigidPose_3d, body: RigidBody_3d, twist: vec3f) -> RigidPose_3d {
    // Rounding would otherwise turn even an immovable body a little.
    let turn = turning_response(pose.orientation, body, twist);
    if all(turn == vec3f(0.0)) {
        return pose;
    }

    // Normalizing turns by twice the arctangent of half the requested angle.
    let orientation = quat_normalize(quat_mul(vec4f(0.5 * turn, 1.0), pose.orientation));
    return RigidPose_3d(pose.position, orientation);
}

/// Returns the state of a body whose pose was corrected at the end of a step. Its velocity and
/// spin change to match the correction.
///
/// - `predicted` is the result of `rigid_step_3d` in this step.
/// - `corrected` is the pose after all pushes and turns that started from `predicted.pose`.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// The change in velocity is the distance between the two poses divided by `dt`. The change in
/// spin is the turn between them divided by `dt`, taking the shorter way around. If the poses are
/// equal, velocity and spin stay exactly the same.
///
/// Call it once per step, after the last correction.
@must_use
public fn rigid_correct_3d(predicted: RigidState_3d, corrected: RigidPose_3d, dt: f32) -> RigidState_3d {
    // Of the two quaternions for the corrected orientation, take the one closer to `before`.
    let before = predicted.pose.orientation;
    let after = select(corrected.orientation, -corrected.orientation, dot(corrected.orientation, before) < 0.0);

    // Build the turn from the difference between the quaternions. Multiplying one by the inverse
    // of the other would add rounding noise, which a short step magnifies.
    let turn = quat_mul(after - before, quat_conjugate(before)) + vec4f(0.0, 0.0, 0.0, 1.0);
    return RigidState_3d(
        corrected,
        predicted.velocity + (corrected.position - predicted.pose.position) / dt,
        predicted.spin + quat_to_rotation_vector(turn) / dt,
    );
}

// Returns the spin along the body's own axes after it turned by `turn`. Both `turn` and `momentum`
// are along the axes the body had before the turn.
fn spin_after_turn(turn: vec4f, body: RigidBody_3d, momentum: vec3f) -> vec3f {
    return body.inverse_inertia * quat_rotate(quat_conjugate(turn), momentum);
}

// Returns the turn in radians that `torque`, the angular part of a push, gives the body. Both are
// along the scene's axes.
fn turning_response(orientation: vec4f, body: RigidBody_3d, torque: vec3f) -> vec3f {
    // Keep `own_response` separate: Naga's Metal output doesn't compile without it.
    let axes = quat_to_mat3(orientation);
    let own_response = body.inverse_inertia * (torque * axes);
    return axes * own_response;
}
