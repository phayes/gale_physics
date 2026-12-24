//! Join two rigid bodies at a point and choose how freely they can turn.
//!
//! A joint keeps an attachment point on body `a` together with one on body `b`. Use
//! `JointSettings_3d` to limit how far `b` can tilt the joint axis (bend) or turn around it
//! (twist). The angles below are in radians.
//!
//! | Joint | `bend_limit` | `lowest_twist`, `highest_twist` |
//! |---|---|---|
//! | Free ball joint | 4 | -4, 4 |
//! | Hinge | 0 | Allowed angles, or -4 and 4 for a full turn |
//! | Fixed joint or stiff spring | 0 | 0, 0 |
//!
//! Each step, correct the angles first. Then bring the attachment points together. Here a door
//! hangs from a post that can move too.
//!
//! ```wesl
//! import gale_physics::constraints::joint::{JointEnd_3d, JointSettings_3d, joint_push_3d, joint_twist_3d};
//! import gale_physics::dynamics::rigid_body::{
//!     RigidBody_3d, RigidLoad_3d, RigidState_3d, rigid_force_at_3d, rigid_shift_3d
//! };
//! import nibe_gpu::transforms::quaternion::quat_rotate;
//!
//! struct Pair { post: RigidState_3d, door: RigidState_3d }
//!
//! // The hinge runs along the y axis and opens by up to 1.5 radians.
//! const hinge = JointSettings_3d(
//!     vec3f(0.0, 1.0, 0.0), 0.0, vec4f(0.0, 0.0, 0.0, 1.0), 0.0, 0.0, 1.5, 0.0, 0.0
//! );
//! const post_point = vec3f(0.1, 0.0, 0.0);
//! const door_point = vec3f(-0.5, 0.0, 0.0);
//!
//! // Call this after `rigid_step_3d` has moved both.
//! fn hold(start: Pair, post: RigidBody_3d, door: RigidBody_3d, dt: f32) -> Pair {
//!     var pair = start;
//!     let twist = joint_twist_3d(
//!         JointEnd_3d(pair.post.pose, post, post_point),
//!         JointEnd_3d(pair.door.pose, door, door_point),
//!         hinge,
//!         dt,
//!     );
//!     pair.post = rigid_shift_3d(pair.post, post, RigidLoad_3d(vec3f(0.0), twist), dt);
//!     pair.door = rigid_shift_3d(pair.door, door, RigidLoad_3d(vec3f(0.0), -twist), dt);
//!
//!     let push = joint_push_3d(
//!         JointEnd_3d(pair.post.pose, post, post_point),
//!         JointEnd_3d(pair.door.pose, door, door_point),
//!         hinge.compliance,
//!         dt,
//!     );
//!     let post_arm = quat_rotate(pair.post.pose.orientation, post_point);
//!     let door_arm = quat_rotate(pair.door.pose.orientation, door_point);
//!     pair.post = rigid_shift_3d(pair.post, post, rigid_force_at_3d(post_arm, push), dt);
//!     pair.door = rigid_shift_3d(pair.door, door, rigid_force_at_3d(door_arm, -push), dt);
//!     return pair;
//! }
//! ```
//!
//! Use `gale_physics::effects::rigging` for several joints and ropes on the same bodies.
//!
//! ### Make a joint springy
//!
//! Compliance measures how much a joint gives under load. A mast built from rigid sections can
//! flex if you give its fixed joints some `bend_compliance`. This sets how many radians the joint
//! bends per unit of torque.
//!
//! For a section of length `L`, radius `r` and elastic modulus `E` (a measure of material
//! stiffness), use `I = pi / 4 * r^4`. A sideways push at the tip turns it by about
//! `L / (3 * E * I)` per unit of torque at the foot.
//!
//! Divide the push by `dt * dt` to get the joint force. Divide the twist by `dt * dt` to get the
//! torque. See `gale_physics::solvers::xpbd` for how step length affects compliance.
//!
//! ### Accuracy
//!
//! One correction closes the joint, but later corrections on either body can reopen it. Take
//! shorter steps to reduce gaps. Solve ropes before joints and leave the joint with the most
//! visible gap until last.

import gale_physics::dynamics::rigid_body::{RigidBody_3d, RigidPose_3d, rigid_inverse_mass_matrix_3d};
import nibe_gpu::linalg::matrix::positive_definite_solve_3x3;
import nibe_gpu::linalg::solve::positive_definite_solve_2x2;
import nibe_gpu::math::consts::{pi, tau};
import nibe_gpu::math::float::periodic::wrap_to_period_centred_f32;
import nibe_gpu::transforms::frame::orthonormal_basis;
import nibe_gpu::transforms::quaternion::{
    quat_conjugate,
    quat_mul,
    quat_rotate,
    quat_to_mat3,
    quat_to_rotation_vector
};

/// The body and attachment point at one end of a joint.
public struct JointEnd_3d {
    /// Current position and orientation of the body.
    pose: RigidPose_3d,
    /// Inverse mass and inverse inertia. Set both to zero to hold this end still.
    body: RigidBody_3d,
    /// Offset from the body's centre of mass to the attachment point, in the body's axes.
    point: vec3f,
}

/// The joint's resting orientation, limits and flexibility. Uses 64 bytes in a buffer.
///
/// The joint measures rotation from rest with body `a` as the reference. Twist turns `b` around
/// the joint axis. Bend tilts that axis.
public struct JointSettings_3d {
    /// Unit vector along the twist axis, expressed in body `a`'s coordinates.
    axis: vec3f,
    /// Distance the points separate per unit of force. Use zero to keep them together.
    compliance: f32,
    /// Orientation of `b` relative to `a` at zero bend and twist. For resting orientations `a`
    /// and `b`, use `quat_mul(quat_conjugate(a), b)`.
    rest: vec4f,
    /// Free tilt in radians. Use zero to prevent bending or 4 to allow any bend.
    bend_limit: f32,
    /// Minimum twist in radians, from -π to π. Set to -4 to remove the lower limit.
    lowest_twist: f32,
    /// Maximum twist in radians. It must be at least `lowest_twist`. Set it to 4 to remove the
    /// upper limit or to `lowest_twist` to hold a single angle.
    highest_twist: f32,
    /// Radians of bend beyond `bend_limit` per unit of torque. Zero stops the bend at the limit.
    bend_compliance: f32,
    /// Radians of twist beyond either limit per unit of torque. Zero stops the twist at the
    /// limit.
    twist_compliance: f32,
}

/// Bend and twist of `b` measured from its resting orientation relative to `a`.
public struct JointAngles_3d {
    /// Unit vector along the joint axis on `a`, in scene coordinates.
    axis: vec3f,
    /// Rotation that tilts the joint axis on `b`. In scene coordinates, the vector points along
    /// the axis of rotation, perpendicular to `axis`. Its length is the angle in radians.
    bend: vec3f,
    /// Right-handed rotation around `axis`, in radians from -π to π.
    twist: f32,
}

/// Returns the bend and twist for body orientations `a` and `b`. Only `settings.axis` and
/// `settings.rest` are used. Both must be nonzero.
///
/// When the bend approaches half a turn, the twist becomes ambiguous and can jump.
@must_use
public fn joint_angles_3d(a: vec4f, b: vec4f, settings: JointSettings_3d) -> JointAngles_3d {
    // Compare `b` with the orientation it would have at rest given the current orientation of
    // `a`.
    let axis = quat_rotate(a, settings.axis);
    let turn = quat_mul(b, quat_conjugate(quat_mul(a, settings.rest)));
    let along = dot(turn.xyz, axis);

    // Remove the twist that precedes the bend. If the twist is ambiguous, treat the whole turn as
    // bend.
    let size = length(vec2f(along, turn.w));
    if size < 1e-6 {
        return JointAngles_3d(axis, quat_to_rotation_vector(turn), 0.0);
    }
    let twist = vec4f(along * axis, turn.w) / size;
    let bend = quat_to_rotation_vector(quat_mul(turn, quat_conjugate(twist)));
    return JointAngles_3d(axis, bend, dot(quat_to_rotation_vector(twist), axis));
}

/// Returns a correction for bend and twist beyond the joint's limits. Apply it to `a` and its
/// negative to `b` with `rigid_turn_3d` or `rigid_shift_3d`. The vector uses scene axes and has
/// units of mass times length squared.
///
/// The correction is zero within the limits or when neither body can turn. It is also zero if
/// `settings.axis` or `settings.rest` is zero. Supply both even for a fixed joint, where any unit
/// axis works.
///
/// - A limit stops motion past it without pulling the joint towards it.
/// - Twist takes the shorter route back into range. With only one limit, the range extends to
///   half a turn on the open side.
/// - Within about 0.045 radians of a half-turn bend, the joint leaves twist alone.
///
/// Solve once per step. Pass a positive step length `dt` in seconds. The limits in
/// `gale_physics::solvers::xpbd` apply.
@must_use
public fn joint_twist_3d(a: JointEnd_3d, b: JointEnd_3d, settings: JointSettings_3d, dt: f32) -> vec3f {
    // Measuring either angle requires both an axis and a reference orientation.
    let usable = any(settings.axis != vec3f(0.0)) && any(settings.rest != vec4f(0.0));
    if !usable || all(a.body.inverse_inertia + b.body.inverse_inertia <= vec3f(0.0)) {
        return vec3f(0.0);
    }
    let angles = joint_angles_3d(a.pose.orientation, b.pose.orientation, settings);

    // A fixed bend needs two directions perpendicular to the axis. A bend stop needs only the
    // direction of the tilt, with negative excess inside the limit. Unused columns stay zero.
    var directions = mat3x3f();
    var excess = vec3f(0.0);
    let bend_angle = length(angles.bend);
    let bend_fixed = settings.bend_limit <= 0.0;
    let has_stop = !bend_fixed && bend_angle > 0.0;
    if bend_fixed {
        let basis = orthonormal_basis(angles.axis);
        directions[0] = basis[0];
        directions[1] = basis[1];
        excess = vec3f(dot(angles.bend, basis[0]), dot(angles.bend, basis[1]), 0.0);
    } else if has_stop {
        directions[0] = angles.bend / bend_angle;
        excess.x = bend_angle - settings.bend_limit;
    }

    // Twist changes fastest around the axis between the two joint axes. Skip this direction near
    // a half-turn bend, where the axes cancel.
    let b_axis = quat_rotate(b.pose.orientation, quat_rotate(quat_conjugate(settings.rest), settings.axis));
    let closeness = 1.0 + dot(angles.axis, b_axis);
    let has_twist = closeness > 1e-3;
    if has_twist {
        directions[2] = (angles.axis + b_axis) / closeness;
    }

    // Each column gives the response in all directions to a twist in one direction. Put 1 on the
    // diagonal for unused directions so the matrix stays solvable.
    var response = turning_matrix(a, directions) + turning_matrix(b, directions);
    let softness = vec2f(settings.bend_compliance, settings.twist_compliance) / (dt * dt);
    response[0].x += select(1.0, softness.x, bend_fixed || has_stop);
    response[1].y += select(1.0, softness.x, bend_fixed);
    response[2].z += select(1.0, softness.y, has_twist);

    // Check whether correcting the bend alone would leave the twist in range.
    let coupling = vec3f(response[0].z, response[1].z, 0.0);
    let bend_response = vec3f(response[0].xy, response[1].y);
    let bend_excess = select(excess, max(excess, vec3f(0.0)), has_stop).xy;
    let bend_only = vec3f(positive_definite_solve_2x2(bend_response, bend_excess), 0.0);
    let twist_change = dot(coupling, bend_only);
    let twist_excess = twist_past_limits(angles.twist - twist_change, settings);
    if !has_twist || twist_excess == 0.0 {
        return directions * bend_only;
    }

    // Solve for both angles. If the bend stop would have to pull, correcting twist alone keeps
    // the bend within its limit.
    excess.z = twist_change + twist_excess;
    let both = positive_definite_solve_3x3(response, excess);
    if has_stop && both.x < 0.0 {
        return directions[2] * (twist_past_limits(angles.twist, settings) / response[2].z);
    }
    return directions * both;
}

/// Returns a push to close the gap between the attachment points. Apply it at the point on `a`
/// and apply its negative at the point on `b` with `rigid_push_3d` or `rigid_shift_3d`.
///
/// The push uses scene axes and has units of mass times length. It is zero when both inverse
/// masses are zero.
///
/// - `compliance` sets the separation per unit of force. Zero closes the gap.
/// - `dt` must be positive and gives the step length in seconds.
///
/// Solve once per step. Observe the limits in `gale_physics::solvers::xpbd` and
/// `gale_physics::dynamics::rigid_body::rigid_inverse_mass_matrix_3d`.
@must_use
public fn joint_push_3d(a: JointEnd_3d, b: JointEnd_3d, compliance: f32, dt: f32) -> vec3f {
    if a.body.inverse_mass + b.body.inverse_mass <= 0.0 {
        return vec3f(0.0);
    }

    // Subtract the centres before adding the offsets so large coordinates lose less detail.
    let a_arm = quat_rotate(a.pose.orientation, a.point);
    let b_arm = quat_rotate(b.pose.orientation, b.point);
    let gap = (b.pose.position - a.pose.position) + (b_arm - a_arm);

    var response = rigid_inverse_mass_matrix_3d(a.pose, a.body, a_arm)
        + rigid_inverse_mass_matrix_3d(b.pose, b.body, b_arm);
    let softness = compliance / (dt * dt);
    response[0].x += softness;
    response[1].y += softness;
    response[2].z += softness;
    return positive_definite_solve_3x3(response, gap);
}

// Returns the shortest signed distance back to the allowed twist range, or zero inside it. A
// positive result means the twist must decrease.
fn twist_past_limits(twist: f32, settings: JointSettings_3d) -> f32 {
    let lowest = max(settings.lowest_twist, -pi);
    let highest = min(settings.highest_twist, pi);
    let angle = wrap_to_period_centred_f32(twist, tau);
    let is_free = lowest <= -pi && highest >= pi;
    if is_free || (angle >= lowest && angle <= highest) {
        return 0.0;
    }

    // Add a full turn to the negative distance to measure the route across the angle boundary.
    let over = angle - highest;
    let under = lowest - angle;
    let way_down = select(over, over + tau, over < 0.0);
    let way_up = select(under, under + tau, under < 0.0);
    return select(-way_up, way_down, way_down < way_up);
}

// Each column gives the body's rotation for a twist along the corresponding column of
// `directions`, projected onto all three directions.
fn turning_matrix(end: JointEnd_3d, directions: mat3x3f) -> mat3x3f {
    let own = transpose(quat_to_mat3(end.pose.orientation)) * directions;
    let turning = mat3x3f(
        end.body.inverse_inertia * own[0],
        end.body.inverse_inertia * own[1],
        end.body.inverse_inertia * own[2],
    );
    return transpose(own) * turning;
}
