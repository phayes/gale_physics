//! Hold two rigid bodies together at a point, with a ball joint, a hinge or a stiff spring.
//!
//! A joint keeps a point of body `a` on a point of body `b`. It can also limit how far `b`
//! tilts and turns relative to `a`. One set of `JointSettings_3d` covers every kind.
//!
//! | Joint | `bend_limit` | `lowest_twist`, `highest_twist` |
//! |---|---|---|
//! | Ball joint, turns freely | 4 | -4, 4 |
//! | Hinge | 0 | the range of the angle, or -4 and 4 for all the way round |
//! | Fixed, or springy with compliance | 0 | 0, 0 |
//!
//! Each step, turn the bodies first, then push them together at the point. This hangs a door
//! on a post that can also move:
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
//! For many joints and ropes on the same bodies, use `gale_physics::effects::rigging`, which
//! does all this for you.
//!
//! ### Make a joint springy
//!
//! Compliance is how far something gives per unit of load. A tall mast made of stiff sections
//! bends a little if its fixed joints have some `bend_compliance`. It is then the angle in
//! radians per unit of torque. For a mast section of length `L`, modulus `E` and radius `r`,
//! a tip pushed sideways turns by about `L / (3 * E * I)` per unit of torque at its foot, with
//! `I = pi / 4 * r^4`.
//!
//! See `gale_physics::solvers::xpbd` for how compliance works with the step. The force in a
//! joint is the push divided by `dt * dt`, and the torque is the twist divided by `dt * dt`.
//!
//! ### Accuracy
//!
//! One correction closes the joint, but others that follow on the same bodies open it again.
//! What remains shrinks with the square of the step. Solve the joints after the ropes, and
//! the joint whose gap shows most last.

import gale_physics::dynamics::rigid_body::{RigidBody_3d, RigidPose_3d, rigid_inverse_mass_matrix_3d};
import nibe_gpu::linalg::matrix::positive_definite_solve_3x3;
import nibe_gpu::transforms::frame::orthonormal_basis;
import nibe_gpu::transforms::quaternion::{
    quat_conjugate,
    quat_mul,
    quat_rotate,
    quat_to_mat3,
    quat_to_rotation_vector
};

/// One side of a joint.
public struct JointEnd_3d {
    /// The body's current pose.
    pose: RigidPose_3d,
    /// The body's inverse mass and inertia. Set both to zero for a side that can't move.
    body: RigidBody_3d,
    /// Where the joint is, measured from the body's centre of mass along its own axes.
    point: vec3f,
}

/// What a joint holds and how firmly. Takes 64 bytes in a buffer.
///
/// The joint measures how `b` has turned relative to `a` since the resting orientation. It
/// splits this into a twist about `axis` and a bend, which tilts the axis.
public struct JointSettings_3d {
    /// The axis that `b` twists about, as a unit vector along the own axes of `a`.
    axis: vec3f,
    /// How far the points move apart per unit of force. Zero keeps them together.
    compliance: f32,
    /// Orientation of `b` relative to `a` at rest, where bend and twist are zero. This is
    /// `quat_mul(quat_conjugate(a), b)` with the orientations of both bodies at rest.
    rest: vec4f,
    /// How far the axis may tilt freely, in radians. Zero holds it, and 4 leaves it free.
    bend_limit: f32,
    /// Lower limit of the twist in radians, from -π to π. Use -4 for no limit.
    lowest_twist: f32,
    /// Upper limit of the twist in radians, not below `lowest_twist`. Use 4 for no limit. If
    /// both limits are equal, the joint holds that angle.
    highest_twist: f32,
    /// Angle in radians that the axis tilts past `bend_limit` per unit of torque. Zero stops
    /// it at the limit.
    bend_compliance: f32,
    /// Angle in radians that the twist passes a limit per unit of torque. Zero stops it at the
    /// limit.
    twist_compliance: f32,
}

/// How far `b` has turned relative to `a` since rest.
public struct JointAngles_3d {
    /// The joint's axis on `a`, as a unit vector along the scene's axes.
    axis: vec3f,
    /// The tilt of the axis on `b`, along the scene's axes. The vector is the axis of the
    /// tilt, perpendicular to `axis`, and its length is the angle in radians.
    bend: vec3f,
    /// The turn about `axis` in radians, from -π to π. Turning is right-handed.
    twist: f32,
}

/// Returns how far `b` has bent and twisted relative to `a`, given both orientations.
///
/// Near a bend of half a turn the twist has no clear meaning and can jump.
@must_use
public fn joint_angles_3d(a: vec4f, b: vec4f, settings: JointSettings_3d) -> JointAngles_3d {
    // `turn` takes the resting orientation of `b` to its current one.
    let axis = quat_rotate(a, settings.axis);
    let turn = quat_mul(b, quat_conjugate(quat_mul(a, settings.rest)));
    let along = dot(turn.xyz, axis);

    // Split off the twist, which happens first. What remains is the bend.
    let size = length(vec2f(along, turn.w));
    if size < 1e-6 {
        return JointAngles_3d(axis, quat_to_rotation_vector(turn), 0.0);
    }
    let twist = vec4f(along * axis, turn.w) / size;
    let bend = quat_to_rotation_vector(quat_mul(turn, quat_conjugate(twist)));
    return JointAngles_3d(axis, bend, dot(quat_to_rotation_vector(twist), axis));
}

/// Returns the twist that brings the bodies back within the joint's limits. Apply it to `a`
/// and its negative to `b`, with `rigid_turn_3d` or `rigid_shift_3d`.
///
/// The result is along the scene's axes in mass times length squared. It is zero within the
/// limits, and if neither body can turn. `dt` is the length of the step in seconds and must
/// be positive. Solve once per step. The limits in `gale_physics::solvers::xpbd` apply.
@must_use
public fn joint_twist_3d(a: JointEnd_3d, b: JointEnd_3d, settings: JointSettings_3d, dt: f32) -> vec3f {
    // Measure how far each part is past its limit.
    let angles = joint_angles_3d(a.pose.orientation, b.pose.orientation, settings);
    let bend_angle = length(angles.bend);
    let bend_held = settings.bend_limit <= 0.0 || bend_angle > settings.bend_limit;
    let twist_excess = angles.twist - clamp(angles.twist, settings.lowest_twist, settings.highest_twist);
    let twist_held = settings.lowest_twist == settings.highest_twist || twist_excess != 0.0;
    let can_turn = any(a.body.inverse_inertia + b.body.inverse_inertia > vec3f(0.0));
    if !can_turn || !(bend_held || twist_held) {
        return vec3f(0.0);
    }
    var bend_excess = angles.bend;
    if settings.bend_limit > 0.0 && bend_held {
        bend_excess *= 1.0 - settings.bend_limit / bend_angle;
    }

    // Work along the joint's axis and two directions across it. The matrix says how the
    // bodies turn relative to each other for a twist about each of the three.
    let basis = orthonormal_basis(angles.axis);
    var response = turning_matrix(a, basis) + turning_matrix(b, basis);
    var excess = vec3f(dot(bend_excess, basis[0]), dot(bend_excess, basis[1]), twist_excess);
    let softness = vec2f(settings.bend_compliance, settings.twist_compliance) / (dt * dt);
    response[0].x += softness.x;
    response[1].y += softness.x;
    response[2].z += softness.y;

    // Take out the directions that are free, so that they get no twist.
    if !bend_held {
        response = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, response[2].z));
        excess = vec3f(0.0, 0.0, excess.z);
    } else if !twist_held {
        response = mat3x3f(vec3f(response[0].xy, 0.0), vec3f(response[1].xy, 0.0), vec3f(0.0, 0.0, 1.0));
        excess.z = 0.0;
    }
    return basis * positive_definite_solve_3x3(response, excess);
}

/// Returns the push that brings the joint's two points together. Apply it to `a` at its
/// point, and its negative to `b` at its point, with `rigid_push_3d` or `rigid_shift_3d`.
///
/// The result is along the scene's axes in mass times length. It is zero if both bodies have
/// zero inverse mass.
///
/// - `compliance` is how far the points move apart per unit of force. Zero closes the gap.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// Solve once per step. The limits in `gale_physics::solvers::xpbd` and
/// `gale_physics::dynamics::rigid_body::rigid_inverse_mass_matrix_3d` apply.
@must_use
public fn joint_push_3d(a: JointEnd_3d, b: JointEnd_3d, compliance: f32, dt: f32) -> vec3f {
    if a.body.inverse_mass + b.body.inverse_mass <= 0.0 {
        return vec3f(0.0);
    }

    // Subtract similar numbers first to keep precision far from the origin.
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

// Returns how the body turns for a twist about each column of `basis`, measured along those
// same columns.
fn turning_matrix(end: JointEnd_3d, basis: mat3x3f) -> mat3x3f {
    let own = transpose(quat_to_mat3(end.pose.orientation)) * basis;
    let turning = mat3x3f(
        end.body.inverse_inertia * own[0],
        end.body.inverse_inertia * own[1],
        end.body.inverse_inertia * own[2],
    );
    return transpose(own) * turning;
}
