// Check joint angles and positions against hand calculations and independent simulations.

import gale_physics::constraints::joint::{
    JointAngles_3d,
    JointEnd_3d,
    JointSettings_3d,
    joint_angles_3d,
    joint_push_3d,
    joint_twist_3d
};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_point_position_3d,
    rigid_shift_3d,
    rigid_step_3d
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_f32, approx_eq_abs_vec3f};
import nibe_gpu::transforms::quaternion::{
    quat_apply_rotation_vector,
    quat_from_rotation_vector,
    quat_mul,
    quat_rotate
};

const upright = vec4f(0.0, 0.0, 0.0, 1.0);
const up = vec3f(0.0, 1.0, 0.0);
const immovable = RigidBody_3d(vec3f(0.0), 0.0);

// For this 2 kg body the x, y and z moments of inertia are 1, 4 and 2 kg m² respectively.
const uneven = RigidBody_3d(vec3f(1.0, 0.25, 0.5), 0.5);

fn hinge(lowest: f32, highest: f32) -> JointSettings_3d {
    return JointSettings_3d(up, 0.0, upright, 0.0, lowest, highest, 0.0, 0.0);
}

fn end(orientation: vec4f, body: RigidBody_3d) -> JointEnd_3d {
    return JointEnd_3d(RigidPose_3d(vec3f(0.0), orientation), body, vec3f(0.0));
}

// Hold `a` upright and fixed while correcting `b`. Repeat because one pass removes only part of a
// large angle.
fn settle(b: vec4f, body: RigidBody_3d, settings: JointSettings_3d, repeats: u32) -> vec4f {
    var state = RigidState_3d(RigidPose_3d(vec3f(0.0), b), vec3f(0.0), vec3f(0.0));
    for (var i = 0u; i < repeats; i++) {
        let twist = joint_twist_3d(end(upright, immovable), end(state.pose.orientation, body), settings, 0.1);
        state = rigid_shift_3d(state, body, RigidLoad_3d(vec3f(0.0), -twist), 0.1);
    }
    return state.pose.orientation;
}

// An independent program used rotation matrices to build `b`. It started at rest relative to a
// tilted `a`, twisted 0.9 about the joint axis and tilted 0.25 about a perpendicular axis.
@expects(vec3(true))
fn test_joint_angles() -> vec3<bool> {
    let a = vec4f(0.19429939, -0.0971497, 0.34002393, 0.91498274);
    let b = vec4f(0.16260656, 0.33192224, 0.43027693, 0.82355844);
    let rest = vec4f(0.14782205, 0.04927402, -0.24637008, 0.95656808);
    let settings = JointSettings_3d(vec3f(0.0, 0.6, 0.8), 0.0, rest, 0.0, 0.0, 0.0, 0.0, 0.0);
    let same = joint_angles_3d(a, b, settings);
    let negated = joint_angles_3d(a, -b, settings);
    return vec3(
        approx_eq_abs_vec3f(same.axis, vec3f(-0.43250875, 0.07865567, 0.89819233), 1e-5),
        approx_eq_abs_vec3f(same.bend, vec3f(0.0, 0.24904689, -0.0218093), 1e-4)
            && approx_eq_abs_vec3f(negated.bend, vec3f(0.0, 0.24904689, -0.0218093), 1e-4),
        approx_eq_abs_f32(same.twist, 0.9, 1e-3) && approx_eq_abs_f32(negated.twist, 0.9, 1e-3),
    );
}

// The twists 3 and -3 radians approach half a turn from opposite directions.
@expects(vec2(true))
fn test_joint_angles_near_half_a_turn() -> vec2<bool> {
    let ahead = joint_angles_3d(upright, quat_from_rotation_vector(3.0 * up), hinge(0.0, 0.0));
    let back = joint_angles_3d(upright, quat_from_rotation_vector(-3.0 * up), hinge(0.0, 0.0));
    return vec2(approx_eq_abs_f32(ahead.twist, 3.0, 2e-3), approx_eq_abs_f32(back.twist, -3.0, 2e-3));
}

// A y hinge should remove the 0.1 tilt about x and preserve the 0.5 twist. Correcting the tilt
// takes a twist perpendicular to y. Since y is a principal axis of `b`, that correction leaves
// the angle about y unchanged.
@expects(vec3(true))
fn test_joint_hinge_straightens() -> vec3<bool> {
    let start = quat_mul(quat_from_rotation_vector(vec3f(0.1, 0.0, 0.0)), quat_from_rotation_vector(0.5 * up));
    let angles = joint_angles_3d(upright, settle(start, uneven, hinge(-4.0, 4.0), 1u), hinge(-4.0, 4.0));
    let within = joint_twist_3d(
        end(upright, immovable),
        end(quat_from_rotation_vector(0.5 * up), uneven),
        hinge(0.4, 0.6),
        0.1,
    );
    return vec3(
        length(angles.bend) < 1e-3,
        approx_eq_abs_f32(angles.twist, 0.5, 2e-3),
        length(within) < 1e-6,
    );
}

// Returns the twist remaining after the hinge corrects the starting orientation.
fn settled_twist(start: vec4f, settings: JointSettings_3d, repeats: u32) -> f32 {
    return joint_angles_3d(upright, settle(start, uneven, settings, repeats), settings).twist;
}

// Starting at 0.5, the hinge should stop at 0.3 with that upper limit or 0.6 with that lower
// limit. Equal limits hold the hinge at their common angle.
@expects(true)
fn test_joint_upper_limit() -> bool {
    return approx_eq_abs_f32(settled_twist(quat_from_rotation_vector(0.5 * up), hinge(-0.2, 0.3), 3u), 0.3, 1e-3);
}

@expects(true)
fn test_joint_lower_limit() -> bool {
    return approx_eq_abs_f32(settled_twist(quat_from_rotation_vector(0.5 * up), hinge(0.6, 1.0), 3u), 0.6, 1e-3);
}

@expects(true)
fn test_joint_equal_limits() -> bool {
    return approx_eq_abs_f32(settled_twist(quat_from_rotation_vector(0.5 * up), hinge(0.2, 0.2), 3u), 0.2, 1e-3);
}

// The body's y and z axes are tilted. A twist about scene z alone would also turn the body about
// y. The fixed joint must remove the 0.1 tilt about z while keeping the already correct angle
// about y.
@expects(vec2(true))
fn test_joint_holds_an_angle_that_is_already_right() -> vec2<bool> {
    let rest = vec4f(0.6, 0.0, 0.0, 0.8);
    let fixed = JointSettings_3d(up, 0.0, rest, 0.0, 0.0, 0.0, 0.0, 0.0);
    let start = quat_mul(quat_from_rotation_vector(vec3f(0.0, 0.0, 0.1)), rest);
    let angles = joint_angles_3d(upright, settle(start, uneven, fixed, 1u), fixed);
    return vec2(abs(angles.twist) < 1e-3, length(angles.bend) < 1e-3);
}

// A twist of 3.2 wraps to -3.083. The upper limit of 3.1 is only 0.1 away, closer than the lower
// limit of 0. The hinge should return to the nearer limit in either direction. Negating a
// quaternion leaves its orientation unchanged.
@expects(true)
fn test_joint_upper_limit_across_half_a_turn() -> bool {
    let start = quat_from_rotation_vector(3.2 * up);
    return approx_eq_abs_f32(settled_twist(start, hinge(0.0, 3.1), 1u), 3.1, 1e-3);
}

@expects(true)
fn test_joint_upper_limit_with_negated_quaternion() -> bool {
    let start = -quat_from_rotation_vector(3.2 * up);
    return approx_eq_abs_f32(settled_twist(start, hinge(0.0, 3.1), 1u), 3.1, 1e-3);
}

@expects(true)
fn test_joint_lower_limit_across_half_a_turn() -> bool {
    let start = quat_from_rotation_vector(-3.2 * up);
    return approx_eq_abs_f32(settled_twist(start, hinge(-3.1, 0.0), 1u), -3.1, 1e-3);
}

// With no upper stop, the range runs from -1 to π. From -1.9 the lower limit is 0.9 away and the
// route around to π is 1.24. The shorter correction ends at the lower limit.
@expects(true)
fn test_joint_single_limit() -> bool {
    let start = quat_from_rotation_vector(-1.9 * up);
    return approx_eq_abs_f32(settled_twist(start, hinge(-1.0, 4.0), 3u), -1.0, 1e-3);
}

// Check a single stop on a hinge whose range spans almost a full turn.
@expects(true)
fn test_joint_single_limit_far_from_rest() -> bool {
    let start = quat_from_rotation_vector(-2.6 * up);
    return approx_eq_abs_f32(settled_twist(start, hinge(-2.5, 4.0), 1u), -2.5, 1e-3);
}

// The same twist turns this body four times as far about z as about x or y.
const slim = RigidBody_3d(vec3f(0.25, 0.25, 1.0), 1.0);
const along_z = vec3f(0.0, 0.0, 1.0);

fn slanted(bend_limit: f32, lowest: f32, highest: f32) -> JointSettings_3d {
    // A 45° rotation about y at rest puts the body's axes at an angle to the joint's axes.
    let rest = quat_from_rotation_vector(vec3f(0.0, 0.7853982, 0.0));
    return JointSettings_3d(along_z, 0.0, rest, bend_limit, lowest, highest, 0.0, 0.0);
}

fn settle_slanted(tilt: f32, twist: f32, settings: JointSettings_3d) -> JointAngles_3d {
    let turn = quat_mul(quat_from_rotation_vector(vec3f(tilt, 0.0, 0.0)), quat_from_rotation_vector(twist * along_z));
    return joint_angles_3d(upright, settle(quat_mul(turn, settings.rest), slim, settings, 1u), settings);
}

// This joint allows any bend but no twist. At a bend of 120°, one correction should remove the
// 0.01 twist without changing the bend. Correcting along the axis of `a` alone would increase it.
@expects(vec2(true))
fn test_joint_holds_twist_while_bent() -> vec2<bool> {
    let settings = JointSettings_3d(along_z, 0.0, upright, 4.0, 0.0, 0.0, 0.0, 0.0);
    let bent = quat_from_rotation_vector(vec3f(2.0943951, 0.0, 0.0));
    let start = quat_mul(bent, quat_from_rotation_vector(0.01 * along_z));
    let angles = joint_angles_3d(upright, settle(start, slim, settings, 1u), settings);
    return vec2(abs(angles.twist) < 1e-5, approx_eq_abs_f32(length(angles.bend), 2.0943951, 1e-3));
}

// Straightening this body changes its twist by 0.6 times the tilt. Starting from -0.001, the twist
// would cross 0, so the stop must hold it at 0. Starting from 0.001, it moves back into range
// without the stop. A separate double-precision program gives -0.004999 for this case.
@expects(true)
fn test_joint_stop_holds_what_straightening_adds() -> bool {
    let stopped = settle_slanted(-0.01, -0.001, slanted(0.0, -1.0, 0.0));
    return approx_eq_abs_f32(stopped.twist, 0.0, 1e-5) && length(stopped.bend) < 1e-4;
}

@expects(true)
fn test_joint_stop_pushes_only_inwards() -> bool {
    let left = settle_slanted(0.01, 0.001, slanted(0.0, -1.0, 0.0));
    return approx_eq_abs_f32(left.twist, -0.004999, 1e-5) && length(left.bend) < 1e-4;
}

// Removing a twist of 0.02 reduces a tilt of 0.102 below the 0.1 limit. The stop should let it
// continue to 0.09001, as calculated by the same program. With the opposite tilt, correcting
// twist increases the bend and both stops must hold.
@expects(true)
fn test_joint_bend_limit_pushes_only_inwards() -> bool {
    let left = settle_slanted(0.102, 0.02, slanted(0.1, -1.0, 0.0));
    return approx_eq_abs_f32(length(left.bend), 0.09001, 2e-5) && abs(left.twist) < 2e-5;
}

// The initial tilt is in range. Correcting twist alone would raise the tilt to 0.111.
@expects(true)
fn test_joint_bend_limit_holds_what_untwisting_adds() -> bool {
    let stopped = settle_slanted(-0.099, 0.02, slanted(0.1, -1.0, 0.0));
    return approx_eq_abs_f32(length(stopped.bend), 0.1, 2e-5) && abs(stopped.twist) < 2e-5;
}

// Straightening takes the twist from 3.14 to 3.146, just past half a turn. This wraps to
// -3.137186, inside the allowed range, so the stop should stay inactive.
@expects(true)
fn test_joint_straightens_across_half_a_turn() -> bool {
    let turned = settle_slanted(0.01, 3.14, slanted(0.0, -3.14, 0.1));
    return approx_eq_abs_f32(turned.twist, -3.137186, 1e-4) && length(turned.bend) < 1e-4;
}

@expects(true)
fn test_joint_holds_both_limits() -> bool {
    let stopped = settle_slanted(-0.102, 0.02, slanted(0.1, -1.0, 0.0));
    return approx_eq_abs_f32(length(stopped.bend), 0.1, 2e-5) && abs(stopped.twist) < 2e-5;
}

// Both bodies have a moment of inertia of 4 kg m² about y. They share the excess of 0.2 equally,
// turning in opposite directions from 0 to 0.1 and from 0.5 to 0.4 to reach the same limit.
@expects(vec2(true))
fn test_joint_turns_both_bodies() -> vec2<bool> {
    let start = quat_from_rotation_vector(0.5 * up);
    let twist = joint_twist_3d(end(upright, uneven), end(start, uneven), hinge(0.0, 0.3), 0.1);

    // Turning either body by 0.1 radians requires a twist of 0.1 × 4 = 0.4.
    let backwards = joint_twist_3d(end(start, uneven), end(upright, uneven), hinge(-0.3, 0.0), 0.1);
    return vec2(approx_eq_abs_vec3f(twist, 0.4 * up, 2e-3), approx_eq_abs_vec3f(backwards, -0.4 * up, 2e-3));
}

// A cone limit of 0.1 allows a tilt of 0.05 without correction. A tilt of 0.3 about (0.6, 0, 0.8)
// should return to 0.1 about that axis because the body turns equally easily in all directions.
@expects(vec3(true))
fn test_joint_bend_limit() -> vec3<bool> {
    let cone = JointSettings_3d(up, 0.0, upright, 0.1, -4.0, 4.0, 0.0, 0.0);
    let ball = RigidBody_3d(vec3f(1.0), 1.0);
    let tilt = vec3f(0.6, 0.0, 0.8);
    let small = joint_twist_3d(
        end(upright, immovable),
        end(quat_from_rotation_vector(0.05 * tilt), ball),
        cone,
        0.1,
    );
    let start = quat_mul(quat_from_rotation_vector(0.3 * tilt), quat_from_rotation_vector(0.7 * up));
    let settled = joint_angles_3d(upright, settle(start, ball, cone, 3u), cone);
    return vec3(
        all(small == vec3f(0.0)),
        approx_eq_abs_vec3f(settled.bend, 0.1 * tilt, 1e-3),
        approx_eq_abs_f32(settled.twist, 0.7, 2e-3),
    );
}

// For inverse moment `w` and compliance `c`, the fraction of error removed is
// `w / (w + c / dt²)`.
// About y, `w` is 0.25 and `c / dt²` = 0.0075 / 0.01 = 0.75. This removes a quarter of the
// twist, taking 0.2 to 0.15. About x, `w` is 1 and `c / dt²` = 0.03 / 0.01 = 3. Removing a
// quarter of the tilt takes 0.1 to 0.075.
const soft = JointSettings_3d(up, 0.0, upright, 0.0, 0.0, 0.0, 0.03, 0.0075);

@expects(true)
fn test_joint_twist_compliance() -> bool {
    return approx_eq_abs_f32(settled_twist(quat_from_rotation_vector(0.2 * up), soft, 1u), 0.15, 2e-4);
}

@expects(true)
fn test_joint_bend_compliance() -> bool {
    let tilted = settle(quat_from_rotation_vector(vec3f(0.1, 0.0, 0.0)), uneven, soft, 1u);
    return approx_eq_abs_vec3f(joint_angles_3d(upright, tilted, soft).bend, vec3f(0.075, 0.0, 0.0), 1e-4);
}

// A fixed joint needs both an axis and a resting orientation. Without either, the tilt remains.
@expects(vec2(true))
fn test_joint_without_axis_or_rest() -> vec2<bool> {
    let a = end(upright, immovable);
    let b = end(quat_from_rotation_vector(vec3f(0.1, 0.0, 0.2)), uneven);
    let no_axis = JointSettings_3d(vec3f(0.0), 0.0, upright, 0.0, 0.0, 0.0, 0.0, 0.0);
    let no_rest = JointSettings_3d(up, 0.0, vec4f(0.0), 0.0, 0.0, 0.0, 0.0, 0.0);
    return vec2(
        all(joint_twist_3d(a, b, no_axis, 0.1) == vec3f(0.0)),
        all(joint_twist_3d(a, b, no_rest, 0.1) == vec3f(0.0)),
    );
}

// When neither body can move, the correction should be zero to avoid division by zero.
@expects(vec2(true))
fn test_joint_between_immovable_bodies() -> vec2<bool> {
    let a = JointEnd_3d(RigidPose_3d(vec3f(0.0), upright), immovable, vec3f(1.0));
    let b = JointEnd_3d(RigidPose_3d(vec3f(5.0), quat_from_rotation_vector(vec3f(1.0))), immovable, vec3f(2.0));
    return vec2(
        all(joint_twist_3d(a, b, hinge(0.0, 0.0), 0.1) == vec3f(0.0)),
        all(joint_push_3d(a, b, 0.0, 0.1) == vec3f(0.0)),
    );
}

// Closing the gap (0.001, -0.002, 0.003) moves and turns both bodies. The pushes are internal, so
// the common centre of mass stays put. Thus 2 times one displacement plus 4 times the other must
// equal zero.
@expects(vec3(true))
fn test_joint_push_closes_the_gap() -> vec3<bool> {
    let heavy = RigidBody_3d(vec3f(0.2, 0.1, 0.4), 0.25);
    let turned = quat_from_rotation_vector(vec3f(0.3, -0.5, 0.2));
    let a_point = vec3f(1.0, -0.5, 0.3);
    let b_point = vec3f(-0.4, 0.8, 0.6);
    let a = RigidState_3d(RigidPose_3d(vec3f(2.0, 1.0, -1.0), upright), vec3f(0.0), vec3f(0.0));

    // Start `b` with a small gap between the two attachment points.
    let joint = rigid_point_position_3d(a.pose, a_point) + vec3f(0.001, -0.002, 0.003);
    let b_start = RigidPose_3d(joint - quat_rotate(turned, b_point), turned);
    let b = RigidState_3d(b_start, vec3f(0.0), vec3f(0.0));

    let push = joint_push_3d(JointEnd_3d(a.pose, uneven, a_point), JointEnd_3d(b.pose, heavy, b_point), 0.0, 0.1);
    let next_a = rigid_shift_3d(a, uneven, rigid_force_at_3d(a_point, push), 0.1);
    let next_b = rigid_shift_3d(b, heavy, rigid_force_at_3d(quat_rotate(turned, b_point), -push), 0.1);
    let gap = rigid_point_position_3d(next_b.pose, b_point) - rigid_point_position_3d(next_a.pose, a_point);
    let shift = 2.0 * (next_a.pose.position - a.pose.position) + 4.0 * (next_b.pose.position - b.pose.position);
    return vec3(
        length(gap) < 1e-5,
        length(next_a.pose.position - a.pose.position) > 1e-4,
        approx_eq_abs_vec3f(shift, vec3f(0.0), 5e-6),
    );
}

// Joining the centres allows only translation under the push. The inverse masses sum to 0.5 +
// 0.25 = 0.75. Compliance of 0.0025 adds 0.0025 / 0.1² = 0.25, so divide the gap by 1 to get the
// push.
@expects(true)
fn test_joint_push_compliance() -> bool {
    let a = JointEnd_3d(RigidPose_3d(vec3f(1.0, 0.0, 0.0), upright), uneven, vec3f(0.0));
    let b = JointEnd_3d(
        RigidPose_3d(vec3f(1.2, -0.4, 0.6), quat_from_rotation_vector(vec3f(1.0, 0.0, 0.0))),
        RigidBody_3d(vec3f(1.0), 0.25),
        vec3f(0.0),
    );
    return approx_eq_abs_vec3f(joint_push_3d(a, b, 0.0025, 0.1), vec3f(0.2, -0.4, 0.6), 1e-5);
}

struct Bent {
    state: RigidState_3d,
    furthest: f32,
}

// Mount a 2 m tall, 3 kg pole on a springy foot at the origin. With gravity off, apply 10 N along
// x at the centre.
fn bend_pole(steps: u32, damping: f32, dt: f32) -> Bent {
    let pole = RigidBody_3d(1.0 / vec3f(1.0, 0.01, 1.0), 1.0 / 3.0);
    let foot = vec3f(0.0, -1.0, 0.0);
    let spring = JointSettings_3d(up, 0.0, upright, 0.0, 0.0, 0.0, 0.01, 0.01);
    let ground = JointEnd_3d(RigidPose_3d(vec3f(0.0), upright), immovable, vec3f(0.0));
    var state = RigidState_3d(RigidPose_3d(vec3f(0.0, 1.0, 0.0), upright), vec3f(0.0), vec3f(0.0));
    var furthest = 0.0;
    for (var i = 0u; i < steps; i++) {
        state.velocity *= 1.0 - damping * dt;
        state.spin *= 1.0 - damping * dt;
        state = rigid_step_3d(state, pole, RigidLoad_3d(vec3f(10.0, 0.0, 0.0), vec3f(0.0)), vec3f(0.0), dt);
        let twist = joint_twist_3d(ground, JointEnd_3d(state.pose, pole, foot), spring, dt);
        state = rigid_shift_3d(state, pole, RigidLoad_3d(vec3f(0.0), -twist), dt);
        let push = joint_push_3d(ground, JointEnd_3d(state.pose, pole, foot), 0.0, dt);
        let arm = quat_rotate(state.pose.orientation, foot);
        state = rigid_shift_3d(state, pole, rigid_force_at_3d(arm, -push), dt);
        furthest = max(furthest, state.pose.position.x);
    }
    return Bent(state, furthest);
}

// At angle a, the force exerts 10 N × 1 m × cos(a) about the foot. The foot bends 0.01 radians
// per N m, so at rest a = 0.1 × cos(a) ≈ 0.0995 radians. The centre moves sin(a) ≈ 0.09934 m.
//
// Without damping the pole swings twice as far. Its moment about the foot is 1 + 3 × 1² = 4 kg
// m², giving angular frequency √(1 / (0.01 × 4)) = 5 rad/s. After π / 5 ≈ 0.63 s it reaches about
// 0.2 radians or 0.198 m. After a full cycle of 1.26 s it's near zero again.
//
// Run the pole simulation only once per test. On Apple Silicon, calling the same looping function
// several times in a shader can give incorrect results.
@expects(true)
fn test_joint_springy_pole_at_rest() -> bool {
    let rest = bend_pole(2000u, 5.0, 0.002);
    return approx_eq_abs_f32(rest.state.pose.position.x, 0.09934, 5e-4);
}

@expects(true)
fn test_joint_springy_pole_swings_out() -> bool {
    let swing = bend_pole(315u, 0.0, 0.002);
    return swing.state.pose.position.x > 0.185 && swing.state.pose.position.x < 0.2;
}

@expects(true)
fn test_joint_springy_pole_swings_back() -> bool {
    let back = bend_pole(628u, 0.0, 0.002);
    return abs(back.state.pose.position.x) < 0.015 && back.furthest > 0.185;
}
