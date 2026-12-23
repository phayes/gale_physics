// Each test explains how to work out the expected angles and positions by hand.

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

// This 2 kg body has moments of inertia of 1, 4 and 2 kg m² about its x, y and z axes.
const uneven = RigidBody_3d(vec3f(1.0, 0.25, 0.5), 0.5);

fn hinge(lowest: f32, highest: f32) -> JointSettings_3d {
    return JointSettings_3d(up, 0.0, upright, 0.0, lowest, highest, 0.0, 0.0);
}

fn end(orientation: vec4f, body: RigidBody_3d) -> JointEnd_3d {
    return JointEnd_3d(RigidPose_3d(vec3f(0.0), orientation), body, vec3f(0.0));
}

// Turns `b` as the joint asks, with `a` immovable and upright. Repeats the correction because
// one pass reduces large angles only partly.
fn settle(b: vec4f, body: RigidBody_3d, settings: JointSettings_3d, repeats: u32) -> vec4f {
    var state = RigidState_3d(RigidPose_3d(vec3f(0.0), b), vec3f(0.0), vec3f(0.0));
    for (var i = 0u; i < repeats; i++) {
        let twist = joint_twist_3d(end(upright, immovable), end(state.pose.orientation, body), settings, 0.1);
        state = rigid_shift_3d(state, body, RigidLoad_3d(vec3f(0.0), -twist), 0.1);
    }
    return state.pose.orientation;
}

// A separate program built `b` from rotation matrices: rest relative to a tilted `a`, then a
// twist of 0.9 about the joint's axis, then a tilt of 0.25 at right angles to it.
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

// Twists of 3 and -3 radians are near half a turn on either side.
@expects(vec2(true))
fn test_joint_angles_near_half_a_turn() -> vec2<bool> {
    let ahead = joint_angles_3d(upright, quat_from_rotation_vector(3.0 * up), hinge(0.0, 0.0));
    let back = joint_angles_3d(upright, quat_from_rotation_vector(-3.0 * up), hinge(0.0, 0.0));
    return vec2(approx_eq_abs_f32(ahead.twist, 3.0, 2e-3), approx_eq_abs_f32(back.twist, -3.0, 2e-3));
}

// A hinge about y straightens a tilt of 0.1 about x but leaves the twist of 0.5 alone. A tilt
// of `b` about a direction across y needs a twist across y, and y is a principal axis of `b`,
// so the angle about y stays the same.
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

// Starts with a twist and returns the twist that the hinge leaves.
fn settled_twist(start: vec4f, settings: JointSettings_3d, repeats: u32) -> f32 {
    return joint_angles_3d(upright, settle(start, uneven, settings, repeats), settings).twist;
}

// A twist of 0.5 passes an upper limit of 0.3 and a lower limit of 0.6. It must end on the
// limit. A joint with equal limits holds that angle.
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

// The body's own y and z axes are slanted, so a twist about the scene's z axis alone would also
// turn it about y. A fixed joint must hold y while it takes out a tilt of 0.1 about z, even
// though the angle about y is exactly right at the start.
@expects(vec2(true))
fn test_joint_holds_an_angle_that_is_already_right() -> vec2<bool> {
    let rest = vec4f(0.6, 0.0, 0.0, 0.8);
    let fixed = JointSettings_3d(up, 0.0, rest, 0.0, 0.0, 0.0, 0.0, 0.0);
    let start = quat_mul(quat_from_rotation_vector(vec3f(0.0, 0.0, 0.1)), rest);
    let angles = joint_angles_3d(upright, settle(start, uneven, fixed, 1u), fixed);
    return vec2(abs(angles.twist) < 1e-3, length(angles.bend) < 1e-3);
}

// Angles go round: a twist of 3.2 reads as -3.083. It is 0.1 past an upper limit of 3.1 and must
// go back there, not the long way to the lower limit of 0. The same holds the other way round.
// Both signs of a quaternion mean the same orientation.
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

// Without an upper limit, a hinge may turn from -1 all the way up to π. A twist of -1.9 is 0.9
// below the lower limit, and 1.24 past π on the other way round. It must go to the lower limit.
@expects(true)
fn test_joint_single_limit() -> bool {
    let start = quat_from_rotation_vector(-1.9 * up);
    return approx_eq_abs_f32(settled_twist(start, hinge(-1.0, 4.0), 3u), -1.0, 1e-3);
}

// A single limit must also work where the hinge can turn almost all the way round.
@expects(true)
fn test_joint_single_limit_far_from_rest() -> bool {
    let start = quat_from_rotation_vector(-2.6 * up);
    return approx_eq_abs_f32(settled_twist(start, hinge(-2.5, 4.0), 1u), -2.5, 1e-3);
}

// This body turns four times as easily about its z axis as about the other two.
const slim = RigidBody_3d(vec3f(0.25, 0.25, 1.0), 1.0);
const along_z = vec3f(0.0, 0.0, 1.0);

fn slanted(bend_limit: f32, lowest: f32, highest: f32) -> JointSettings_3d {
    // At rest, the body is turned by 45° about y, so its axes are slanted to the joint's.
    let rest = quat_from_rotation_vector(vec3f(0.0, 0.7853982, 0.0));
    return JointSettings_3d(along_z, 0.0, rest, bend_limit, lowest, highest, 0.0, 0.0);
}

fn settle_slanted(tilt: f32, twist: f32, settings: JointSettings_3d) -> JointAngles_3d {
    let turn = quat_mul(quat_from_rotation_vector(vec3f(tilt, 0.0, 0.0)), quat_from_rotation_vector(twist * along_z));
    return joint_angles_3d(upright, settle(quat_mul(turn, settings.rest), slim, settings, 1u), settings);
}

// A joint that bends freely but must not twist is bent by 120°. One correction must remove the
// twist of 0.01 and leave the bend alone. A twist about the axis of `a` alone would increase it.
@expects(vec2(true))
fn test_joint_holds_twist_while_bent() -> vec2<bool> {
    let settings = JointSettings_3d(along_z, 0.0, upright, 4.0, 0.0, 0.0, 0.0, 0.0);
    let bent = quat_from_rotation_vector(vec3f(2.0943951, 0.0, 0.0));
    let start = quat_mul(bent, quat_from_rotation_vector(0.01 * along_z));
    let angles = joint_angles_3d(upright, settle(start, slim, settings, 1u), settings);
    return vec2(abs(angles.twist) < 1e-5, approx_eq_abs_f32(length(angles.bend), 2.0943951, 1e-3));
}

// Straightening a tilt of this body also changes its twist by half as much. In the first case,
// that carries the twist from -0.001 past the limit of 0, so the stop must hold it there. In the
// second, it carries the twist from 0.001 back inside the limits, so the stop must do nothing. A
// separate double-precision program gives a twist of -0.004999.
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

// Taking out a twist of 0.02 brings a tilt of 0.102 back inside its limit of 0.1. The limit must
// not hold the tilt there. The same program gives a tilt of 0.09001. Tilted the other way, the
// twist adds to the tilt, and both stops must hold.
@expects(true)
fn test_joint_bend_limit_pushes_only_inwards() -> bool {
    let left = settle_slanted(0.102, 0.02, slanted(0.1, -1.0, 0.0));
    return approx_eq_abs_f32(length(left.bend), 0.09001, 2e-5) && abs(left.twist) < 2e-5;
}

// This tilt is within its limit, but taking out the twist alone would carry it to 0.111.
@expects(true)
fn test_joint_bend_limit_holds_what_untwisting_adds() -> bool {
    let stopped = settle_slanted(-0.099, 0.02, slanted(0.1, -1.0, 0.0));
    return approx_eq_abs_f32(length(stopped.bend), 0.1, 2e-5) && abs(stopped.twist) < 2e-5;
}

// Straightening the tilt carries a twist of 3.14 past half a turn, to 3.146. That reads as
// -3.137186, which is within the limits, so the stop must do nothing.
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

// Turning the other body the other way must give the same limit. Both bodies have a moment of
// 4 kg m² about y, so each turns by half of the excess of 0.2: from 0 to 0.1 and from 0.5 to 0.4.
@expects(vec2(true))
fn test_joint_turns_both_bodies() -> vec2<bool> {
    let start = quat_from_rotation_vector(0.5 * up);
    let twist = joint_twist_3d(end(upright, uneven), end(start, uneven), hinge(0.0, 0.3), 0.1);

    // The correction of 0.1 radians takes a twist of 0.1 × 4 = 0.4.
    let backwards = joint_twist_3d(end(start, uneven), end(upright, uneven), hinge(-0.3, 0.0), 0.1);
    return vec2(approx_eq_abs_vec3f(twist, 0.4 * up, 2e-3), approx_eq_abs_vec3f(backwards, -0.4 * up, 2e-3));
}

// A cone of 0.1 lets a ball joint tilt by 0.05 freely. A tilt of 0.3 about (0.6, 0, 0.8)
// comes back to 0.1 about the same direction, because this body turns equally easily about
// every axis.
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

// With compliance `c`, a correction removes `w / (w + c / dt²)` of the error, where `w` is the
// inverse moment. About y, `w` is 0.25 and `c / dt²` = 0.0075 / 0.01 = 0.75. This removes a
// quarter: a twist of 0.2 becomes 0.15. About x, `w` is 1 and `c / dt²` = 0.03 / 0.01 = 3, which
// also removes a quarter: a tilt of 0.1 becomes 0.075.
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

// A fixed joint without an axis or a resting orientation leaves a tilted body alone.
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

// Two immovable bodies give zero instead of dividing by zero.
@expects(vec2(true))
fn test_joint_between_immovable_bodies() -> vec2<bool> {
    let a = JointEnd_3d(RigidPose_3d(vec3f(0.0), upright), immovable, vec3f(1.0));
    let b = JointEnd_3d(RigidPose_3d(vec3f(5.0), quat_from_rotation_vector(vec3f(1.0))), immovable, vec3f(2.0));
    return vec2(
        all(joint_twist_3d(a, b, hinge(0.0, 0.0), 0.1) == vec3f(0.0)),
        all(joint_push_3d(a, b, 0.0, 0.1) == vec3f(0.0)),
    );
}

// Both bodies move and turn to close the gap of (0.001, -0.002, 0.003). Pushes between them
// don't move their common centre of mass, so 2 times one movement plus 4 times the other
// must be zero.
@expects(vec3(true))
fn test_joint_push_closes_the_gap() -> vec3<bool> {
    let heavy = RigidBody_3d(vec3f(0.2, 0.1, 0.4), 0.25);
    let turned = quat_from_rotation_vector(vec3f(0.3, -0.5, 0.2));
    let a_point = vec3f(1.0, -0.5, 0.3);
    let b_point = vec3f(-0.4, 0.8, 0.6);
    let a = RigidState_3d(RigidPose_3d(vec3f(2.0, 1.0, -1.0), upright), vec3f(0.0), vec3f(0.0));

    // Place `b` so that its point is just off the point of `a`.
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

// Joined at their centres, the bodies only slide. Their inverse masses add up to 0.5 + 0.25 =
// 0.75. A compliance of 0.0025 adds 0.0025 / 0.1² = 0.25. The push is the gap divided by 1.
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

// Stands a pole 2 m tall and 3 kg on a springy foot at the origin, without gravity, and pushes
// its centre with 10 N along x.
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

// The push turns the pole with 10 N × 1 m × cos(a) about its foot, and the foot gives 0.01
// radians per N m. At rest the angle is a = 0.1 × cos(a) ≈ 0.0995 radians, and the centre is at
// sin(a) ≈ 0.09934 m.
//
// Without damping it swings up to twice as far. The moment about the foot is 1 + 3 × 1² =
// 4 kg m², so the angular frequency is √(1 / (0.01 × 4)) = 5 rad/s. It reaches the far end after
// π / 5 ≈ 0.63 s, at about 0.2 radians or 0.198 m. After a full 1.26 s it is back near zero.
//
// Each test simulates the pole only once. On Apple Silicon, a shader that calls the same looping
// function several times can return wrong values.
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
