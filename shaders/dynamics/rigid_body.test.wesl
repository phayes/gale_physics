// Expected values come from hand calculations or closed forms, which the comments show.

import gale_physics::constraints::distance::{PointPair_3d, distance_error_3d};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_correct_3d,
    rigid_force_at_3d,
    rigid_inverse_inertia_3d,
    rigid_inverse_mass_at_3d,
    rigid_inverse_mass_matrix_3d,
    rigid_load_add_3d,
    rigid_point_position_3d,
    rigid_push_3d,
    rigid_step_3d,
    rigid_turn_3d
};
import gale_physics::solvers::xpbd::xpbd_multiplier_change_f32;
import nibe_gpu::linalg::matrix::positive_definite_solve_3x3;
import nibe_gpu::math::float::comparison::{
    approx_eq_abs_f32,
    approx_eq_abs_vec3f,
    approx_eq_each_mat3x3f,
    approx_eq_rel_f32
};
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_from_rotation_vector, quat_rotate};

const upright = vec4f(0.0, 0.0, 0.0, 1.0);

// A quarter turn around z. It takes the body's x axis to the scene's y axis, and its y axis to -x.
const quarter = vec4f(0.0, 0.0, 0.70710678, 0.70710678);

// A body of 2 kg with moments of inertia of 1, 4 and 2 kg m².
const uneven = RigidBody_3d(vec3f(1.0, 0.25, 0.5), 0.5);
const immovable = RigidBody_3d(vec3f(0.0), 0.0);

// A unit quaternion up to rounding. Normalizing it again would change its last bits.
const uneven_turn = vec4f(0.6, 0.0, 0.8000002, 0.0);

fn still(pose: RigidPose_3d) -> RigidState_3d {
    return RigidState_3d(pose, vec3f(0.0), vec3f(0.0));
}

fn own_axes(state: RigidState_3d, v: vec3f) -> vec3f {
    return quat_rotate(quat_conjugate(state.pose.orientation), v);
}

// ---- Forces and steps ----

// The quarter turn takes (2, 0, 1) to (0, 2, 1).
@expects(true)
fn test_rigid_point_position() -> bool {
    let pose = RigidPose_3d(vec3f(1.0, 2.0, 3.0), quarter);
    return approx_eq_abs_vec3f(rigid_point_position_3d(pose, vec3f(2.0, 0.0, 1.0)), vec3f(1.0, 4.0, 4.0), 1e-6);
}

// Applying 3 N along z at an offset of 2 m along x gives -6 N m of torque about y. Add this
// to the second load.
@expects(vec2(true))
fn test_rigid_force_at() -> vec2<bool> {
    let load = rigid_load_add_3d(
        rigid_force_at_3d(vec3f(2.0, 0.0, 0.0), vec3f(0.0, 0.0, 3.0)),
        RigidLoad_3d(vec3f(1.0, 2.0, 4.0), vec3f(5.0, 1.0, 7.0)),
    );
    return vec2(all(load.force == vec3f(1.0, 2.0, 7.0)), all(load.torque == vec3f(5.0, -5.0, 7.0)));
}

// A 40 N push along x accelerates 10 kg at 4 m/s². Gravity pulls down at 3 m/s². After 0.5 s
// the velocity changes by (2, -1.5, 0) m/s. The step uses the new velocity to move. With
// inertia of 4 kg m² about y, 8 N m of torque gives 1 rad/s after 0.5 s and a turn of half a
// radian.
@expects(vec4(true))
fn test_rigid_step() -> vec4<bool> {
    let state = RigidState_3d(RigidPose_3d(vec3f(1.0, 2.0, 3.0), upright), vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    let load = RigidLoad_3d(vec3f(40.0, 0.0, 0.0), vec3f(0.0, 8.0, 0.0));
    let body = RigidBody_3d(vec3f(0.5, 0.25, 0.5), 0.1);
    let next = rigid_step_3d(state, body, load, vec3f(0.0, -3.0, 0.0), 0.5);
    let ahead = quat_rotate(next.pose.orientation, vec3f(0.0, 0.0, 1.0));
    return vec4(
        approx_eq_abs_vec3f(next.velocity, vec3f(3.0, -1.5, 0.0), 1e-6),
        approx_eq_abs_vec3f(next.pose.position, vec3f(2.5, 1.25, 3.0), 1e-6),
        approx_eq_abs_vec3f(next.spin, vec3f(0.0, 1.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(ahead, vec3f(0.4794255, 0.0, 0.8775826), 1e-4),
    );
}

// A third of a turn around (1, 1, 1) has taken the body's x axis, with an inertia of 1 kg m², to the scene's
// y axis. A torque of 3 N m about y gives 1.5 rad/s after 0.5 s.
@expects(true)
fn test_rigid_step_torque_on_turned_body() -> bool {
    let load = RigidLoad_3d(vec3f(0.0), vec3f(0.0, 3.0, 0.0));
    let body = RigidBody_3d(vec3f(1.0, 0.5, 0.5), 1.0);
    let next = rigid_step_3d(still(RigidPose_3d(vec3f(0.0), vec4f(0.5))), body, load, vec3f(0.0), 0.5);
    return approx_eq_abs_vec3f(next.spin, vec3f(0.0, 1.5, 0.0), 1e-5);
}

// An uneven object that tumbles freely keeps its angular momentum of (2, 0.6, 2.5) in the scene,
// while the spin around its own axes changes. After 2 s, a precise solver gives
// (0.51978, 0.87740, 0.32254) around those axes.
@expects(vec2(true))
fn test_rigid_step_tumbling() -> vec2<bool> {
    let inertia = vec3f(2.0, 3.0, 5.0);
    var state = RigidState_3d(RigidPose_3d(vec3f(0.0), upright), vec3f(0.0), vec3f(1.0, 0.2, 0.5));
    for (var i = 0u; i < 2000u; i++) {
        state = rigid_step_3d(state, RigidBody_3d(1.0 / inertia, 1.0), RigidLoad_3d(), vec3f(0.0), 0.001);
    }
    let own_spin = own_axes(state, state.spin);
    return vec2(
        approx_eq_abs_vec3f(own_spin, vec3f(0.51978, 0.87740, 0.32254), 5e-3),
        approx_eq_abs_vec3f(quat_rotate(state.pose.orientation, inertia * own_spin), vec3f(2.0, 0.6, 2.5), 5e-3),
    );
}

// Return the rotational energy in joules after 10 s of free tumbling and the highest spin in
// rad/s about the object's own z axis during that time. Every step passes through
// `rigid_correct_3d`, as in a solver whose constraints are all satisfied.
fn tumble(inertia: vec3f, spin: vec3f) -> vec2f {
    let body = RigidBody_3d(1.0 / inertia, 1.0);
    var state = RigidState_3d(RigidPose_3d(vec3f(0.0), upright), vec3f(0.0), spin);
    var own_spin = vec3f(0.0);
    var most_z = 0.0;
    for (var i = 0u; i < 1200u; i++) {
        state = rigid_step_3d(state, body, RigidLoad_3d(), vec3f(0.0), 1.0 / 120.0);
        state = rigid_correct_3d(state, state.pose, 1.0 / 120.0);
        own_spin = own_axes(state, state.spin);
        most_z = max(most_z, own_spin.z);
    }
    return vec2f(0.5 * dot(inertia, own_spin * own_spin), most_z);
}

// A tumbling object keeps its energy of (1 * 1² + 10 * 2²) / 2 = 20.5 J, while its spin moves from
// its y axis to its z axis and back. At 20 rad/s around x and y, it keeps 2200 J. Rounding in 1200
// steps may change the energy by up to 1%.
@expects(vec4(true))
fn test_rigid_step_keeps_energy() -> vec4<bool> {
    let slow = tumble(vec3f(1.0, 10.0, 10.0), vec3f(1.0, 2.0, 0.0));
    let fast = tumble(vec3f(1.0, 10.0, 10.0), vec3f(20.0, 20.0, 0.0));
    return vec4(
        approx_eq_rel_f32(slow.x, 20.5, 0.01),
        slow.y > 1.9,
        approx_eq_rel_f32(fast.x, 2200.0, 0.01),
        fast.y > 19.0,
    );
}

// The moments of a long rod differ by a factor of 100, so it may turn by 0.7 / 10 = 0.07 radians
// per step. At a spin of 8.08 rad/s it turns by 0.067. It keeps (0.1 * 5² + 10 * 6.35²) / 2 = 202.86 J.
@expects(vec2(true))
fn test_rigid_step_long_rod() -> vec2<bool> {
    let rod = tumble(vec3f(0.1, 10.0, 10.0), vec3f(5.0, 6.35, 0.0));
    return vec2(approx_eq_rel_f32(rod.x, 202.86, 0.01), rod.y > 6.0);
}

// A spar of 10 m whose moments differ by a factor of 1666 turns end over end about its own y axis, from a
// slanted start. Rounding must not make it spin about its length. After 10 s at 1.04 rad/s it has turned by
// 10.4 radians, so its x axis is at a cosine of -0.56098 to where it started.
@expects(vec3(true))
fn test_rigid_step_thin_spar() -> vec3<bool> {
    let start = vec4f(0.1825742, -0.3651484, 0.5477226, 0.7302967);
    let spar = RigidBody_3d(1.0 / vec3f(0.5, 833.0, 833.0), 0.01);
    var state = still(RigidPose_3d(vec3f(0.0), start));
    state.spin = quat_rotate(start, vec3f(0.0, 1.04, 0.0));
    for (var i = 0u; i < 1200u; i++) {
        state = rigid_step_3d(state, spar, RigidLoad_3d(), vec3f(0.0), 1.0 / 120.0);
    }
    let own_spin = own_axes(state, state.spin);
    let along = vec3f(1.0, 0.0, 0.0);
    return vec3(
        abs(own_spin.x) < 0.005,
        approx_eq_abs_vec3f(own_spin.yzz, vec3f(1.04, 0.0, 0.0), 0.005),
        approx_eq_abs_f32(dot(quat_rotate(state.pose.orientation, along), quat_rotate(start, along)), -0.56098, 0.01),
    );
}

// Nothing pushes an immovable body, but it keeps moving. In 0.5 s it travels half of its velocity,
// and a spin of pi radians per second about z makes a quarter turn. At rest its pose stays exact.
@expects(vec4(true))
fn test_rigid_step_immovable() -> vec4<bool> {
    let load = RigidLoad_3d(vec3f(9.0, 8.0, 7.0), vec3f(6.0, 5.0, 4.0));
    let moving = RigidState_3d(
        RigidPose_3d(vec3f(1.0, 2.0, 3.0), upright),
        vec3f(4.0, -2.0, 1.0),
        vec3f(0.0, 0.0, 3.1415927),
    );
    let next = rigid_step_3d(moving, immovable, load, vec3f(0.0, -9.81, 0.0), 0.5);
    let pose = RigidPose_3d(vec3f(0.1, 0.2, 0.3), uneven_turn);
    let rest = rigid_step_3d(still(pose), immovable, load, vec3f(0.0, -9.81, 0.0), 0.5);
    return vec4(
        all(next.velocity == moving.velocity) && all(next.spin == moving.spin),
        approx_eq_abs_vec3f(next.pose.position, vec3f(3.0, 1.0, 3.5), 1e-6),
        approx_eq_abs_vec3f(quat_rotate(next.pose.orientation, vec3f(1.0, 0.0, 0.0)), vec3f(0.0, 1.0, 0.0), 1.5e-3),
        all(rest.pose.position == pose.position) && all(rest.pose.orientation == pose.orientation),
    );
}

// A body pinned at its centre still turns: 3 N m on 1 kg m² gives 1.5 rad/s after 0.5 s. A body that
// can't turn still falls: 9.81 m/s² gives 4.905 m/s.
@expects(vec4(true))
fn test_rigid_step_half_immovable() -> vec4<bool> {
    let load = RigidLoad_3d(vec3f(4.0, 0.0, 0.0), vec3f(3.0, 0.0, 0.0));
    let start = still(RigidPose_3d(vec3f(0.0), upright));
    let pinned = rigid_step_3d(start, RigidBody_3d(vec3f(1.0, 0.5, 0.5), 0.0), load, vec3f(0.0, -9.81, 0.0), 0.5);
    let level = rigid_step_3d(start, RigidBody_3d(vec3f(0.0), 0.5), load, vec3f(0.0, -9.81, 0.0), 0.5);
    return vec4(
        all(pinned.velocity == vec3f(0.0)) && all(pinned.pose.position == vec3f(0.0)),
        approx_eq_abs_vec3f(pinned.spin, vec3f(1.5, 0.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(level.velocity, vec3f(1.0, -4.905, 0.0), 1e-5),
        all(level.spin == vec3f(0.0)) && all(level.pose.orientation == upright),
    );
}

// ---- Pushes and turns ----

// The quarter turn puts the body's x axis, with an inverse inertia of 1, along the scene's y axis.
// Pushing along x at 2 m along z turns the body about y. That gives 0.5 + 2² * 1 = 4.5. A direction
// three times as long gives 9 times as much. Pushing along the offset doesn't turn the body.
@expects(vec4(true))
fn test_rigid_inverse_mass_at() -> vec4<bool> {
    let pose = RigidPose_3d(vec3f(7.0, 8.0, 9.0), quarter);
    let offset = vec3f(0.0, 0.0, 2.0);
    return vec4(
        approx_eq_abs_f32(rigid_inverse_mass_at_3d(pose, uneven, offset, vec3f(1.0, 0.0, 0.0)), 4.5, 1e-5),
        approx_eq_abs_f32(rigid_inverse_mass_at_3d(pose, uneven, offset, vec3f(3.0, 0.0, 0.0)), 40.5, 1e-4),
        approx_eq_abs_f32(rigid_inverse_mass_at_3d(pose, uneven, offset, vec3f(0.0, 0.0, 1.0)), 0.5, 1e-6),
        rigid_inverse_mass_at_3d(pose, immovable, offset, vec3f(1.0, 0.0, 0.0)) == 0.0,
    );
}

// After the quarter turn, the inverse inertia about the scene's axes is (0.25, 1, 0.5). Unit pushes along
// x, y and z at (1, 3, 2) have torques of a = (0, 2, -3), b = (-2, 0, 1) and c = (3, -1, 0). Weigh the
// products of two torques by the inverse inertia. For example, a with a gives 4 * 1 + 9 * 0.5 = 8.5 and
// a with b gives -3 * 1 * 0.5 = -1.5. Then add the inverse mass of 0.5 on the diagonal.
@expects(mat3x3f(vec3f(1.0), vec3f(1.0), vec3f(1.0)))
fn test_rigid_inverse_mass_matrix() -> mat3x3f {
    let matrix = rigid_inverse_mass_matrix_3d(RigidPose_3d(vec3f(7.0, 8.0, 9.0), quarter), uneven, vec3f(1.0, 3.0, 2.0));
    let expected = mat3x3f(vec3f(9.0, -1.5, -2.0), vec3f(-1.5, 2.0, -1.5), vec3f(-2.0, -1.5, 3.75));
    return approx_eq_each_mat3x3f(matrix, expected, 1e-5, 0.0);
}

// Solving with the matrix gives a push that moves the point by the whole gap in one go. The gap is small
// enough for the point's curved path to stay within 2e-5 m of it.
@expects(vec2(true))
fn test_rigid_inverse_mass_matrix_closes_gap() -> vec2<bool> {
    let pose = RigidPose_3d(vec3f(0.0), vec4f(0.1825742, -0.3651484, 0.5477226, 0.7302967));
    let point = vec3f(0.5, 2.0, -1.0);
    let offset = quat_rotate(pose.orientation, point);
    let gap = vec3f(0.003, -0.002, 0.004);
    let push = positive_definite_solve_3x3(rigid_inverse_mass_matrix_3d(pose, uneven, offset), gap);
    let next = rigid_push_3d(pose, uneven, offset, push);
    return vec2(
        approx_eq_abs_vec3f(rigid_point_position_3d(next, point) - offset, gap, 2e-5),
        distance(next.position, gap) > 1e-3,
    );
}

// A third of a turn around (1, 1, 1) takes the body's x axis to the scene's y axis, y to z and z to x. The
// scene's x, y and z axes then have inverse inertias of 0.5, 1 and 0.25. Halfway between x and y the
// result is (0.5 + 1) / 2. An axis twice as long gives 4 times as much.
@expects(vec4(true))
fn test_rigid_inverse_inertia() -> vec4<bool> {
    let pose = RigidPose_3d(vec3f(7.0, 8.0, 9.0), vec4f(0.5));
    return vec4(
        approx_eq_abs_f32(rigid_inverse_inertia_3d(pose, uneven, vec3f(1.0, 0.0, 0.0)), 0.5, 1e-6),
        approx_eq_abs_f32(rigid_inverse_inertia_3d(pose, uneven, vec3f(0.0, 1.0, 0.0)), 1.0, 1e-6),
        approx_eq_abs_f32(rigid_inverse_inertia_3d(pose, uneven, vec3f(0.70710678, 0.70710678, 0.0)), 0.75, 1e-6),
        approx_eq_abs_f32(rigid_inverse_inertia_3d(pose, uneven, vec3f(0.0, 0.0, 2.0)), 1.0, 1e-5),
    );
}

// Push the turned body by 0.001 kg m along x at 2 m along z. Its centre moves 0.0005 m and it turns
// 0.002 radians about y. That moves the point another 0.004 m along x, as an inverse mass of 4.5
// predicts.
@expects(vec4(true))
fn test_rigid_push() -> vec4<bool> {
    let pose = RigidPose_3d(vec3f(0.0), quarter);
    let push = vec3f(0.001, 0.0, 0.0);
    let next = rigid_push_3d(pose, uneven, vec3f(0.0, 0.0, 2.0), push);
    let held = rigid_push_3d(RigidPose_3d(vec3f(0.1), uneven_turn), immovable, vec3f(0.0, 0.0, 2.0), push);
    return vec4(
        approx_eq_abs_vec3f(next.position, vec3f(0.0005, 0.0, 0.0), 1e-9),
        approx_eq_abs_vec3f(quat_rotate(next.orientation, vec3f(1.0, 0.0, 0.0)), vec3f(0.0, 1.0, 0.0), 1e-6),
        approx_eq_abs_vec3f(rigid_point_position_3d(next, vec3f(0.0, 0.0, 2.0)), vec3f(0.0045, 0.0, 1.999996), 1e-6),
        all(held.position == vec3f(0.1)) && all(held.orientation == uneven_turn),
    );
}

// A twist about the scene's y axis meets an inverse inertia of 1. A turn of `a` radians takes the
// z axis to (sin a, 0, cos a). A twist of 0.5 turns by 2 * atan(0.25) = 0.48996 radians, and one of 1
// by 2 * atan(0.5) = 0.92730. A huge twist stays just below half a turn, where z has turned to -z.
@expects(vec4(true))
fn test_rigid_turn() -> vec4<bool> {
    let pose = RigidPose_3d(vec3f(1.0, 2.0, 3.0), quarter);
    let ahead = vec3f(0.0, 0.0, 1.0);
    let small = rigid_turn_3d(pose, uneven, vec3f(0.0, 0.5, 0.0));
    let large = rigid_turn_3d(pose, uneven, vec3f(0.0, 1.0, 0.0));
    let huge = rigid_turn_3d(pose, uneven, vec3f(0.0, 1000.0, 0.0));
    return vec4(
        approx_eq_abs_vec3f(quat_rotate(small.orientation, ahead), vec3f(0.4705882, 0.0, 0.8823529), 1e-6),
        approx_eq_abs_vec3f(quat_rotate(large.orientation, ahead), vec3f(0.8, 0.0, 0.6), 1e-6),
        approx_eq_abs_vec3f(quat_rotate(huge.orientation, ahead), vec3f(0.004, 0.0, -0.999992), 1e-5),
        all(small.position == pose.position),
    );
}

// ---- Corrected states ----

// The correction moves the body by (0.01, -0.02, 0.03) m and turns it by 0.02 radians about the scene's
// y axis within 0.01 s. That adds (1, -2, 3) m/s and 2 rad/s. The quaternions (sin(0.01), cos(0.01)) *
// quarter are worked out by hand. Changing the sign of one doesn't change the turn.
@expects(vec4(true))
fn test_rigid_correct() -> vec4<bool> {
    let predicted = RigidState_3d(
        RigidPose_3d(vec3f(0.5, 0.25, 0.125), quarter),
        vec3f(1.0, 2.0, 3.0),
        vec3f(0.1, 0.2, 0.3),
    );
    let turned = vec4f(0.007070950, 0.007070950, 0.70707143, 0.70707143);
    let corrected = RigidPose_3d(vec3f(0.51, 0.23, 0.155), turned);
    let next = rigid_correct_3d(predicted, corrected, 0.01);
    let flipped = rigid_correct_3d(predicted, RigidPose_3d(corrected.position, -turned), 0.01);
    return vec4(
        approx_eq_abs_vec3f(next.velocity, vec3f(2.0, 0.0, 6.0), 1e-4),
        approx_eq_abs_vec3f(next.spin, vec3f(0.1, 2.2, 0.3), 1e-4),
        approx_eq_abs_vec3f(flipped.spin, vec3f(0.1, 2.2, 0.3), 1e-4),
        all(next.pose.position == corrected.position) && all(next.pose.orientation == turned),
    );
}

// A body that no constraint moved keeps its motion exactly, even for a step of a microsecond. Try 32
// orientations, because rounding would show in only some of them.
@expects(vec2(true))
fn test_rigid_correct_untouched() -> vec2<bool> {
    var kept = vec2(true);
    for (var i = 0u; i < 32u; i++) {
        let turn = quat_from_rotation_vector(vec3f(0.07, -0.05, 0.03) * f32(i) + 0.1);
        let state = RigidState_3d(
            RigidPose_3d(vec3f(103.7, -54.3, 21.9), turn),
            vec3f(0.12, 3.4, -5.6),
            vec3f(0.7, -0.03, 1.9),
        );
        let next = rigid_correct_3d(state, state.pose, 1e-6);
        kept &= vec2(all(next.velocity == state.velocity), all(next.spin == state.spin));
    }
    return kept;
}

// The smallest possible change to two components, e = 2^-25, turns the body by 2 * e radians about x. In a
// microsecond that is 0.0596 rad/s. The other sign of the same orientation must give the same spin.
@expects(vec2(true))
fn test_rigid_correct_tiny_turn() -> vec2<bool> {
    let state = still(RigidPose_3d(vec3f(0.0), vec4f(0.5)));
    let turned = vec4f(0.5, 0.49999997, 0.5, 0.49999997);
    let next = rigid_correct_3d(state, RigidPose_3d(vec3f(0.0), turned), 1e-6);
    let flipped = rigid_correct_3d(state, RigidPose_3d(vec3f(0.0), -turned), 1e-6);
    return vec2(
        approx_eq_abs_vec3f(next.spin, vec3f(0.0596, 0.0, 0.0), 1e-3),
        approx_eq_abs_vec3f(flipped.spin, vec3f(0.0596, 0.0, 0.0), 1e-3),
    );
}

fn angular_momentum(state: RigidState_3d, body: RigidBody_3d, place: vec3f) -> vec3f {
    let own = own_axes(state, state.spin) / body.inverse_inertia;
    return quat_rotate(state.pose.orientation, own) + cross(place, state.velocity / body.inverse_mass);
}

// Push two uneven bodies apart at a point they share. Their total momentum and angular momentum stay
// zero. The first gains 0.01 / 0.01 = 1 kg m/s and angular momentum of (3, -4, 1) x (0.6, 0, 0.8) =
// (-3.2, -1.8, 2.4) about its own centre. The bodies turn by up to 0.02 radians, which changes their
// angular momentum by about 1%.
@expects(vec4(true))
fn test_rigid_push_keeps_momentum() -> vec4<bool> {
    let other = RigidBody_3d(vec3f(0.2, 0.1, 0.15), 0.25);
    let a = still(RigidPose_3d(vec3f(0.0), vec4f(0.1825742, -0.3651484, 0.5477226, 0.7302967)));
    let b = still(RigidPose_3d(vec3f(5.0, -2.0, 0.0), quarter));
    let shared_point = vec3f(3.0, -4.0, 1.0);
    let push = vec3f(0.006, 0.0, 0.008);
    let next_a = rigid_correct_3d(a, rigid_push_3d(a.pose, uneven, shared_point, push), 0.01);
    let next_b = rigid_correct_3d(b, rigid_push_3d(b.pose, other, shared_point - b.pose.position, -push), 0.01);

    let around_a = angular_momentum(next_a, uneven, vec3f(0.0));
    let around_b = angular_momentum(next_b, other, b.pose.position);
    return vec4(
        approx_eq_abs_vec3f(2.0 * next_a.velocity, vec3f(0.6, 0.0, 0.8), 1e-5),
        approx_eq_abs_vec3f(2.0 * next_a.velocity + 4.0 * next_b.velocity, vec3f(0.0), 1e-4),
        approx_eq_abs_vec3f(around_a, vec3f(-3.2, -1.8, 2.4), 0.05),
        approx_eq_abs_vec3f(around_a + around_b, vec3f(0.0), 0.05),
    );
}

// ---- A joint ----

// The example of the module's introduction.
fn swing(state: RigidState_3d, board: RigidBody_3d, edge: vec3f, hook: vec3f, dt: f32) -> RigidState_3d {
    let moved = rigid_step_3d(state, board, RigidLoad_3d(), vec3f(0.0, -9.81, 0.0), dt);
    let offset = quat_rotate(moved.pose.orientation, edge);
    let gap = distance_error_3d(PointPair_3d(hook, moved.pose.position + offset), 0.0);
    let weight = rigid_inverse_mass_at_3d(moved.pose, board, offset, gap.direction);
    let change = xpbd_multiplier_change_f32(gap.value, weight, 0.0, 0.0, dt);
    let pose = rigid_push_3d(moved.pose, board, offset, change * gap.direction);
    return rigid_correct_3d(moved, pose, dt);
}

// A thin rod of 2 m and 3 kg hangs by its upper end. Its inertia is 3 * 2² / 12 = 1 kg m² about its centre
// and 1 + 3 * 1² = 4 about the hook. It swings at sqrt(3 * 9.81 * 1 / 4) = 2.71247 radians per second,
// once every 2.316406 s. Released 0.1 m to the right, the lower end is as far to the left after half a
// period, back after one, and passes the middle a quarter later. The solver may take 7% of the swing.
@expects(vec4(true))
fn test_rigid_pendulum() -> vec4<bool> {
    let rod = RigidBody_3d(1.0 / vec3f(1.0, 0.01, 1.0), 1.0 / 3.0);
    let hook = vec3f(3.0, 5.0, -2.0);
    let edge = vec3f(0.0, 1.0, 0.0);
    let start = vec4f(0.0, 0.0, 0.025, 0.99968745);
    var state = still(RigidPose_3d(hook - quat_rotate(start, edge), start));
    var half_way = 0.0;
    var back = 0.0;
    var widest_gap = 0.0;
    for (var i = 1u; i <= 500u; i++) {
        state = swing(state, rod, edge, hook, 2.316406 / 400.0);
        widest_gap = max(widest_gap, distance(rigid_point_position_3d(state.pose, edge), hook));
        let end = rigid_point_position_3d(state.pose, -edge).x - hook.x;
        if i == 200u {
            half_way = end;
        }
        if i == 400u {
            back = end;
        }
    }
    let last = rigid_point_position_3d(state.pose, -edge).x - hook.x;
    return vec4(half_way < -0.093 && half_way > -0.1, back > 0.093 && 0.1 > back, abs(last) < 0.003, widest_gap < 0.002);
}
