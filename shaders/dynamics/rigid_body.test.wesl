// Each test explains how to work out the expected motion or load independently.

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
    rigid_inverse_mass_along_3d,
    rigid_inverse_mass_matrix_3d,
    rigid_load_add_3d,
    rigid_point_position_3d,
    rigid_push_3d,
    rigid_shift_3d,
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

// A quarter turn about z maps the body's x axis to the scene's y axis and its y axis to −x.
const quarter = vec4f(0.0, 0.0, 0.70710678, 0.70710678);

// The 2 kg body has moments of inertia of 1, 4 and 2 kg m² about its x, y and z axes.
const uneven = RigidBody_3d(vec3f(1.0, 0.25, 0.5), 0.5);
const immovable = RigidBody_3d(vec3f(0.0), 0.0);

// This quaternion has unit length to within rounding. Normalising it again changes its last
// bits, so an unnecessary change of orientation is detectable.
const uneven_turn = vec4f(0.6, 0.0, 0.8000002, 0.0);

fn still(pose: RigidPose_3d) -> RigidState_3d {
    return RigidState_3d(pose, vec3f(0.0), vec3f(0.0));
}

fn own_axes(state: RigidState_3d, v: vec3f) -> vec3f {
    return quat_rotate(quat_conjugate(state.pose.orientation), v);
}

// Forces and free motion

// A quarter turn about z takes the offset (2, 0, 1) to (0, 2, 1). Adding the centre's
// position (1, 2, 3) gives (1, 4, 4).
@expects(true)
fn test_rigid_point_position() -> bool {
    let pose = RigidPose_3d(vec3f(1.0, 2.0, 3.0), quarter);
    return approx_eq_abs_vec3f(rigid_point_position_3d(pose, vec3f(2.0, 0.0, 1.0)), vec3f(1.0, 4.0, 4.0), 1e-6);
}

// A force of 3 N along z acts 2 m along x from the centre. Since x crossed with z gives
// −y, the torque about y is −2 × 3 = −6 N m. Adding the second load gives a force of
// (1, 2, 7) N and a torque of (5, −5, 7) N m.
@expects(vec2(true))
fn test_rigid_force_at() -> vec2<bool> {
    let load = rigid_load_add_3d(
        rigid_force_at_3d(vec3f(2.0, 0.0, 0.0), vec3f(0.0, 0.0, 3.0)),
        RigidLoad_3d(vec3f(1.0, 2.0, 4.0), vec3f(5.0, 1.0, 7.0)),
    );
    return vec2(all(load.force == vec3f(1.0, 2.0, 7.0)), all(load.torque == vec3f(5.0, -5.0, 7.0)));
}

// A 40 N force on 10 kg gives 4 m/s² along x. Gravity adds 3 m/s² downwards. In 0.5 s the
// velocity changes by (2, −1.5, 0) m/s to (3, −1.5, 0) m/s. Moving at this new velocity for
// the whole step takes the centre from (1, 2, 3) to (2.5, 1.25, 3) m.
//
// About y, 8 N m of torque divided by 4 kg m² gives 2 rad/s². After 0.5 s the spin is
// 1 rad/s. A turn of half a radian takes the z axis to (sin(0.5), 0, cos(0.5)).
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

// A third of a turn about (1, 1, 1) aligns the body's x axis with the scene's y axis.
// The moment about that axis is 1 kg m². Starting from rest, a torque of 3 N m about y
// gives a spin of 3 × 0.5 / 1 = 1.5 rad/s after 0.5 s.
@expects(true)
fn test_rigid_step_torque_on_turned_body() -> bool {
    let load = RigidLoad_3d(vec3f(0.0), vec3f(0.0, 3.0, 0.0));
    let body = RigidBody_3d(vec3f(1.0, 0.5, 0.5), 1.0);
    let next = rigid_step_3d(still(RigidPose_3d(vec3f(0.0), vec4f(0.5))), body, load, vec3f(0.0), 0.5);
    return approx_eq_abs_vec3f(next.spin, vec3f(0.0, 1.5, 0.0), 1e-5);
}

// Multiply the initial spin (1, 0.2, 0.5) by the moments (2, 3, 5) axis by axis to get
// angular momentum (2, 0.6, 2.5). With no torque this stays fixed in the scene, even as
// the spin changes. After 2 s a high-precision solver gives a spin of
// (0.51978, 0.87740, 0.32254) rad/s along the body's own axes.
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

// Returns the rotational energy in joules after 10 s of free tumbling and the highest
// spin about the body's own z axis in rad/s during those 10 s. Each step calls
// `rigid_correct_3d` with the pose unchanged, as when all constraints are satisfied.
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

// As the body tumbles, the spin about y shifts to z and back. Its peak about z should
// reach 2 rad/s in the slow case and 20 rad/s in the fast one. Free rotation keeps the
// initial energy, half the sum of each moment times the squared spin about that axis.
// At 1 and 2 rad/s about x and y, this gives (1 × 1² + 10 × 2²) / 2 = 20.5 J.
// At 20 rad/s about both axes it gives (1 × 20² + 10 × 20²) / 2 = 2200 J.
// Allow 1% for rounding over 1200 steps.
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

// The rod's largest moment is 100 times its smallest. The turn limit per step is
// 0.7 / √100 = 0.7 / 10 = 0.07 radians. At 8.08 rad/s each 1/120 s step turns the rod
// by 0.067 radians. Its energy should stay at (0.1 × 5² + 10 × 6.35²) / 2 ≈ 202.86 J
// as the 6.35 rad/s spin about y swings towards z.
@expects(vec2(true))
fn test_rigid_step_long_rod() -> vec2<bool> {
    let rod = tumble(vec3f(0.1, 10.0, 10.0), vec3f(5.0, 6.35, 0.0));
    return vec2(approx_eq_rel_f32(rod.x, 202.86, 0.01), rod.y > 6.0);
}

// The 10 m spar starts at a slant and tumbles end over end about its own y axis.
// Its moments differ by a factor of 1666, so even slight rounding could make it spin
// about its length (x). At 1.04 rad/s for 10 s it should turn 10.4 radians about y alone.
// The dot product of its initial and final x axes is therefore cos(10.4) ≈ −0.56098.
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

// The load and gravity leave the prescribed motion unchanged. In 0.5 s the centre moves
// by 0.5 × (4, −2, 1) = (2, −1, 0.5) m to (3, 1, 3.5) m. A spin of π rad/s about z turns
// x to y in a quarter turn. At rest the pose must stay exactly the same.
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

// Pinning the centre still lets the body turn. With a moment of 1 kg m² about x, a
// torque of 3 N m gives 3 × 0.5 / 1 = 1.5 rad/s in 0.5 s. With only rotation locked,
// 4 N on 2 kg gives 1 m/s along x in the same time, and gravity gives
// 9.81 m/s² × 0.5 s = 4.905 m/s downwards.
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

// How a push or twist changes the pose

// The quarter turn aligns the body's x axis (inverse inertia 1) with the scene's y axis.
// Pushing along x at a point 2 m along z turns the body about y. The inverse mass at that
// point is 0.5 + 2² × 1 = 4.5. Tripling the direction gives 9 × 4.5 = 40.5. A push along
// the offset causes no turn, leaving just 0.5. An immovable body contributes zero.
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

// After the quarter turn the inverse inertias along the scene's axes are (0.25, 1, 0.5).
// Cross the offset (1, 3, 2) with unit pushes along x, y and z to get the turning effects
// a = (0, 2, −3), b = (−2, 0, 1) and c = (3, −1, 0).
// For each pair, multiply matching components, weight each product by the corresponding
// inverse inertia and add. Pairing a with itself gives 4 × 1 + 9 × 0.5 = 8.5. Pairing a
// with b gives −3 × 1 × 0.5 = −1.5. Add the inverse mass of 0.5 to each diagonal entry.
@expects(mat3x3f(vec3f(1.0), vec3f(1.0), vec3f(1.0)))
fn test_rigid_inverse_mass_matrix() -> mat3x3f {
    let matrix = rigid_inverse_mass_matrix_3d(RigidPose_3d(vec3f(7.0, 8.0, 9.0), quarter), uneven, vec3f(1.0, 3.0, 2.0));
    let expected = mat3x3f(vec3f(9.0, -1.5, -2.0), vec3f(-1.5, 2.0, -1.5), vec3f(-2.0, -1.5, 3.75));
    return approx_eq_each_mat3x3f(matrix, expected, 1e-5, 0.0);
}

// Solving for the push should move the attachment point across the whole gap in one step.
// Allow 2e-5 m per component for the slight curve in its path as the body turns. The centre
// alone should move by a different amount.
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

// A third of a turn about (1, 1, 1) maps the body's x, y and z axes to the scene's y, z
// and x axes. The scene's x, y and z axes now have inverse inertias of 0.5, 1 and 0.25.
// Halfway between x and y the two squared components are equal, giving (0.5 + 1) / 2 = 0.75.
// Doubling the z axis gives 4 times its value, or 4 × 0.25 = 1.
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

// A push of 0.001 kg m along x moves the 2 kg body's centre by 0.0005 m. Applied 2 m
// along z, it also turns the body by about 0.002 radians about y. The body's x axis
// already points along y, so it stays there. The turn adds 2 × sin(0.002) ≈ 0.004 m
// along x and leaves z at 2 × cos(0.002) ≈ 1.999996 m. The total shift along x is
// 0.0045 m, as predicted by an inverse mass of 4.5.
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

// The inverse inertia about the scene's y axis is 1. A turn of `a` radians about y
// takes z to (sin(a), 0, cos(a)) and leaves the centre fixed. A twist of 0.5 gives
// 2 × atan(0.25) ≈ 0.48996 radians. A twist of 1 gives 2 × atan(0.5) ≈ 0.92730 radians.
// At 1000 the angle is 2 × atan(500), just short of half a turn, so z points nearly
// along −z.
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

// How pose corrections change velocity and spin

// In 0.01 s the correction moves the centre by (0.01, −0.02, 0.03) m and turns the body
// by 0.02 radians about the scene's y axis. Dividing by 0.01 s adds (1, −2, 3) m/s to
// velocity and 2 rad/s to spin about y. The corrected quaternion is the hand-calculated
// product (0, sin(0.01), 0, cos(0.01)) × `quarter`. Negating it gives the same turn.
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

// An unchanged pose must preserve velocity and spin exactly. A step of one microsecond
// magnifies any rounding error. Check 32 orientations because only some reveal the error.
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

// Lowering two components from 0.5 to the next smaller float changes each by e = 2^-25.
// This gives a turn of about 2 × e radians about x. Dividing by one microsecond gives
// 0.0596 rad/s for either sign of the corrected quaternion.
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

// Equal and opposite pushes at a shared point should leave both total momentum and total
// angular momentum at zero. The first body gains 0.01 / 0.01 = 1 kg m/s of momentum.
// About its centre, the angular momentum gained is the offset crossed with that momentum,
// (3, −4, 1) × (0.6, 0, 0.8) = (−3.2, −1.8, 2.4) kg m²/s. Allow about 1% variation in
// angular momentum as the bodies turn by up to 0.02 radians.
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

// Combined corrections

// The 2 kg body is upright. Pulls of (0, 0, 1) at (1, 0, 0) and (0, 2, 0) at (0, 0, 1) add up to
// a force of (0, 2, 1). Their torques are (0, -1, 0) and (-2, 0, 0). The force gives (4 + 1) / 2 =
// 2.5. The torque gives 2² × 1 + 1² × 0.25 = 4.25. The sum is 6.75.
//
// A third pull of (0, 0, -1) at (1, 0, 0) cancels the first. Only the second is left, with
// 4 / 2 + 2² × 1 = 6. Adding up the results for each pull alone would give 7.5 instead.
@expects(vec2(true))
fn test_rigid_inverse_mass_along() -> vec2<bool> {
    let pose = RigidPose_3d(vec3f(4.0), upright);
    let first = rigid_force_at_3d(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0));
    let second = rigid_force_at_3d(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 2.0, 0.0));
    let third = rigid_force_at_3d(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0));
    let two = rigid_load_add_3d(first, second);
    return vec2(
        approx_eq_abs_f32(rigid_inverse_mass_along_3d(pose, uneven, two), 6.75, 1e-5),
        approx_eq_abs_f32(rigid_inverse_mass_along_3d(pose, uneven, rigid_load_add_3d(two, third)), 6.0, 1e-5),
    );
}

// A push of (0.4, 0, 0) kg m moves the 2 kg body by 0.2 m. In a step of 0.1 s, that adds 2 m/s.
// After a quarter turn about z, the body's x axis lies along the scene's y axis. A twist of
// 0.02 about y therefore turns it about its own x axis, with a moment of 1 kg m², by 0.02
// radians and adds 0.2 rad/s.
//
// An immovable body keeps every bit of its state.
@expects(vec4(true))
fn test_rigid_shift() -> vec4<bool> {
    let start = RigidState_3d(RigidPose_3d(vec3f(1.0, 2.0, 3.0), quarter), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 3.0));
    let correction = RigidLoad_3d(vec3f(0.4, 0.0, 0.0), vec3f(0.0, 0.02, 0.0));
    let next = rigid_shift_3d(start, uneven, correction, 0.1);

    // The own y axis pointed along −x. A turn by 0.02 about y takes it to (-cos, 0, sin).
    let own_y = quat_rotate(next.pose.orientation, vec3f(0.0, 1.0, 0.0));
    let fixed = RigidState_3d(RigidPose_3d(vec3f(1.0), uneven_turn), vec3f(2.0), vec3f(3.0));
    let same = rigid_shift_3d(fixed, immovable, correction, 0.1);
    return vec4(
        approx_eq_abs_vec3f(next.pose.position, vec3f(1.2, 2.0, 3.0), 1e-6)
            && approx_eq_abs_vec3f(next.velocity, vec3f(3.0, 0.0, 0.0), 1e-6),
        approx_eq_abs_vec3f(own_y, vec3f(-0.9998, 0.0, 0.0199987), 1e-6),
        approx_eq_abs_vec3f(next.spin, vec3f(0.0, 0.2, 3.0), 1e-6),
        all(same.pose.position == fixed.pose.position) && all(same.pose.orientation == fixed.pose.orientation)
            && all(same.velocity == fixed.velocity) && all(same.spin == fixed.spin),
    );
}

// Far from the origin, positions are stored in jumps of 2^-13 m at 1024 m. A shift of 0.00001 m
// is lost there, but the velocity must still change by 0.00001 / 0.001 = 0.01 m/s.
@expects(vec2(true))
fn test_rigid_shift_keeps_small_velocities() -> vec2<bool> {
    let far = still(RigidPose_3d(vec3f(1024.0, 0.0, 0.0), upright));
    let next = rigid_shift_3d(far, uneven, RigidLoad_3d(vec3f(0.00002, 0.0, 0.0), vec3f(0.0)), 0.001);
    return vec2(next.pose.position.x == 1024.0, approx_eq_rel_f32(next.velocity.x, 0.01, 1e-5));
}

// A joint with a fixed hook

// Use the swinging sign from the module introduction to test a pendulum.
fn swing(state: RigidState_3d, board: RigidBody_3d, edge: vec3f, hook: vec3f, dt: f32) -> RigidState_3d {
    let moved = rigid_step_3d(state, board, RigidLoad_3d(), vec3f(0.0, -9.81, 0.0), dt);
    let offset = quat_rotate(moved.pose.orientation, edge);
    let gap = distance_error_3d(PointPair_3d(hook, moved.pose.position + offset), 0.0);
    let weight = rigid_inverse_mass_at_3d(moved.pose, board, offset, gap.direction);
    let change = xpbd_multiplier_change_f32(gap.value, weight, 0.0, 0.0, dt);
    let pose = rigid_push_3d(moved.pose, board, offset, change * gap.direction);
    return rigid_correct_3d(moved, pose, dt);
}

// A thin rod 2 m long with a mass of 3 kg hangs from its upper end. Its moment of inertia
// is 3 × 2² / 12 = 1 kg m² about the centre. The hook is 1 m away, so the moment there
// is 1 + 3 × 1² = 4 kg m². For small swings the angular frequency is
// √(3 × 9.81 × 1 / 4) ≈ 2.71247 rad/s, giving a period of 2π / 2.71247 ≈ 2.316406 s.
// Release the lower end 0.1 m to the right. It should swing as far left after half a
// period, return after one period and pass the middle a quarter period later. Allow
// the solver to reduce the swing by up to 7%.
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
