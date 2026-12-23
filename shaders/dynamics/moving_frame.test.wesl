// Check motion relative to the carrier against hand calculations or a separate simulation in
// scene coordinates.

import gale_physics::dynamics::moving_frame::{
    MovingFrame_3d,
    moving_frame_3d,
    moving_frame_acceleration_3d,
    moving_frame_rigid_load_3d,
    moving_frame_rigid_step_3d
};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_step_3d
};
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_from_rotation_vector, quat_mul, quat_rotate};

const upright = vec4f(0.0, 0.0, 0.0, 1.0);

// After a quarter turn about z, the carrier's x axis points along scene y and its y axis along
// −x.
const quarter = vec4f(0.0, 0.0, 0.70710678, 0.70710678);

// The 2 kg body's moments of inertia about x, y and z are 1, 4 and 2 kg m² respectively.
const uneven = RigidBody_3d(vec3f(1.0, 0.25, 0.5), 0.5);

// A velocity change of (1, 0, 0) over 0.5 s gives acceleration (2, 0, 0). Subtracting it from
// gravity gives (-2, -10, 0) in scene coordinates. The final half turn about z reverses x and y,
// giving (2, 10, 0) on board.
//
// Initially the carrier's x axis points along scene y, so spin (0, 3, 0) becomes (3, 0, 0) on
// board. The final spin (0, 4, 2) becomes (0, -4, 2). The change on board is (-3, -4, 2) over 0.5
// s.
@expects(vec3(true))
fn test_moving_frame_from_states() -> vec3<bool> {
    let half = vec4f(0.0, 0.0, 1.0, 0.0);
    let before = RigidState_3d(RigidPose_3d(vec3f(5.0), quarter), vec3f(4.0, 1.0, 0.0), vec3f(0.0, 3.0, 0.0));
    let after = RigidState_3d(RigidPose_3d(vec3f(7.0), half), vec3f(5.0, 1.0, 0.0), vec3f(0.0, 4.0, 2.0));
    let frame = moving_frame_3d(before, after, vec3f(0.0, -10.0, 0.0), 0.5);
    return vec3(
        approx_eq_abs_vec3f(frame.gravity, vec3f(2.0, 10.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(frame.spin, vec3f(3.0, 0.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(frame.spin_rate, vec3f(-6.0, -8.0, 4.0), 1e-5),
    );
}

// At position (1, 0, 0) and velocity (0, 0, 2), add four contributions to acceleration.
// - Gravity contributes (0, -10, 0).
// - A spin rate of (0, 0, 3) contributes -(0, 0, 3) × (1, 0, 0) = (0, -3, 0).
// - Spin (0, 2, 0) gives an outward acceleration of 2² × 1 = 4 along x.
// - Motion in the rotating frame adds -2 (0, 2, 0) × (0, 0, 2) = (-8, 0, 0).
@expects(true)
fn test_moving_frame_acceleration() -> bool {
    let frame = MovingFrame_3d(vec3f(0.0, -10.0, 0.0), vec3f(0.0, 2.0, 0.0), vec3f(0.0, 0.0, 3.0));
    let acceleration = moving_frame_acceleration_3d(frame, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 2.0));
    return approx_eq_abs_vec3f(acceleration, vec3f(-4.0, -13.0, 0.0), 1e-5);
}

// The carrier turns about y at 5 rad/s. In 5 s it turns 25 radians, almost four revolutions. A
// body stationary in the scene appears to circle backwards at constant radius. Starting at (2,
// 0.5, 0), it reaches (2 cos(25), 0.5, 2 sin(25)) = (1.982406, 0.5, -0.264704). Its orientation
// turns back through the same angle, taking its x axis to (cos(25), 0, sin(25)).
@expects(vec4(true))
fn test_moving_frame_leaves_a_resting_body_behind() -> vec4<bool> {
    let frame = MovingFrame_3d(vec3f(0.0), vec3f(0.0, 5.0, 0.0), vec3f(0.0));
    var state = RigidState_3d(RigidPose_3d(vec3f(2.0, 0.5, 0.0), upright), vec3f(0.0, 0.0, 10.0), vec3f(0.0, -5.0, 0.0));
    for (var i = 0u; i < 1200u; i++) {
        state = moving_frame_rigid_step_3d(state, uneven, RigidLoad_3d(), frame, 1.0 / 240.0);
    }
    return vec4(
        approx_eq_abs_vec3f(state.pose.position, vec3f(1.982406, 0.5, -0.264704), 1e-3),
        approx_eq_abs_vec3f(quat_rotate(state.pose.orientation, vec3f(1.0, 0.0, 0.0)), vec3f(0.991203, 0.0, -0.132352), 1e-3),
        // At 5 rad/s, rotate the radius in the xz plane by 90° and multiply by 5 to get velocity.
        approx_eq_abs_vec3f(state.velocity, vec3f(1.323520, 0.0, 9.912028), 5e-3),
        approx_eq_abs_vec3f(state.spin, vec3f(0.0, -5.0, 0.0), 1e-3),
    );
}

struct Seen {
    // State simulated directly in the moving frame.
    inside: RigidState_3d,
    // State simulated in scene coordinates and then viewed from the carrier.
    outside: RigidState_3d,
}

// In the scene, change the carrier's velocity and spin while pushing a tumbling body. Simulate
// another copy of the body entirely in the carrier's frame.
fn compare(steps: u32, substeps: u32) -> Seen {
    let carrier_body = RigidBody_3d(1.0 / vec3f(40.0, 50.0, 60.0), 0.01);
    let carrier_load = RigidLoad_3d(vec3f(150.0, -80.0, 60.0), vec3f(20.0, -15.0, 25.0));
    let gravity = vec3f(0.0, -9.81, 0.0);
    var carrier = RigidState_3d(RigidPose_3d(vec3f(3.0, 1.0, -2.0), quarter), vec3f(1.0, 0.5, 0.0), vec3f(0.3, 0.5, -0.4));
    var body = RigidState_3d(RigidPose_3d(vec3f(4.0, 2.0, -3.0), upright), vec3f(1.5, 3.0, 0.4), vec3f(1.0, 2.0, 0.5));
    var inside = seen_from(carrier, body);

    let dt = 1.0 / f32(steps);
    let short = dt / f32(substeps);
    for (var i = 0u; i < steps; i++) {
        let before = carrier;
        carrier = rigid_step_3d(carrier, carrier_body, carrier_load, gravity, dt);
        let frame = moving_frame_3d(before, carrier, gravity, dt);
        for (var j = 0u; j < substeps; j++) {
            // Rotate the load into the frame each time to keep its direction fixed in the scene.
            let push = vec3f(4.0, 0.0, -2.0);
            let twist = vec3f(0.0, 6.0, 0.0);
            body = rigid_step_3d(body, uneven, RigidLoad_3d(push, twist), gravity, short);
            let to_own = quat_conjugate(carrier.pose.orientation);
            let load = RigidLoad_3d(quat_rotate(to_own, push), quat_rotate(to_own, twist));
            inside = moving_frame_rigid_step_3d(inside, uneven, load, frame, short);
        }
    }
    return Seen(inside, seen_from(carrier, body));
}

// Converts the body's state to motion relative to the carrier, in the carrier's axes.
fn seen_from(carrier: RigidState_3d, body: RigidState_3d) -> RigidState_3d {
    let to_own = quat_conjugate(carrier.pose.orientation);
    let offset = body.pose.position - carrier.pose.position;
    return RigidState_3d(
        RigidPose_3d(quat_rotate(to_own, offset), quat_mul(to_own, body.pose.orientation)),
        quat_rotate(to_own, body.velocity - carrier.velocity - cross(carrier.spin, offset)),
        quat_rotate(to_own, body.spin - carrier.spin),
    );
}

fn agrees(seen: Seen, tolerance: f32) -> vec4<bool> {
    let direction = vec3f(0.36, 0.48, 0.8);
    return vec4(
        approx_eq_abs_vec3f(seen.inside.pose.position, seen.outside.pose.position, tolerance),
        approx_eq_abs_vec3f(
            quat_rotate(seen.inside.pose.orientation, direction),
            quat_rotate(seen.outside.pose.orientation, direction),
            tolerance,
        ),
        approx_eq_abs_vec3f(seen.inside.velocity, seen.outside.velocity, tolerance),
        approx_eq_abs_vec3f(seen.inside.spin, seen.outside.spin, tolerance),
    );
}

// In 1 s the body travels metres and turns more than 2 radians. The two views should agree
// closely. In double precision they differ by 0.00013.
@expects(vec4(true))
fn test_moving_frame_matches_the_view_from_outside() -> vec4<bool> {
    return agrees(compare(480u, 1u), 0.001);
}

// Reuse one carrier step for four shorter body steps. The frame keeps the same gravity and spin
// as the carrier turns. In double precision the two views then differ by 0.0065.
@expects(vec4(true))
fn test_moving_frame_with_substeps() -> vec4<bool> {
    return agrees(compare(480u, 4u), 0.01);
}

// An immovable body follows the carrier while keeping its velocity and spin relative to the
// frame.
@expects(vec3(true))
fn test_moving_frame_carries_immovable_bodies() -> vec3<bool> {
    let frame = MovingFrame_3d(vec3f(3.0, -9.0, 2.0), vec3f(0.5, 1.0, -0.7), vec3f(0.4, 0.2, 0.1));
    let start = RigidState_3d(RigidPose_3d(vec3f(1.0, 2.0, 3.0), quarter), vec3f(2.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0));
    let load = RigidLoad_3d(vec3f(50.0), vec3f(20.0));
    let next = moving_frame_rigid_step_3d(start, RigidBody_3d(vec3f(0.0), 0.0), load, frame, 0.25);
    return vec3(
        approx_eq_abs_vec3f(next.pose.position, vec3f(1.5, 2.0, 3.0), 1e-6),
        all(next.velocity == start.velocity) && all(next.spin == start.spin),
        // After a quarter turn plus 0.25 radians the x axis is at (-sin(0.25), cos(0.25)).
        approx_eq_abs_vec3f(quat_rotate(next.pose.orientation, vec3f(1.0, 0.0, 0.0)), vec3f(-0.247404, 0.968912, 0.0), 1e-6),
    );
}

// At (3, 0, 0), spin (0, 2, 0) gives the 2 kg body an outward acceleration of 2² × 3 = 12 along
// x. Changing spin by (0, 0, 5) per second adds 5 × 3 = 15 along −y and gravity adds another 10.
// The force is 2 (12, -25, 0) = (24, -50, 0) N. About the origin this gives 3 × -50 = -150 N m
// around z. Increasing the spin adds -2 kg m² × 5 = -10 N m.
@expects(vec2(true))
fn test_moving_frame_rigid_load() -> vec2<bool> {
    let frame = MovingFrame_3d(vec3f(0.0, -10.0, 0.0), vec3f(0.0, 2.0, 0.0), vec3f(0.0, 0.0, 5.0));
    let state = RigidState_3d(RigidPose_3d(vec3f(3.0, 0.0, 0.0), upright), vec3f(7.0), vec3f(7.0));
    let load = moving_frame_rigid_load_3d(state, uneven, frame);
    let none = moving_frame_rigid_load_3d(state, RigidBody_3d(vec3f(0.0), 0.0), frame);
    return vec2(
        approx_eq_abs_vec3f(load.force, vec3f(24.0, -50.0, 0.0), 1e-4)
            && approx_eq_abs_vec3f(load.torque, vec3f(0.0, 0.0, -160.0), 1e-3),
        all(none.force == vec3f(0.0)) && all(none.torque == vec3f(0.0)),
    );
}

// Even at the origin the body exerts torque when its spin and angular momentum point in different
// directions. In body axes, w = (1, 2, 0) and h = (1 × 1, 4 × 2, 0) = (1, 8, 0). The reaction
// about z is -(w × h) = -(1 × 8 - 2 × 1) = -6 N m. A quarter turn about z preserves that
// direction and takes the spin from (1, 2, 0) to (-2, 1, 0) in frame axes.
@expects(true)
fn test_moving_frame_rigid_load_of_a_tilted_body() -> bool {
    let frame = MovingFrame_3d(vec3f(0.0), vec3f(-2.0, 1.0, 0.0), vec3f(0.0));
    let state = RigidState_3d(RigidPose_3d(vec3f(0.0), quarter), vec3f(0.0), vec3f(0.0));
    let load = moving_frame_rigid_load_3d(state, uneven, frame);
    return approx_eq_abs_vec3f(load.torque, vec3f(0.0, 0.0, -6.0), 1e-4) && all(load.force == vec3f(0.0));
}
