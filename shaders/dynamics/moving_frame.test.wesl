// Tests compare motion in the frame with values worked out by hand or with the same motion
// as seen from outside.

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

// A quarter turn about z maps the carrier's x axis to the scene's y axis and its y axis to −x.
const quarter = vec4f(0.0, 0.0, 0.70710678, 0.70710678);

// This 2 kg body has moments of inertia of 1, 4 and 2 kg m² about its x, y and z axes.
const uneven = RigidBody_3d(vec3f(1.0, 0.25, 0.5), 0.5);

// The velocity changes by (1, 0, 0) in 0.5 s, which is an acceleration of (2, 0, 0). Gravity
// minus that is (-2, -10, 0) in the scene. The carrier's x axis points along the scene's +y and
// its y axis along −x, so on board this is (-10, 2, 0). In the same way, the spin (0, 3, 0)
// becomes (3, 0, 0) and its change of (0, 1, 2) / 0.5 becomes (2, 0, 4).
@expects(vec3(true))
fn test_moving_frame_from_states() -> vec3<bool> {
    let before = RigidState_3d(RigidPose_3d(vec3f(5.0), quarter), vec3f(4.0, 1.0, 0.0), vec3f(0.0, 3.0, 0.0));
    let after = RigidState_3d(RigidPose_3d(vec3f(7.0), quarter), vec3f(5.0, 1.0, 0.0), vec3f(0.0, 4.0, 2.0));
    let frame = moving_frame_3d(before, after, vec3f(0.0, -10.0, 0.0), 0.5);
    return vec3(
        approx_eq_abs_vec3f(frame.gravity, vec3f(-10.0, 2.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(frame.spin, vec3f(3.0, 0.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(frame.spin_rate, vec3f(2.0, 0.0, 4.0), 1e-5),
    );
}

// At (1, 0, 0) with velocity (0, 0, 2):
// - gravity gives (0, -10, 0);
// - a change of spin of (0, 0, 3) gives -(0, 0, 3) × (1, 0, 0) = (0, -3, 0);
// - the spin (0, 2, 0) throws the point outwards by 2² × 1 = 4 along x;
// - moving gives -2 (0, 2, 0) × (0, 0, 2) = (-8, 0, 0).
@expects(true)
fn test_moving_frame_acceleration() -> bool {
    let frame = MovingFrame_3d(vec3f(0.0, -10.0, 0.0), vec3f(0.0, 2.0, 0.0), vec3f(0.0, 0.0, 3.0));
    let acceleration = moving_frame_acceleration_3d(frame, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 2.0));
    return approx_eq_abs_vec3f(acceleration, vec3f(-4.0, -13.0, 0.0), 1e-5);
}

// A body that rests in the scene circles backwards when seen from a carrier that turns at
// 1 rad/s about y. After 1 s the carrier has turned by 1 radian. From (2, 0.5, 0), the body is
// then at (2 cos(1), 0.5, 2 sin(1)) = (1.080605, 0.5, 1.682942). Its orientation has turned
// back by the same angle, which takes its x axis to (cos(1), 0, sin(1)).
@expects(vec3(true))
fn test_moving_frame_leaves_a_resting_body_behind() -> vec3<bool> {
    let frame = MovingFrame_3d(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    var state = RigidState_3d(RigidPose_3d(vec3f(2.0, 0.5, 0.0), upright), vec3f(0.0, 0.0, 2.0), vec3f(0.0, -1.0, 0.0));
    for (var i = 0u; i < 480u; i++) {
        state = moving_frame_rigid_step_3d(state, uneven, RigidLoad_3d(), frame, 1.0 / 480.0);
    }
    return vec3(
        approx_eq_abs_vec3f(state.pose.position, vec3f(1.080605, 0.5, 1.682942), 0.003),
        approx_eq_abs_vec3f(quat_rotate(state.pose.orientation, vec3f(1.0, 0.0, 0.0)), vec3f(0.540302, 0.0, 0.841471), 1e-3),
        approx_eq_abs_vec3f(state.spin, vec3f(0.0, -1.0, 0.0), 1e-3),
    );
}

struct Seen {
    // The body in the frame.
    inside: RigidState_3d,
    // The same body in the scene, seen from the carrier.
    outside: RigidState_3d,
}

// Moves a carrier with changing velocity and spin, and a tumbling body that is pushed. Both
// move in the scene. A second copy of the body moves in the frame only.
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
            // The push has a fixed direction in the scene, so turn it into the frame.
            let push = vec3f(4.0, 0.0, -2.0);
            body = rigid_step_3d(body, uneven, RigidLoad_3d(push, vec3f(0.0, 1.0, 0.0)), gravity, short);
            let to_own = quat_conjugate(before.pose.orientation);
            let load = RigidLoad_3d(quat_rotate(to_own, push), quat_rotate(to_own, vec3f(0.0, 1.0, 0.0)));
            inside = moving_frame_rigid_step_3d(inside, uneven, load, frame, short);
        }
    }
    return Seen(inside, seen_from(carrier, body));
}

// Returns a body's state relative to a carrier and along its axes.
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

// Over 1 s the body moves by metres and turns by more than 2 radians in both views. They must
// agree within the error of the steps.
@expects(vec4(true))
fn test_moving_frame_matches_the_view_from_outside() -> vec4<bool> {
    return agrees(compare(480u, 1u), 0.01);
}

// Four short steps share the motion of one step of the carrier.
@expects(vec4(true))
fn test_moving_frame_with_substeps() -> vec4<bool> {
    return agrees(compare(480u, 4u), 0.01);
}

// Without gravity, only the part that turns the path acts near the axis, and it must not add
// speed. A plain step would add (2 × 0.5)² / 2 = 50% at each of these long steps.
@expects(vec2(true))
fn test_moving_frame_turns_without_adding_speed() -> vec2<bool> {
    let frame = MovingFrame_3d(vec3f(0.0), vec3f(0.0, 0.0, 5.0), vec3f(0.0));
    var state = RigidState_3d(RigidPose_3d(vec3f(0.0), upright), vec3f(0.3, 0.4, 0.0), vec3f(0.0));
    state = moving_frame_rigid_step_3d(state, uneven, RigidLoad_3d(), frame, 0.1);

    // The path turns by 2 × atan(0.5) = 0.927295 radians to the right. This takes
    // (0.3, 0.4) to (0.6 × 0.3 + 0.8 × 0.4, -0.8 × 0.3 + 0.6 × 0.4) = (0.5, 0).
    let turned = approx_eq_abs_vec3f(state.velocity, vec3f(0.5, 0.0, 0.0), 1e-6);
    return vec2(turned, approx_eq_abs_vec3f(state.pose.position, vec3f(0.05, 0.0, 0.0), 1e-6));
}

// An immovable body rides along whatever the frame does. It keeps its velocity and spin
// relative to the frame.
@expects(vec3(true))
fn test_moving_frame_carries_immovable_bodies() -> vec3<bool> {
    let frame = MovingFrame_3d(vec3f(3.0, -9.0, 2.0), vec3f(0.5, 1.0, -0.7), vec3f(0.4, 0.2, 0.1));
    let start = RigidState_3d(RigidPose_3d(vec3f(1.0, 2.0, 3.0), quarter), vec3f(2.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0));
    let load = RigidLoad_3d(vec3f(50.0), vec3f(20.0));
    let next = moving_frame_rigid_step_3d(start, RigidBody_3d(vec3f(0.0), 0.0), load, frame, 0.25);
    return vec3(
        approx_eq_abs_vec3f(next.pose.position, vec3f(1.5, 2.0, 3.0), 1e-6),
        all(next.velocity == start.velocity) && all(next.spin == start.spin),
        // From a quarter turn, another 0.25 radians takes the x axis to (-sin(0.25), cos(0.25)).
        approx_eq_abs_vec3f(quat_rotate(next.pose.orientation, vec3f(1.0, 0.0, 0.0)), vec3f(-0.247404, 0.968912, 0.0), 1e-6),
    );
}

// The 2 kg body sits at (3, 0, 0). The spin (0, 2, 0) throws it outwards by 2² × 3 = 12 along x.
// A change of spin of (0, 0, 5) leaves it behind by 5 × 3 = 15 along −y, and gravity adds 10. It
// pushes with 2 (12, -25, 0) = (24, -50, 0) N. About the origin this gives 3 × -50 = -150 N m
// about z. Turning the body faster adds -2 kg m² × 5 = -10 N m.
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

// A body that is not aligned with the spin pulls on the frame even at the origin. With the spin
// w = (1, 2, 0) and momentum h = (1 × 1, 4 × 2, 0) = (1, 8, 0) along its own axes, that is
// -(w × h) = -(1 × 8 - 2 × 1) = -6 N m about z. A quarter turn about z leaves this direction
// alone, so give the frame's spin turned by the same: (1, 2, 0) becomes (-2, 1, 0).
@expects(true)
fn test_moving_frame_rigid_load_of_a_tilted_body() -> bool {
    let frame = MovingFrame_3d(vec3f(0.0), vec3f(-2.0, 1.0, 0.0), vec3f(0.0));
    let state = RigidState_3d(RigidPose_3d(vec3f(0.0), quarter), vec3f(0.0), vec3f(0.0));
    let load = moving_frame_rigid_load_3d(state, uneven, frame);
    return approx_eq_abs_vec3f(load.torque, vec3f(0.0, 0.0, -6.0), 1e-4) && all(load.force == vec3f(0.0));
}
