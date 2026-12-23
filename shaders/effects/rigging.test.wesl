// Small structures whose motion can be worked out separately. `rigging_mast.test.wesl` tests a
// real one.

import gale_physics::constraints::joint::JointSettings_3d;
import gale_physics::dynamics::moving_frame::{MovingFrame_3d, moving_frame_3d, moving_frame_rigid_load_3d};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_load_add_3d,
    rigid_step_3d
};
import gale_physics::effects::rigging::{
    Rigging,
    RiggingDamping,
    RiggingJoint,
    RiggingPoint,
    RiggingPull,
    RiggingTether,
    rigging_begin,
    rigging_count,
    rigging_end,
    rigging_frame,
    rigging_load,
    rigging_move,
    rigging_ok,
    rigging_relax_joint,
    rigging_relax_tether,
    rigging_store,
    rigging_total_load
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_f32, approx_eq_abs_vec3f};
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_from_rotation_vector, quat_rotate};
import workgroup::arena::allocation_ok;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{SCRATCH_SIZE, scratch, scratch_acquire, scratch_max_missing, scratch_release};

const upright = vec4f(0.0, 0.0, 0.0, 1.0);
const up = vec3f(0.0, 1.0, 0.0);
const undamped = RiggingDamping(0.0, 0.0);
const resting_frame = MovingFrame_3d(vec3f(0.0, -9.81, 0.0), vec3f(0.0), vec3f(0.0));
const weightless = MovingFrame_3d(vec3f(0.0), vec3f(0.0), vec3f(0.0));

fn still(position: vec3f, orientation: vec4f) -> RigidState_3d {
    return RigidState_3d(RigidPose_3d(position, orientation), vec3f(0.0), vec3f(0.0));
}

// A mast on a springy foot, a yard that swings on it and a weight below the end of the yard.
// Three ropes hold them. One of these passes over a pulley and touches the mast twice.

const small_dt = 1.0 / 240.0;

fn small_mass(body: u32) -> RigidBody_3d {
    switch body {
        case 0u: { return RigidBody_3d(1.0 / vec3f(60.0, 2.0, 60.0), 1.0 / 20.0); }
        case 1u: { return RigidBody_3d(1.0 / vec3f(0.5, 8.0, 8.0), 1.0 / 5.0); }
        default: { return RigidBody_3d(1.0 / vec3f(0.2, 0.3, 0.4), 1.0 / 4.0); }
    }
}

fn small_start(body: u32) -> RigidState_3d {
    switch body {
        case 0u: { return still(vec3f(0.0, 3.0, 0.0), upright); }
        case 1u: { return still(vec3f(0.5, 4.0, 0.2), quat_from_rotation_vector(0.3 * up)); }
        default: {
            var state = still(vec3f(3.366, 2.5, -0.687), upright);
            state.spin = 2.0 * up;
            return state;
        }
    }
}

fn small_load(body: u32) -> RigidLoad_3d {
    switch body {
        case 0u: { return RigidLoad_3d(vec3f(15.0, 0.0, 4.0), vec3f(0.0)); }
        case 1u: { return RigidLoad_3d(vec3f(0.0, 0.0, 30.0), vec3f(3.0, 8.0, 0.0)); }
        default: { return RigidLoad_3d(vec3f(0.0), vec3f(0.0, 0.1, 0.0)); }
    }
}

fn small_tether(number: u32) -> RiggingTether {
    var tether = RiggingTether();
    switch number {
        case 0u: {
            tether.points[0] = RiggingPoint(vec3f(-3.0, 0.0, 1.0), rigging_frame);
            tether.points[1] = RiggingPoint(vec3f(0.0, 2.8, 0.0), 0u);
            tether.count = 2u;
            tether.rest_length = 6.59;
            tether.compliance = 1e-5;
        }
        case 1u: {
            tether.points[0] = RiggingPoint(vec3f(-3.0, 0.1, 0.0), 1u);
            tether.points[1] = RiggingPoint(vec3f(0.0, 2.5, 0.1), 0u);
            tether.points[2] = RiggingPoint(vec3f(0.0, -2.0, 0.1), 0u);
            tether.points[3] = RiggingPoint(vec3f(1.0, 0.2, 2.0), rigging_frame);
            tether.count = 4u;
            tether.rest_length = 9.62;
            tether.compliance = 2e-5;
        }
        default: {
            tether.points[0] = RiggingPoint(vec3f(0.0, -0.2, 0.0), 2u);
            tether.points[1] = RiggingPoint(vec3f(2.0, 0.0, 1.0), rigging_frame);
            tether.count = 2u;
            tether.rest_length = 3.15;
            tether.compliance = 1e-4;
        }
    }
    return tether;
}

fn small_joint(number: u32) -> RiggingJoint {
    switch number {
        case 0u: {
            let foot = JointSettings_3d(up, 1e-6, upright, 0.0, 0.0, 0.0, 1e-4, 1e-3);
            return RiggingJoint(vec3f(0.0), rigging_frame, vec3f(0.0, -3.0, 0.0), 0u, foot);
        }
        case 1u: {
            let rest = quat_from_rotation_vector(-0.3 * up);
            let shackle = JointSettings_3d(vec3f(1.0, 0.0, 0.0), 0.0, rest, 0.15, -4.0, 4.0, 1e-3, 0.0);
            return RiggingJoint(vec3f(3.0, 0.0, 0.0), 1u, vec3f(0.0, 1.5, 0.0), 2u, shackle);
        }
        default: {
            let hinge = JointSettings_3d(up, 0.0, upright, 0.0, -0.2, 0.25, 0.0, 1e-4);
            return RiggingJoint(vec3f(0.2, 1.0, 0.2), 0u, vec3f(-0.3, 0.0, 0.0), 1u, hinge);
        }
    }
}

// Takes one step and returns this invocation's part of the load on the frame. Each pass
// solves members that share no body: ropes 0 and 2, rope 1, joints 0 and 1, joint 2.
fn step_small(rigging: Rigging, frame: MovingFrame_3d, damping: RiggingDamping, ctx: WorkgroupContext) -> RigidLoad_3d {
    for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
        rigging_move(rigging, body, small_load(body), frame, damping, small_dt);
    }
    workgroupBarrier();

    var load = RigidLoad_3d();
    for (var item = ctx.index; item < 2u; item += WORKGROUP_SIZE) {
        load = rigid_load_add_3d(load, rigging_relax_tether(rigging, small_tether(2u * item), small_dt).frame_load);
    }
    workgroupBarrier();
    if ctx.index == 0u {
        load = rigid_load_add_3d(load, rigging_relax_tether(rigging, small_tether(1u), small_dt).frame_load);
    }
    workgroupBarrier();
    for (var item = ctx.index; item < 2u; item += WORKGROUP_SIZE) {
        load = rigid_load_add_3d(load, rigging_relax_joint(rigging, small_joint(item), small_dt));
    }
    workgroupBarrier();
    if ctx.index == 0u {
        load = rigid_load_add_3d(load, rigging_relax_joint(rigging, small_joint(2u), small_dt));
    }
    workgroupBarrier();
    return load;
}

fn store_small(rigging: Rigging, ctx: WorkgroupContext) {
    for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
        rigging_store(rigging, body, small_start(body), small_mass(body));
    }
    workgroupBarrier();
}

fn is_near(state: RigidState_3d, position: vec3f, x_axis: vec3f, y_axis: vec3f, velocity: vec3f, spin: vec3f) -> bool {
    return approx_eq_abs_vec3f(state.pose.position, position, 1e-4)
        && approx_eq_abs_vec3f(quat_rotate(state.pose.orientation, vec3f(1.0, 0.0, 0.0)), x_axis, 5e-4)
        && approx_eq_abs_vec3f(quat_rotate(state.pose.orientation, up), y_axis, 5e-4)
        && approx_eq_abs_vec3f(state.velocity, velocity, 0.01)
        && approx_eq_abs_vec3f(state.spin, spin, 0.02);
}

// A separate double-precision program simulates the same structure on a moving frame for 60
// steps. It uses rotation matrices and solves each constraint as a general linear system. In
// this time each rope is taut in some steps and slack in others, the hinge starts past its
// limit, and the weight tilts past its cone. Every workgroup size must give the same result.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1075u)
fn test_rigging_matches_reference(ctx: WorkgroupContext) -> vec4<bool> {
    let frame = MovingFrame_3d(vec3f(0.5, -9.8, 0.3), vec3f(0.3, 0.2, -0.4), vec3f(-0.5, 0.4, 0.6));
    let rigging = rigging_begin(3u, ctx);
    store_small(rigging, ctx);
    var load = RigidLoad_3d();
    for (var step = 0u; step < 60u; step++) {
        load = rigid_load_add_3d(load, step_small(rigging, frame, RiggingDamping(0.4, 0.7), ctx));
    }
    let total = rigging_total_load(RigidLoad_3d(load.force / 60.0, load.torque / 60.0), ctx);
    let mast = rigging_load(rigging, 0u);
    let yard = rigging_load(rigging, 1u);
    let weight = rigging_load(rigging, 2u);
    rigging_end(rigging, ctx);
    return vec4(
        is_near(
            mast,
            vec3f(0.034675, 2.991453, 0.221989),
            vec3f(0.995377, -0.018465, 0.094253),
            vec3f(0.011497, 0.997196, 0.073941),
            vec3f(-0.03218, -0.07265, 1.15026),
            vec3f(0.41032, 2.36633, 0.19101),
        ),
        is_near(
            yard,
            vec3f(0.525423, 3.968572, 0.492172),
            vec3f(0.997488, -0.006269, -0.070561),
            vec3f(0.011496, 0.997198, 0.073914),
            vec3f(0.49551, -0.16428, 1.41718),
            vec3f(0.37206, -1.05499, -0.05762),
        ),
        is_near(
            weight,
            vec3f(3.312420, 2.572296, -0.274517),
            vec3f(0.924999, -0.252310, 0.284107),
            vec3f(0.136939, 0.918826, 0.370143),
            vec3f(0.18958, 0.65920, 2.66047),
            vec3f(1.55928, 1.17692, 0.07609),
        ),
        approx_eq_abs_vec3f(total.force, vec3f(58.1252, -254.8992, -69.7667), 0.3)
            && approx_eq_abs_vec3f(total.torque, vec3f(-244.1632, 124.3960, -387.3579), 1.0),
    );
}

// Returns the momentum of the small structure, with the angular momentum about the origin as
// the torque.
fn small_momentum(rigging: Rigging) -> RigidLoad_3d {
    var sum = RigidLoad_3d();
    for (var body = 0u; body < 3u; body++) {
        let state = rigging_load(rigging, body);
        let mass = small_mass(body);
        let momentum = state.velocity / mass.inverse_mass;
        let own_spin = quat_rotate(quat_conjugate(state.pose.orientation), state.spin);
        let own_momentum = quat_rotate(state.pose.orientation, own_spin / mass.inverse_inertia);
        sum = rigid_load_add_3d(sum, RigidLoad_3d(momentum, cross(state.pose.position, momentum) + own_momentum));
    }
    return sum;
}

// What reaches the frame must be exactly what the bodies don't keep. In every step, the change
// of momentum is the outside force and weight, minus the load on the frame, times the step.
// The same holds for the angular momentum about the origin, up to a small error of the step.
//
// All outside forces add up to (15, 0, 34) N, and the total mass of 29 kg weighs 284.49 N. Over
// 120 steps or half a second, the weight alone brings 142 N s.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1075u)
fn test_rigging_load_balances_momentum(ctx: WorkgroupContext) -> vec4<bool> {
    // The yard starts past its limit. Pulling it back in one step gives it a high speed, so let
    // the structure settle before measuring.
    let rigging = rigging_begin(3u, ctx);
    store_small(rigging, ctx);
    for (var step = 0u; step < 60u; step++) {
        _ = step_small(rigging, resting_frame, RiggingDamping(3.0, 3.0), ctx);
    }
    let before = small_momentum(rigging);
    workgroupBarrier();
    var load = RigidLoad_3d();
    var outside = RigidLoad_3d();
    for (var step = 0u; step < 120u; step++) {
        for (var body = 0u; body < 3u; body++) {
            let push = small_load(body);
            let force = push.force + resting_frame.gravity / small_mass(body).inverse_mass;
            let arm = rigging_load(rigging, body).pose.position;
            outside = rigid_load_add_3d(outside, RigidLoad_3d(force, push.torque + cross(arm, force)));
        }
        workgroupBarrier();
        load = rigid_load_add_3d(load, step_small(rigging, resting_frame, undamped, ctx));
    }
    let total = rigging_total_load(load, ctx);
    let after = small_momentum(rigging);
    rigging_end(rigging, ctx);

    let force_error = (after.force - before.force) / small_dt - (outside.force - total.force);
    let torque_error = (after.torque - before.torque) / small_dt - (outside.torque - total.torque);
    return vec4(
        length(force_error) < 1e-4 * length(outside.force),
        length(torque_error) < 0.003 * length(outside.torque),
        length(total.force) > 0.5 * length(outside.force),
        length(after.force - before.force) > 1.0,
    );
}

// The structure stands on a hull that floats in space. Nothing outside pushes, so the hull and
// the structure must keep their total momentum while the weight swings about. The hull feels each
// load one step late, which leaves an error of one step's load.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 1075u)
fn test_rigging_moves_a_free_hull(ctx: WorkgroupContext) -> vec3<bool> {
    let hull_body = RigidBody_3d(1.0 / vec3f(900.0, 1100.0, 800.0), 1.0 / 150.0);
    var hull = still(vec3f(4.0, -2.0, 1.0), quat_from_rotation_vector(vec3f(0.4, 0.2, -0.3)));
    hull.spin = vec3f(0.2, -0.3, 0.4);
    let rigging = rigging_begin(3u, ctx);
    store_small(rigging, ctx);
    let start = joint_momentum(rigging, hull, hull_body);
    let start_velocity = hull.velocity;
    workgroupBarrier();

    var before = hull;
    var largest = 0.0;
    for (var step = 0u; step < 240u; step++) {
        // The loads of `small_load` are forces inside the hull. Take their reaction from it.
        let frame = moving_frame_3d(before, hull, vec3f(0.0), small_dt);
        var reaction = RigidLoad_3d();
        for (var body = 0u; body < 3u; body++) {
            let push = small_load(body);
            let arm = rigging_load(rigging, body).pose.position;
            reaction.force -= push.force;
            reaction.torque -= push.torque + cross(arm, push.force);
        }
        workgroupBarrier();
        let load = rigid_load_add_3d(rigging_total_load(step_small(rigging, frame, undamped, ctx), ctx), reaction);
        largest = max(largest, length(load.force));

        // Turn the load into the scene.
        let turn = hull.pose.orientation;
        before = hull;
        hull = rigid_step_3d(
            hull,
            hull_body,
            RigidLoad_3d(quat_rotate(turn, load.force), quat_rotate(turn, load.torque)),
            vec3f(0.0),
            small_dt,
        );
    }
    let end = joint_momentum(rigging, hull, hull_body);
    rigging_end(rigging, ctx);

    // One step's load is about 1 N s here. The momentum exchanged is far larger.
    return vec3(
        length(end.force - start.force) < 3.0,
        length(end.torque - start.torque) < 0.03 * length(start.torque),
        150.0 * length(hull.velocity - start_velocity) > 5.0 && largest > 50.0,
    );
}

// Returns the momentum in the scene of the hull and the structure on it. The angular momentum is
// about the scene's origin.
fn joint_momentum(rigging: Rigging, hull: RigidState_3d, hull_body: RigidBody_3d) -> RigidLoad_3d {
    let turn = hull.pose.orientation;
    let own = quat_rotate(quat_conjugate(turn), hull.spin) / hull_body.inverse_inertia;
    let momentum = hull.velocity / hull_body.inverse_mass;
    var sum = RigidLoad_3d(momentum, cross(hull.pose.position, momentum) + quat_rotate(turn, own));
    for (var body = 0u; body < 3u; body++) {
        let state = rigging_load(rigging, body);
        let mass = small_mass(body);
        let arm = quat_rotate(turn, state.pose.position);
        let part = (hull.velocity + cross(hull.spin, arm) + quat_rotate(turn, state.velocity)) / mass.inverse_mass;
        let to_own = quat_conjugate(state.pose.orientation);
        let spin = quat_rotate(to_own, quat_rotate(quat_conjugate(turn), hull.spin) + state.spin);
        let turning = quat_rotate(turn, quat_rotate(state.pose.orientation, spin / mass.inverse_inertia));
        sum = rigid_load_add_3d(sum, RigidLoad_3d(part, cross(hull.pose.position + arm, part) + turning));
    }
    return sum;
}

// A 3 kg block is fixed to a carrier of only 1 kg, at its centre. The carrier counts the block
// as part of itself: 4 kg, and moments of 1 + 6 = 7 kg m². It feels only what the block does
// beyond riding along, which is nothing. A force of 8 N then gives 2 m/s², and a torque of 14 N m
// gives 2 rad/s². After 1 s both speeds are 2.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 1041u)
fn test_rigging_rides_on_a_light_carrier(ctx: WorkgroupContext) -> vec3<bool> {
    let block = RigidBody_3d(vec3f(1.0 / 6.0), 1.0 / 3.0);
    let whole = RigidBody_3d(vec3f(1.0 / 7.0), 1.0 / 4.0);
    let fixed = JointSettings_3d(up, 0.0, upright, 0.0, 0.0, 0.0, 0.0, 0.0);
    let joint = RiggingJoint(vec3f(0.3, 0.0, 0.0), rigging_frame, vec3f(0.3, 0.0, 0.0), 0u, fixed);
    let rigging = rigging_begin(1u, ctx);
    if ctx.index == 0u {
        rigging_store(rigging, 0u, still(vec3f(0.0), upright), block);
    }
    workgroupBarrier();

    var carrier = still(vec3f(0.0), upright);
    var before = carrier;
    var widest = 0.0;
    for (var step = 0u; step < 240u; step++) {
        let frame = moving_frame_3d(before, carrier, vec3f(0.0), small_dt);
        var load = RigidLoad_3d();
        if ctx.index == 0u {
            let ride = moving_frame_rigid_load_3d(rigging_load(rigging, 0u), block, frame);
            rigging_move(rigging, 0u, RigidLoad_3d(), frame, undamped, small_dt);
            load = rigging_relax_joint(rigging, joint, small_dt);
            load.force -= ride.force;
            load.torque -= ride.torque;
        }
        workgroupBarrier();
        load = rigging_total_load(load, ctx);
        widest = max(widest, length(rigging_load(rigging, 0u).pose.position));
        workgroupBarrier();

        before = carrier;
        let turn = carrier.pose.orientation;
        let extra = RigidLoad_3d(quat_rotate(turn, load.force), quat_rotate(turn, load.torque));
        carrier = rigid_step_3d(
            carrier,
            whole,
            rigid_load_add_3d(extra, RigidLoad_3d(vec3f(8.0, 0.0, 0.0), vec3f(0.0, 0.0, 14.0))),
            vec3f(0.0),
            small_dt,
        );
    }
    rigging_end(rigging, ctx);
    return vec3(
        approx_eq_abs_vec3f(carrier.velocity, vec3f(2.0, 0.0, 0.0), 0.01),
        approx_eq_abs_vec3f(carrier.spin, vec3f(0.0, 0.0, 2.0), 0.01),
        widest < 1e-3,
    );
}

// A 6 kg block hangs in the loop of a rope: from a hook through two rings on the block and up to
// another hook. Both sides share its weight of 58.86 N, so the tension is 29.43 N. The rope goes
// straight up on both sides. It stretches by the tension times its compliance, 0.02943 m, and
// the block sinks by half of that. The frame carries the whole weight. The torque is zero
// because the hooks are at equal distances on both sides.
//
// A second rope is cut by setting its count to zero.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1041u)
fn test_rigging_loop_shares_the_weight(ctx: WorkgroupContext) -> vec4<bool> {
    var loop_rope = RiggingTether();
    loop_rope.points[0] = RiggingPoint(vec3f(-0.5, 2.0, 0.0), rigging_frame);
    loop_rope.points[1] = RiggingPoint(vec3f(-0.5, 0.0, 0.0), 0u);
    loop_rope.points[2] = RiggingPoint(vec3f(0.5, 0.0, 0.0), 0u);
    loop_rope.points[3] = RiggingPoint(vec3f(0.5, 2.0, 0.0), rigging_frame);
    loop_rope.count = 4u;
    loop_rope.rest_length = 5.0;
    loop_rope.compliance = 0.001;
    var cut = loop_rope;
    cut.count = 0u;
    cut.rest_length = 1.0;

    let rigging = rigging_begin(1u, ctx);
    var pull = RiggingPull();
    var none = RiggingPull();
    if ctx.index == 0u {
        rigging_store(rigging, 0u, still(vec3f(0.0), upright), RigidBody_3d(vec3f(2.0, 1.0, 2.0), 1.0 / 6.0));
        for (var step = 0u; step < 1200u; step++) {
            rigging_move(rigging, 0u, RigidLoad_3d(), resting_frame, RiggingDamping(5.0, 5.0), small_dt);
            pull = rigging_relax_tether(rigging, loop_rope, small_dt);
            none = rigging_relax_tether(rigging, cut, small_dt);
        }
    }
    workgroupBarrier();
    let position = rigging_load(rigging, 0u).pose.position;
    let total = rigging_total_load(pull.frame_load, ctx);
    rigging_end(rigging, ctx);
    let first = ctx.index == 0u;
    return vec4(
        !first || approx_eq_abs_f32(pull.tension, 29.43, 0.01),
        approx_eq_abs_vec3f(position, vec3f(0.0, -0.014715, 0.0), 2e-5),
        approx_eq_abs_vec3f(total.force, vec3f(0.0, -58.86, 0.0), 0.02)
            && approx_eq_abs_vec3f(total.torque, vec3f(0.0), 0.02),
        none.tension == 0.0 && all(none.frame_load.force == vec3f(0.0)),
    );
}

// A rope between two rings on the same body is stretched by 0.02 m and can't get shorter. It must
// leave the body exactly as it is. Far from the origin, rounding of the positions would otherwise
// give the body a fast spin. The same rope still pulls when a third point is on the frame.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 1041u)
fn test_rigging_rope_on_one_body(ctx: WorkgroupContext) -> vec3<bool> {
    let start = still(vec3f(32.0, 0.0, 0.0), upright);
    var rope = RiggingTether();
    rope.points[0] = RiggingPoint(vec3f(0.0), 0u);
    rope.points[1] = RiggingPoint(vec3f(0.2, 1.0, 0.0), 0u);
    rope.points[2] = RiggingPoint(vec3f(32.2, 3.0, 0.0), rigging_frame);
    rope.count = 2u;
    rope.rest_length = 1.0;

    let rigging = rigging_begin(1u, ctx);
    var pull = RiggingPull();
    var held = RiggingPull();
    var after = start;
    if ctx.index == 0u {
        rigging_store(rigging, 0u, start, RigidBody_3d(vec3f(1.0), 1.0));
        pull = rigging_relax_tether(rigging, rope, small_dt);
        after = rigging_load(rigging, 0u);
        rope.count = 3u;
        held = rigging_relax_tether(rigging, rope, small_dt);
    }
    rigging_end(rigging, ctx);
    return vec3(pull.tension == 0.0, same_state(after, start), ctx.index != 0u || held.tension > 0.0);
}

// Body 0 is immovable and holds body 1 at (2, 0, 0) by a fixed joint. The load on it is the
// frame's: the weight of 1 kg at a distance of 2 m gives a torque of -19.62 N m about z. The
// same must hold with the ends of the joint swapped.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 1058u)
fn test_rigging_immovable_body_passes_on_its_load(ctx: WorkgroupContext) -> vec3<bool> {
    let fixed = JointSettings_3d(up, 0.0, upright, 0.0, 0.0, 0.0, 0.0, 0.0);
    let joint = RiggingJoint(vec3f(1.0, 0.0, 0.0), 0u, vec3f(-0.5, 0.0, 0.0), 1u, fixed);
    let swapped = RiggingJoint(vec3f(-0.5, 0.0, 0.0), 1u, vec3f(1.0, 0.0, 0.0), 0u, fixed);
    let rigging = rigging_begin(2u, ctx);
    var load = RigidLoad_3d();
    var back = RigidLoad_3d();
    if ctx.index == 0u {
        let anchor = still(vec3f(0.5, 0.0, 0.0), upright);
        rigging_store(rigging, 0u, anchor, RigidBody_3d(vec3f(0.0), 0.0));
        rigging_store(rigging, 1u, still(vec3f(2.0, 0.0, 0.0), upright), RigidBody_3d(vec3f(4.0), 1.0));
        for (var step = 0u; step < 200u; step++) {
            rigging_move(rigging, 0u, RigidLoad_3d(vec3f(9.0), vec3f(9.0)), resting_frame, undamped, small_dt);
            rigging_move(rigging, 1u, RigidLoad_3d(), resting_frame, RiggingDamping(5.0, 5.0), small_dt);
            if step % 2u == 0u {
                load = rigging_relax_joint(rigging, joint, small_dt);
            } else {
                back = rigging_relax_joint(rigging, swapped, small_dt);
            }
        }
    }
    workgroupBarrier();
    let anchor_position = rigging_load(rigging, 0u).pose.position;
    rigging_end(rigging, ctx);
    let first = ctx.index == 0u;
    return vec3(
        !first || is_load(load, vec3f(0.0, -9.81, 0.0), vec3f(0.0, 0.0, -19.62)),
        !first || is_load(back, vec3f(0.0, -9.81, 0.0), vec3f(0.0, 0.0, -19.62)),
        all(anchor_position == vec3f(0.5, 0.0, 0.0)),
    );
}

fn is_load(load: RigidLoad_3d, force: vec3f, torque: vec3f) -> bool {
    return approx_eq_abs_vec3f(load.force, force, 0.05) && approx_eq_abs_vec3f(load.torque, torque, 0.1);
}

// Damping rates of 1 and 2 per second leave exp(-1) = 0.367879 of the velocity and exp(-2) =
// 0.135335 of the spin after 1 s. The body turns about its own long axis, which no joint could
// slow down.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 1041u)
fn test_rigging_damping(ctx: WorkgroupContext) -> vec2<bool> {
    let rigging = rigging_begin(1u, ctx);
    if ctx.index == 0u {
        var state = still(vec3f(0.0), upright);
        state.velocity = vec3f(0.0, 0.0, 3.0);
        state.spin = 4.0 * up;
        rigging_store(rigging, 0u, state, RigidBody_3d(1.0 / vec3f(5.0, 0.1, 5.0), 0.1));
        for (var step = 0u; step < 240u; step++) {
            rigging_move(rigging, 0u, RigidLoad_3d(), weightless, RiggingDamping(1.0, 2.0), small_dt);
        }
    }
    workgroupBarrier();
    let state = rigging_load(rigging, 0u);
    rigging_end(rigging, ctx);
    return vec2(
        approx_eq_abs_vec3f(state.velocity, vec3f(0.0, 0.0, 1.103638), 2e-3),
        approx_eq_abs_vec3f(state.spin, vec3f(0.0, 0.541341, 0.0), 2e-3),
    );
}

// Every invocation adds its own number plus 1. With `n` invocations the sum is n (n + 1) / 2.
@expects(true)
@pipeline_override(SCRATCH_SIZE, 1024u)
fn test_rigging_total_load(ctx: WorkgroupContext) -> bool {
    let part = f32(ctx.index + 1u);
    let total = rigging_total_load(RigidLoad_3d(part * vec3f(1.0, 2.0, 0.0), part * vec3f(0.0, -1.0, 4.0)), ctx);
    let sum = 0.5 * f32(WORKGROUP_SIZE * (WORKGROUP_SIZE + 1u));
    return all(total.force == sum * vec3f(1.0, 2.0, 0.0)) && all(total.torque == sum * vec3f(0.0, -1.0, 4.0));
}

// Surround two bodies with marked words. Stores past the last body and to the frame must change
// nothing, and each body must come back exactly. Reading the frame gives its origin.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 40u)
fn test_rigging_stays_in_its_memory(ctx: WorkgroupContext) -> vec4<bool> {
    let before = scratch_acquire(3u, ctx);
    let rigging = rigging_begin(2u, ctx);
    let after = scratch_acquire(3u, ctx);
    let created = allocation_ok(before) && rigging_ok(rigging) && allocation_ok(after) && rigging_count(rigging) == 2u;
    let body = RigidBody_3d(vec3f(1.0, 2.0, 3.0), 4.0);
    let first_state = numbered(100.0);
    let second_state = numbered(200.0);
    if created && ctx.index == 0u {
        for (var i = 0u; i < 3u; i++) {
            scratch[before.first + i] = 11u + i;
            scratch[after.first + i] = 21u + i;
        }
        rigging_store(rigging, 0u, first_state, body);
        rigging_store(rigging, 1u, second_state, body);
        rigging_store(rigging, 2u, numbered(300.0), body);
        rigging_store(rigging, rigging_frame, numbered(400.0), body);
        rigging_move(rigging, 2u, RigidLoad_3d(vec3f(1.0), vec3f(1.0)), resting_frame, undamped, 0.1);
    }
    workgroupBarrier();
    var guarded = created;
    for (var i = 0u; i < 3u && created; i++) {
        guarded &= scratch[before.first + i] == 11u + i && scratch[after.first + i] == 21u + i;
    }
    let first = rigging_load(rigging, 0u);
    let second = rigging_load(rigging, 1u);
    let origin = rigging_load(rigging, rigging_frame);
    _ = scratch_release(after, ctx);
    rigging_end(rigging, ctx);

    // The words below the structure can only be released once the structure's are free. All
    // 40 words must then be available again.
    let released = scratch_release(before, ctx);
    let everything = scratch_acquire(40u, ctx);
    let available = allocation_ok(everything);
    _ = scratch_release(everything, ctx);
    return vec4(
        guarded,
        same_state(first, first_state) && same_state(second, second_state),
        same_state(origin, still(vec3f(0.0), upright)),
        released && available,
    );
}

fn numbered(first: f32) -> RigidState_3d {
    return RigidState_3d(
        RigidPose_3d(first + vec3f(0.0, 1.0, 2.0), first + vec4f(3.0, 4.0, 5.0, 6.0)),
        first + vec3f(7.0, 8.0, 9.0),
        first + vec3f(10.0, 11.0, 12.0),
    );
}

fn same_state(a: RigidState_3d, b: RigidState_3d) -> bool {
    return all(a.pose.position == b.pose.position) && all(a.pose.orientation == b.pose.orientation)
        && all(a.velocity == b.velocity) && all(a.spin == b.spin);
}

// Bad counts fail without reporting a shortage. In 32 bits, 17 × 252645136 wraps to 16 words,
// which would fit. A structure that doesn't fit reports the missing words: two bodies take 34
// of the 20 words. After that, one body must still fit.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 20u)
fn test_rigging_reports_missing_memory(ctx: WorkgroupContext) -> vec4<bool> {
    let empty = rigging_begin(0u, ctx);
    let empty_ok = rigging_ok(empty);
    rigging_end(empty, ctx);
    let wrapped = rigging_begin(252645136u, ctx);
    let wrapped_ok = rigging_ok(wrapped);
    rigging_end(wrapped, ctx);
    let quiet = scratch_max_missing(ctx) == 0u;

    // Calls on a failed structure must do nothing.
    let large = rigging_begin(2u, ctx);
    let large_ok = rigging_ok(large);
    if ctx.index == 0u {
        rigging_store(large, 0u, numbered(1.0), RigidBody_3d(vec3f(1.0), 1.0));
        rigging_move(large, 0u, RigidLoad_3d(), resting_frame, undamped, 0.1);
        _ = rigging_relax_tether(large, small_tether(0u), 0.1);
        _ = rigging_relax_joint(large, small_joint(0u), 0.1);
    }
    workgroupBarrier();
    let nothing = same_state(rigging_load(large, 0u), still(vec3f(0.0), upright)) && rigging_count(large) == 0u;
    rigging_end(large, ctx);
    let missing = scratch_max_missing(ctx) == 14u;

    let small = rigging_begin(1u, ctx);
    let small_ok = rigging_ok(small);
    rigging_end(small, ctx);
    return vec4(!empty_ok && !wrapped_ok && quiet, !large_ok && nothing, missing, small_ok);
}
