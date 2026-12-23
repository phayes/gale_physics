// Check small structures against independent predictions. See `rigging_mast.test.wesl` for a full
// ship's mast.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::constraints::joint::JointSettings_3d;
import gale_physics::dynamics::moving_frame::{MovingFrame_3d, moving_frame_3d, moving_frame_rigid_load_3d};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_load_add_3d,
    rigid_point_position_3d,
    rigid_step_3d
};
import gale_physics::effects::rigging::{
    Rigging,
    RiggingContact,
    RiggingDamping,
    RiggingHold,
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
    rigging_relax_contact,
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

// A mast on a springy foot carries a swinging yard with a weight hanging from its end. Three
// ropes hold the assembly. One runs over a pulley and touches the mast twice.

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

// Returns this invocation's share of the frame load for one step. To avoid sharing bodies within
// a pass, solve ropes 0 and 2 together, then rope 1, then joints 0 and 1 together, then joint 2.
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
        load = rigid_load_add_3d(load, rigging_relax_joint(rigging, small_joint(item), small_dt).frame_load);
    }
    workgroupBarrier();
    if ctx.index == 0u {
        load = rigid_load_add_3d(load, rigging_relax_joint(rigging, small_joint(2u), small_dt).frame_load);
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

// An independent double-precision simulation runs the same structure on a moving frame for 60
// steps. It uses rotation matrices and solves a general linear system for each constraint. Each
// rope goes taut and slack, the hinge starts beyond its limit and the weight swings past its
// allowed cone. Every workgroup size should match this reference.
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

// Returns the small structure's linear momentum in the force field and its angular momentum about
// the origin in the torque field.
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

// Each step, multiply the sum of external force and weight minus the load transferred to the
// frame by the step duration. This should equal the bodies' change in momentum. The same balance
// holds for angular momentum about the origin up to a small step error.
//
// External forces total (15, 0, 34) N. The 29 kg structure weighs 284.49 N, so gravity alone
// contributes 142 N s over 120 steps, or half a second.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1075u)
fn test_rigging_load_balances_momentum(ctx: WorkgroupContext) -> vec4<bool> {
    // Correcting the yard's initial angle in one step sends it back from beyond its limit at high
    // speed. Let the motion settle before measuring.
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

// The hull floats freely in space. With no external force, the hull and structure should conserve
// their combined momentum as the weight swings. The hull receives each load one step late, so the
// error can include one step's load.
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
        // The forces from `small_load` are internal. Apply their opposite reactions to the hull.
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

        // Rotate the frame load into scene coordinates.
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

    // One step contributes about 1 N s here, much less than the momentum exchanged.
    return vec3(
        length(end.force - start.force) < 3.0,
        length(end.torque - start.torque) < 0.03 * length(start.torque),
        150.0 * length(hull.velocity - start_velocity) > 5.0 && largest > 50.0,
    );
}

// Returns the combined momentum of the hull and structure in scene coordinates. Measure angular
// momentum about the scene origin.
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

// Fix a 3 kg block at the centre of a 1 kg carrier. Together they have mass 4 kg and moments of
// inertia 1 + 6 = 7 kg m². The block just rides along, so it adds no further load. A force of 8 N
// gives 2 m/s² and a torque of 14 N m gives 2 rad/s². After 1 s both speeds reach 2.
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
            load = rigging_relax_joint(rigging, joint, small_dt).frame_load;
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

// Run a rope from a hook through two rings on a 6 kg block and back up to a second hook. The two
// vertical sides share the weight of 58.86 N, giving 29.43 N tension. Multiplying by compliance
// gives 0.02943 m of stretch. The block sinks half that distance because both sides lengthen. The
// frame bears the full weight with zero torque because the hooks are equally spaced on opposite
// sides.
//
// Set the point count of a second rope to zero to cut it.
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

// A rope stretched by 0.02 m between two rings on one body cannot shorten and must leave the body
// unchanged. Otherwise, rounding far from the origin could make it spin rapidly. Adding a third
// point on the frame should let the same rope pull.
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

// A fixed joint connects immovable body 0 to body 1 at (2, 0, 0). The frame receives the load on
// body 0. A mass of 1 kg at 2 m gives -19.62 N m about z. The joint at 1.5 m carries the weight
// 0.5 m away, so its own torque is 4.905 N m. Swapping the joint ends should give the same load
// and the opposite force and torque in the joint.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1058u)
fn test_rigging_immovable_body_passes_on_its_load(ctx: WorkgroupContext) -> vec4<bool> {
    let fixed = JointSettings_3d(up, 0.0, upright, 0.0, 0.0, 0.0, 0.0, 0.0);
    let joint = RiggingJoint(vec3f(1.0, 0.0, 0.0), 0u, vec3f(-0.5, 0.0, 0.0), 1u, fixed);
    let swapped = RiggingJoint(vec3f(-0.5, 0.0, 0.0), 1u, vec3f(1.0, 0.0, 0.0), 0u, fixed);
    let rigging = rigging_begin(2u, ctx);
    var held = RiggingHold();
    var back = RiggingHold();
    if ctx.index == 0u {
        let anchor = still(vec3f(0.5, 0.0, 0.0), upright);
        rigging_store(rigging, 0u, anchor, RigidBody_3d(vec3f(0.0), 0.0));
        rigging_store(rigging, 1u, still(vec3f(2.0, 0.0, 0.0), upright), RigidBody_3d(vec3f(4.0), 1.0));
        for (var step = 0u; step < 200u; step++) {
            rigging_move(rigging, 0u, RigidLoad_3d(vec3f(9.0), vec3f(9.0)), resting_frame, undamped, small_dt);
            rigging_move(rigging, 1u, RigidLoad_3d(), resting_frame, RiggingDamping(5.0, 5.0), small_dt);
            if step % 2u == 0u {
                held = rigging_relax_joint(rigging, joint, small_dt);
            } else {
                back = rigging_relax_joint(rigging, swapped, small_dt);
            }
        }
    }
    workgroupBarrier();
    let anchor_position = rigging_load(rigging, 0u).pose.position;
    rigging_end(rigging, ctx);
    let first = ctx.index == 0u;
    return vec4(
        !first || is_load(held.frame_load, vec3f(0.0, -9.81, 0.0), vec3f(0.0, 0.0, -19.62)),
        !first || is_load(back.frame_load, vec3f(0.0, -9.81, 0.0), vec3f(0.0, 0.0, -19.62)),
        !first || (is_load(RigidLoad_3d(held.force, held.torque), vec3f(0.0, -9.81, 0.0), vec3f(0.0, 0.0, -4.905))
            && is_load(RigidLoad_3d(back.force, back.torque), vec3f(0.0, 9.81, 0.0), vec3f(0.0, 0.0, 4.905))),
        all(anchor_position == vec3f(0.5, 0.0, 0.0)),
    );
}

// Drop a log of 3 kg flat onto a deck at y = 1. Its spheres of radius 0.1 lie 1 m and 2 m from its
// centre. It should fall 0.4 m, then lie still at y = 1.1. The deck carries 29.43 N at x = 4, a
// torque of -117.72 N m about the origin. A contact on the frame does nothing.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1041u)
fn test_rigging_contact_carries_the_weight(ctx: WorkgroupContext) -> vec4<bool> {
    let rigging = rigging_begin(1u, ctx);
    let steps = 480u;
    var load = RigidLoad_3d();
    var none = RigidLoad_3d();
    var falling = 0.0;
    if ctx.index == 0u {
        rigging_store(rigging, 0u, still(vec3f(4.0, 1.5, 0.0), upright), RigidBody_3d(1.0 / vec3f(0.1, 4.0, 4.0), 1.0 / 3.0));
        for (var step = 0u; step < 2u * steps; step++) {
            rigging_move(rigging, 0u, RigidLoad_3d(), resting_frame, undamped, 1.0 / 480.0);
            for (var end = 0u; end < 2u; end++) {
                let contact = RiggingContact(vec3f(select(2.0, -1.0, end == 0u), 0.0, 0.0), 0u, 0.1, 0.5, 0.001);
                let place = rigid_point_position_3d(rigging_load(rigging, 0u).pose, contact.point);
                let deck = SurfaceSample_3d(place.y - 1.0, up, vec3f(0.0));
                let push = rigging_relax_contact(rigging, contact, deck, 1.0 / 480.0);
                if step >= steps {
                    load = rigid_load_add_3d(load, RigidLoad_3d(push.force / f32(steps), push.torque / f32(steps)));
                }
            }
            falling = min(falling, rigging_load(rigging, 0u).velocity.y);
        }
        let deck = SurfaceSample_3d(-1.0, up, vec3f(0.0));
        none = rigging_relax_contact(rigging, RiggingContact(vec3f(0.0), rigging_frame, 0.1, 0.5, 0.001), deck, 0.1);
    }
    workgroupBarrier();
    let state = rigging_load(rigging, 0u);
    rigging_end(rigging, ctx);
    let first = ctx.index == 0u;
    return vec4(
        !first || falling < -2.7,
        approx_eq_abs_vec3f(state.pose.position, vec3f(4.0, 1.1, 0.0), 1e-3) && length(state.velocity) < 1e-2,
        !first || (approx_eq_abs_vec3f(load.force, vec3f(0.0, -29.43, 0.0), 0.05)
            && approx_eq_abs_vec3f(load.torque, vec3f(0.0, 0.0, -117.72), 0.3)),
        all(none.force == vec3f(0.0)) && all(none.torque == vec3f(0.0)),
    );
}

// Strike a deck at 1 m/s with a point 2 m from the centre of a 3 kg log at x = 4. That point gives
// 1 / 3 + 2 * 2 / 4 = 4 / 3 m per unit of push, so stopping it in 1 / 480 s takes 0.75 * 480 = 360 N.
// The deck feels it at x = 6, as a torque of -2160 N m about the origin.
@expects(true)
@pipeline_override(SCRATCH_SIZE, 1041u)
fn test_rigging_contact_pushes_where_it_touches(ctx: WorkgroupContext) -> bool {
    let rigging = rigging_begin(1u, ctx);
    var push = RigidLoad_3d();
    if ctx.index == 0u {
        var falling = still(vec3f(4.0, 1.0, 0.0), upright);
        falling.velocity = vec3f(0.0, -1.0, 0.0);
        rigging_store(rigging, 0u, falling, RigidBody_3d(1.0 / vec3f(0.1, 4.0, 4.0), 1.0 / 3.0));
        let end = RiggingContact(vec3f(2.0, 0.0, 0.0), 0u, 0.1, 0.0, 0.0);
        push = rigging_relax_contact(rigging, end, SurfaceSample_3d(0.09, up, vec3f(0.0)), 1.0 / 480.0);
    }
    workgroupBarrier();
    rigging_end(rigging, ctx);
    return ctx.index != 0u || is_load(push, vec3f(0.0, -360.0, 0.0), vec3f(0.0, 0.0, -2160.0));
}

fn is_load(load: RigidLoad_3d, force: vec3f, torque: vec3f) -> bool {
    return approx_eq_abs_vec3f(load.force, force, 0.05) && approx_eq_abs_vec3f(load.torque, torque, 0.1);
}

// After 1 s, damping at 1 per second leaves exp(-1) = 0.367879 of the velocity. At 2 per second
// it leaves exp(-2) = 0.135335 of the spin. The body spins about its long axis, and
// nothing else slows it down.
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

// Adding 1 to each invocation index gives the integers from 1 to `n`. Their sum is n (n + 1) / 2.
@expects(true)
@pipeline_override(SCRATCH_SIZE, 1024u)
fn test_rigging_total_load(ctx: WorkgroupContext) -> bool {
    let part = f32(ctx.index + 1u);
    let total = rigging_total_load(RigidLoad_3d(part * vec3f(1.0, 2.0, 0.0), part * vec3f(0.0, -1.0, 4.0)), ctx);
    let sum = 0.5 * f32(WORKGROUP_SIZE * (WORKGROUP_SIZE + 1u));
    return all(total.force == sum * vec3f(1.0, 2.0, 0.0)) && all(total.torque == sum * vec3f(0.0, -1.0, 4.0));
}

// Mark the words around two bodies. Writes to the frame or beyond the last body should leave
// everything unchanged. Both bodies should read back exactly and the frame should read as its
// origin.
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

    // Release the structure before the words below it. All 40 words should then be available
    // again.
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

// Reject invalid counts without signalling a shortage. In 32 bits, 17 × 252645136 wraps to 16
// words and would appear to fit. A valid request for two bodies needs 34 words with only 20
// available. Report the shortfall and leave room for a subsequent request for one body.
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

    // Operations on the failed reservation should have no effect.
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
