//! Simulate a structure of stiff parts held together by joints and taut ropes, with one
//! workgroup per structure. Examples are a ship's masts and yards, a crane or a suspension
//! bridge.
//!
//! The parts are rigid bodies. The workgroup keeps them in scratch memory, while joints and
//! ropes stay in your own buffers. The structure stands on a frame, such as a hull or the
//! ground. It can stand still or move, and you get back the load that the structure puts on it.
//!
//! ```wesl
//! import gale_physics::dynamics::moving_frame::MovingFrame_3d;
//! import gale_physics::dynamics::rigid_body::{RigidLoad_3d, rigid_load_add_3d};
//! import gale_physics::effects::rigging::{
//!     Rigging, RiggingDamping, RiggingJoint, RiggingPass, RiggingTether,
//!     rigging_count, rigging_move, rigging_relax_joint, rigging_relax_tether
//! };
//! import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
//!
//! const pass_count = 12u;
//!
//! @group(0) @binding(0) var<storage, read> passes: array<RiggingPass>;
//! @group(0) @binding(1) var<storage, read> tethers: array<RiggingTether>;
//! @group(0) @binding(2) var<storage, read> joints: array<RiggingJoint>;
//! @group(0) @binding(3) var<storage, read> winds: array<RigidLoad_3d>;
//!
//! // Take one step. Returns this invocation's part of the load on the frame.
//! fn step_rigging(rigging: Rigging, frame: MovingFrame_3d, dt: f32, ctx: WorkgroupContext) -> RigidLoad_3d {
//!     for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
//!         rigging_move(rigging, body, winds[body], frame, RiggingDamping(0.3, 0.5), dt);
//!     }
//!     workgroupBarrier();
//!
//!     var load = RigidLoad_3d();
//!     for (var i = 0u; i < pass_count; i++) {
//!         let now = passes[i];
//!         for (var item = ctx.index; item < now.tether_count; item += WORKGROUP_SIZE) {
//!             let pull = rigging_relax_tether(rigging, tethers[now.first_tether + item], dt);
//!             load = rigid_load_add_3d(load, pull.frame_load);
//!         }
//!         for (var item = ctx.index; item < now.joint_count; item += WORKGROUP_SIZE) {
//!             let held = rigging_relax_joint(rigging, joints[now.first_joint + item], dt);
//!             load = rigid_load_add_3d(load, held);
//!         }
//!         workgroupBarrier();
//!     }
//!     return load;
//! }
//! ```
//!
//! ### Simulate a structure
//!
//! 1. Call `rigging_begin`. Pass every body to `rigging_store`, then call
//!    `workgroupBarrier()`.
//! 2. Take several steps as in the example. Add up the loads that they return.
//! 3. Divide the sum by the number of steps and pass it to `rigging_total_load`. This gives
//!    the average load on the frame, the same in every invocation.
//! 4. Read each body with `rigging_load`, write your buffers and call `rigging_end`.
//!
//! Start with the joints closed and within their limits, and with no rope stretched far. Whatever
//! is out of place is pulled back in one step, which throws the bodies about.
//!
//! Only one invocation may store or move a given body between two barriers. The example
//! shares the work out evenly. After any `workgroupBarrier()`, every invocation can read any
//! body until the next change.
//!
//! ### Work out the order
//!
//! Two joints or ropes that hold the same body can't correct it at the same time. Before the
//! simulation starts, sort them into passes in which each body appears only once:
//!
//! 1. Take the ropes and joints one at a time. Start with those on the busiest bodies.
//! 2. Put each in the first pass that has none of its bodies yet. If there is none, add a
//!    pass. The frame doesn't count: any number of ropes in a pass can end on it.
//! 3. Write the ropes and joints to their buffers pass by pass. For each pass, write a
//!    `RiggingPass` that says which part of each buffer it uses.
//!
//! Put the joints in passes after the ropes. What is corrected last fits best, and a gap in a
//! joint shows more than a stretched rope. The number of passes is at least the number of
//! joints and ropes on the busiest body. The order affects the result slightly, but the size of
//! the workgroup only affects rounding.
//!
//! If two members of a pass share a body, one correction can overwrite the other, and the
//! structure shakes or drifts. No function checks this. The example `examples/build_rigging.rs`
//! in Gale's repository sorts a ship's mast and lays out its buffers.
//!
//! ### Choose the step
//!
//! Start with 480 steps per second. Each step solves every joint and rope once, so a load
//! travels only partway through the structure. This leaves small gaps in the joints. They grow
//! with the load and with how suddenly it comes. Halving the step reduces them to between a half
//! and a quarter.
//!
//! This table shows a ship's fore mast: three sections and four yards from 49 kg to 6 tonnes,
//! with 61 ropes and a springy foot. A wind of 100 N/m² pushes its four sails with 51 kN in
//! total. The damping is that of the example above. The gaps are the widest in 20 seconds.
//!
//! | Steps per second | The wind builds up over 5 s | The wind hits at full strength |
//! |---|---|---|
//! | 240 | 5.5 mm | 17.7 mm |
//! | 480 | 2.7 mm | 8.5 mm |
//! | 960 | 0.8 mm | 2.7 mm |
//!
//! ### Stand on something that moves
//!
//! Measure all poses from a point on the frame and along its axes. For a hull, use its centre
//! of mass. Work out the frame's motion with
//! `gale_physics::dynamics::moving_frame::moving_frame_3d` from the hull's last step. The load
//! you get back is also along these axes and about this point. Turn it into the scene with the
//! hull's orientation and add it to the hull's other loads in its next step.
//!
//! Use the average load over several steps. The load of a single step also contains rounding
//! noise, which grows with the mass of the bodies, their distance from the origin and the number
//! of steps per second. For the mast above, it can reach 2 kN of a load of 96 kN.
//!
//! The load contains the structure's weight and its resistance to being moved. The hull thus
//! feels it one step late. This is stable while the structure is light. If its mass comes near
//! the hull's, or its moment of inertia about the hull's centre comes near the hull's own, the
//! two throw each other about with growing force. To avoid this, or if the hull's mass already
//! includes the structure:
//!
//! 1. Give the hull the mass and moments of inertia of the whole, structure included. Measure
//!    all poses from the centre of mass of the whole.
//! 2. For each body, subtract
//!    `gale_physics::dynamics::moving_frame::moving_frame_rigid_load_3d` from the load. Only
//!    what the structure does beyond riding along then acts on the hull.
//!
//! ### Calm the structure
//!
//! `RiggingDamping` slows all motion relative to the frame, as air would. A rate of 0.5 per
//! second takes away most of a swing within 5 seconds. Use some `spin` damping even if swinging
//! is welcome: a long spar held on its own axis can spin about its length, and no joint or rope
//! stops it. The frame doesn't feel this damping.
//!
//! ### Rules for calling
//!
//! `rigging_begin`, `rigging_total_load` and `rigging_end` are collective. Every invocation in
//! the workgroup must call them in the same order, with the same arguments apart from its own
//! `ctx` and its own part of the load. The same goes for the barriers between passes. Chrome
//! refuses a shader unless it can see that all invocations take the same number of steps and
//! passes. Use constants, or have every invocation read the same place in a uniform buffer or a
//! read-only storage buffer. A `read_write` storage buffer doesn't work.
//!
//! The other functions are ordinary calls. They do nothing if the memory could not be reserved.
//!
//! ### Memory
//!
//! A structure needs 17 words of `workgroup::scratch` per body. `rigging_total_load` borrows 4
//! more per invocation while it runs. A ship with 27 bodies takes 459 words, and 256 more in a
//! workgroup of 64. That is 2.9 KB of the 16 KB that WebGPU guarantees. Set the scratch size when
//! you create the pipeline, because the default of 4 words per invocation is often too small.
//!
//! If the bodies don't fit, `rigging_ok` is false. The sum can also run out of memory when the
//! bodies fit. Check that `workgroup::scratch::scratch_max_missing` is zero before you use the
//! results or write them to your buffers. It covers both.
//!
//! These functions need the WGSL language feature `unrestricted_pointer_parameters`.

import gale_physics::constraints::joint::{JointEnd_3d, JointSettings_3d, joint_push_3d, joint_twist_3d};
import gale_physics::constraints::tether::{TetherPath_3d, tether_max_points, tether_pull_3d, tether_tension_xpbd};
import gale_physics::dynamics::moving_frame::{MovingFrame_3d, moving_frame_rigid_step_3d};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_inverse_mass_along_3d,
    rigid_load_add_3d,
    rigid_point_position_3d,
    rigid_shift_3d
};
import nibe_gpu::collectives::reduce::reduce_sum_vec3f;
import nibe_gpu::transforms::quaternion::quat_rotate;
import workgroup::arena::Allocation;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{scratch, scratch_acquire, scratch_release};

const words_per_body = 17u;

// Limit the count so that the number of words cannot overflow.
const max_bodies = 65536u;

/// Use this in place of a body's number for a joint or rope that ends on the frame. Give its
/// point in the frame's coordinates.
public const rigging_frame: u32 = 0xffffffffu;

/// A structure held in scratch memory. Create it with `rigging_begin`.
public struct Rigging {
    /// The scratch memory that holds the bodies. Its length is zero if the structure could
    /// not be created.
    allocation: Allocation,
}

/// A joint between two bodies, or between a body and the frame. Takes 96 bytes in a buffer.
public struct RiggingJoint {
    /// Where the joint is on body `a`, from its centre of mass along its own axes.
    a_point: vec3f,
    /// Number of body `a`, or `rigging_frame`.
    a: u32,
    /// Where the joint is on body `b`, from its centre of mass along its own axes.
    b_point: vec3f,
    /// Number of body `b`, or `rigging_frame`. Must differ from `a`.
    b: u32,
    /// What the joint holds.
    settings: JointSettings_3d,
}

/// One point on a rope's path. Takes 16 bytes in a buffer.
public struct RiggingPoint {
    /// Where the rope touches the body, from its centre of mass along its own axes.
    point: vec3f,
    /// Number of the body, or `rigging_frame`.
    body: u32,
}

/// A rope that pulls when taut. Takes 96 bytes in a buffer.
public struct RiggingTether {
    /// The first end, up to three pulleys and the last end, in order. A body may appear more
    /// than once. See `gale_physics::constraints::tether` for longer paths.
    points: array<RiggingPoint, tether_max_points>,
    /// How many of the points are used, from 2 to 5. With zero, the rope does nothing. Use
    /// that to cut a rope.
    count: u32,
    /// The longest path that leaves the rope slack, in length units.
    rest_length: f32,
    /// How far the rope stretches per unit of force.
    compliance: f32,
}

/// Joints and ropes that can be solved at the same time, because no two of them hold the same
/// body. Takes 16 bytes in a buffer. See the module introduction for how to build the list.
public struct RiggingPass {
    /// Position of the pass's first rope in the buffer of ropes.
    first_tether: u32,
    /// Number of ropes in the pass. Zero is allowed.
    tether_count: u32,
    /// Position of the pass's first joint in the buffer of joints.
    first_joint: u32,
    /// Number of joints in the pass. Zero is allowed.
    joint_count: u32,
}

/// How quickly motion relative to the frame fades, per second. Both rates must be nonnegative.
/// At a rate `r`, free motion shrinks to about a third every `1 / r` seconds.
public struct RiggingDamping {
    /// Rate for the velocity.
    velocity: f32,
    /// Rate for the spin.
    spin: f32,
}

/// What a rope did during one step.
public struct RiggingPull {
    /// The pull along the rope as a force. Zero while it is slack.
    tension: f32,
    /// The rope's load on the frame, about the frame's origin.
    frame_load: RigidLoad_3d,
}

/// Reserves scratch memory for `count` bodies. Collective.
///
/// Every invocation must pass the same `count`, from 1 to 65536. Counts outside this range fail
/// without reporting a memory shortage. Check `rigging_ok` before using results.
///
/// Scratch memory starts with unknown contents. Store every body before the first step. Always
/// call `rigging_end` when finished, even if `rigging_ok` is false.
@must_use
public fn rigging_begin(count: u32, ctx: WorkgroupContext) -> Rigging {
    // A request for zero words fails without counting as a shortage.
    let words = select(0u, count * words_per_body, count <= max_bodies);
    return Rigging(scratch_acquire(words, ctx));
}

/// Returns whether the memory was reserved. All invocations receive the same answer, so it can
/// guard a branch that contains barriers.
@must_use
public fn rigging_ok(rigging: Rigging) -> bool {
    return rigging.allocation.length > 0u;
}

/// Returns the number of bodies, or zero if the memory could not be reserved.
@must_use
public fn rigging_count(rigging: Rigging) -> u32 {
    return rigging.allocation.length / words_per_body;
}

/// Sets a body's state, mass and inertia. Numbers past the last body are ignored. Give the
/// pose, velocity and spin relative to the frame.
///
/// A body with zero inverse mass and inertia rides along with the frame and counts as part
/// of it. What joints and ropes put on it is added to the load on the frame. Its own weight
/// and the outside forces on it are not: add those to the frame yourself. Set either both to
/// zero or neither.
public fn rigging_store(rigging: Rigging, body: u32, state: RigidState_3d, mass: RigidBody_3d) {
    if body < rigging_count(rigging) {
        store_state(rigging, body, state);
        store_vector(body_start(rigging, body) + 13u, vec4f(mass.inverse_inertia, mass.inverse_mass));
    }
}

/// Returns a body's state relative to the frame. For a number past the last body, returns a
/// body at rest at the frame's origin.
@must_use
public fn rigging_load(rigging: Rigging, body: u32) -> RigidState_3d {
    if body >= rigging_count(rigging) {
        return RigidState_3d(RigidPose_3d(vec3f(0.0), vec4f(0.0, 0.0, 0.0, 1.0)), vec3f(0.0), vec3f(0.0));
    }
    let first = body_start(rigging, body);
    return RigidState_3d(
        RigidPose_3d(load_vector(first), vec4f(load_vector(first + 3u), bitcast<f32>(scratch[first + 6u]))),
        load_vector(first + 7u),
        load_vector(first + 10u),
    );
}

/// Moves one body freely for `dt` seconds. Call it for every body at the start of each step,
/// then call `workgroupBarrier()` before you solve joints and ropes.
///
/// - Add up the wind and other forces on the body in `load`, along the frame's axes with the
///   torque about the body's centre of mass. Leave out weight, which `frame` provides. A body
///   with zero inverse mass ignores its load, and the frame doesn't feel it either.
/// - Pass the same `frame`, `damping` and `dt` for every body. `dt` must be positive.
///
/// Numbers past the last body are ignored.
public fn rigging_move(
    rigging: Rigging,
    body: u32,
    load: RigidLoad_3d,
    frame: MovingFrame_3d,
    damping: RiggingDamping,
    dt: f32,
) {
    if body >= rigging_count(rigging) {
        return;
    }

    // Damp only the motion left from the last step. A body held at rest then puts its full
    // weight on its joints.
    let mass = load_mass(rigging, body);
    var state = rigging_load(rigging, body);
    if mass.inverse_mass > 0.0 {
        state.velocity *= exp(-damping.velocity * dt);
        state.spin *= exp(-damping.spin * dt);
    }
    store_state(rigging, body, moving_frame_rigid_step_3d(state, mass, load, frame, dt));
}

/// Pulls the bodies of a joint back together and returns the joint's load on the frame during
/// this step, about the frame's origin. The load is zero if the joint doesn't end on the frame.
///
/// Call this once per step for every joint, in the order of the passes. In the same pass, no
/// other call may use the same bodies. `dt` must be positive. A number past the last body counts
/// as the frame.
@must_use
public fn rigging_relax_joint(rigging: Rigging, joint: RiggingJoint, dt: f32) -> RigidLoad_3d {
    // Straighten the joint first, then close its gap.
    var a = load_end(rigging, joint.a, joint.a_point);
    var b = load_end(rigging, joint.b, joint.b_point);
    let twist = joint_twist_3d(a, b, joint.settings, dt);
    var a_state = shift_body(rigging, joint.a, a.body, RigidLoad_3d(vec3f(0.0), twist), dt);
    var b_state = shift_body(rigging, joint.b, b.body, RigidLoad_3d(vec3f(0.0), -twist), dt);
    a.pose = a_state.pose;
    b.pose = b_state.pose;

    let push = joint_push_3d(a, b, joint.settings.compliance, dt);
    let a_arm = quat_rotate(a.pose.orientation, a.point);
    let b_arm = quat_rotate(b.pose.orientation, b.point);
    a_state = shift_body(rigging, joint.a, a.body, rigid_force_at_3d(a_arm, push), dt);
    b_state = shift_body(rigging, joint.b, b.body, rigid_force_at_3d(b_arm, -push), dt);

    // An immovable body passes its load on to the frame.
    var load = RigidLoad_3d();
    if a.body.inverse_mass <= 0.0 {
        load = rigid_force_at_3d(a.pose.position + a_arm, push);
        load.torque += twist;
    }
    if b.body.inverse_mass <= 0.0 {
        load = rigid_load_add_3d(load, rigid_force_at_3d(b.pose.position + b_arm, -push));
        load.torque -= twist;
    }
    return RigidLoad_3d(load.force / (dt * dt), load.torque / (dt * dt));
}

/// Pulls in a rope if it is stretched. Returns its tension and its load on the frame during
/// this step.
///
/// Call this once per step for every rope, in the order of the passes. In the same pass, no
/// other call may use the same bodies. `dt` must be positive. A number past the last body counts
/// as the frame. A rope that touches only one body does nothing.
///
/// Give a rope some compliance if the bodies may be unable to make it shorter. An example is a
/// block on a rope that is stretched straight between two points of the frame. With zero
/// compliance, such a rope throws the block away.
@must_use
public fn rigging_relax_tether(rigging: Rigging, tether: RiggingTether, dt: f32) -> RiggingPull {
    var points = tether.points;
    let count = min(tether.count, tether_max_points);

    // Find the points in the frame and the way the rope pulls on each.
    var path = TetherPath_3d();
    path.count = count;
    for (var i = 0u; i < count; i++) {
        path.points[i] = rigid_point_position_3d(rigging_load(rigging, points[i].body).pose, points[i].point);
    }
    var pull = tether_pull_3d(path, tether.rest_length);
    if pull.stretch <= 0.0 {
        return RiggingPull();
    }

    // Add up the pulls on each body before weighing it, because a rope can touch it more
    // than once. Keep the sum at the body's first point.
    var loads = array<RigidLoad_3d, tether_max_points>();
    var weight_sum = 0.0;
    var body_count = 0u;
    for (var i = 0u; i < count; i++) {
        if !is_first_visit(tether, i) {
            continue;
        }
        body_count++;
        let pose = rigging_load(rigging, points[i].body).pose;
        for (var j = i; j < count; j++) {
            if points[j].body == points[i].body {
                let arm = quat_rotate(pose.orientation, points[j].point);
                loads[i] = rigid_load_add_3d(loads[i], rigid_force_at_3d(arm, pull.directions[j]));
            }
        }
        weight_sum += rigid_inverse_mass_along_3d(pose, load_mass(rigging, points[i].body), loads[i]);
    }

    // A rope can't move the only body it touches. Rounding would leave a tiny load here, and
    // the solve would blow it up.
    if body_count < 2u {
        return RiggingPull();
    }

    // Shift the bodies. An immovable one passes its load on to the frame.
    let tension = tether_tension_xpbd(pull.stretch, weight_sum, tether.compliance, dt);
    var frame_load = RigidLoad_3d();
    for (var i = 0u; i < count; i++) {
        let mass = load_mass(rigging, points[i].body);
        if mass.inverse_mass <= 0.0 {
            frame_load = rigid_load_add_3d(frame_load, rigid_force_at_3d(path.points[i], pull.directions[i]));
        } else if is_first_visit(tether, i) {
            let correction = RigidLoad_3d(tension * loads[i].force, tension * loads[i].torque);
            _ = shift_body(rigging, points[i].body, mass, correction, dt);
        }
    }
    let force = tension / (dt * dt);
    return RiggingPull(force, RigidLoad_3d(force * frame_load.force, force * frame_load.torque));
}

/// Adds up the loads of all invocations and returns the total to each. Collective.
///
/// Pass the sum of what this invocation got from `rigging_relax_joint` and
/// `rigging_relax_tether`. For the average over several steps, divide that sum by the number of
/// steps first. The total is what the structure puts on the frame: its weight, the outside
/// forces on it and its resistance to being moved.
///
/// Borrows 4 words of `workgroup::scratch` per invocation. If they don't fit, the result is
/// meaningless and `workgroup::scratch::scratch_max_missing` is not zero.
@must_use
public fn rigging_total_load(load: RigidLoad_3d, ctx: WorkgroupContext) -> RigidLoad_3d {
    let force = reduce_sum_vec3f(load.force, ctx);
    let torque = reduce_sum_vec3f(load.torque, ctx);
    return RigidLoad_3d(force, torque);
}

/// Releases the structure's scratch memory. Collective. Call it once for every
/// `rigging_begin`, also when `rigging_ok` is false.
///
/// First release everything you acquired from the stack end of `workgroup::scratch` after
/// this structure. Otherwise its memory stays reserved.
public fn rigging_end(rigging: Rigging, ctx: WorkgroupContext) {
    // Releasing a failed allocation has no effect.
    _ = scratch_release(rigging.allocation, ctx);
}

// Returns whether no earlier point of the path is on the same body.
fn is_first_visit(tether: RiggingTether, point: u32) -> bool {
    var points = tether.points;
    for (var i = 0u; i < point; i++) {
        if points[i].body == points[point].body {
            return false;
        }
    }
    return true;
}

// Reads one side of a joint.
fn load_end(rigging: Rigging, body: u32, point: vec3f) -> JointEnd_3d {
    return JointEnd_3d(rigging_load(rigging, body).pose, load_mass(rigging, body), point);
}

// Applies a correction to a body and returns its new state. Leaves an immovable body as it is.
fn shift_body(rigging: Rigging, body: u32, mass: RigidBody_3d, correction: RigidLoad_3d, dt: f32) -> RigidState_3d {
    // Never write immovable bodies, because the frame can appear many times in one pass.
    let state = rigging_load(rigging, body);
    if mass.inverse_mass <= 0.0 {
        return state;
    }
    let shifted = rigid_shift_3d(state, mass, correction, dt);
    store_state(rigging, body, shifted);
    return shifted;
}

// Returns a body's inverse mass and inertia, or zeros for the frame.
fn load_mass(rigging: Rigging, body: u32) -> RigidBody_3d {
    if body >= rigging_count(rigging) {
        return RigidBody_3d(vec3f(0.0), 0.0);
    }
    let first = body_start(rigging, body) + 13u;
    return RigidBody_3d(load_vector(first), bitcast<f32>(scratch[first + 3u]));
}

// Writes the state of an existing body.
fn store_state(rigging: Rigging, body: u32, state: RigidState_3d) {
    let first = body_start(rigging, body);
    store_vector(first, vec4f(state.pose.position, state.pose.orientation.x));
    store_vector(first + 4u, vec4f(state.pose.orientation.yzw, state.velocity.x));
    store_vector(first + 8u, vec4f(state.velocity.yz, state.spin.xy));
    scratch[first + 12u] = bitcast<u32>(state.spin.z);
}

// Returns the first scratch word of a body.
fn body_start(rigging: Rigging, body: u32) -> u32 {
    return rigging.allocation.first + body * words_per_body;
}

// Reads three words of scratch memory as a vector.
fn load_vector(first: u32) -> vec3f {
    return bitcast<vec3f>(vec3u(scratch[first], scratch[first + 1u], scratch[first + 2u]));
}

// Writes four words of scratch memory.
fn store_vector(first: u32, value: vec4f) {
    let words = bitcast<vec4u>(value);
    scratch[first] = words.x;
    scratch[first + 1u] = words.y;
    scratch[first + 2u] = words.z;
    scratch[first + 3u] = words.w;
}
