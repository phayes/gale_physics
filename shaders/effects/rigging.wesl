//! Simulate rigid bodies connected by joints and taut ropes. Use one workgroup per structure,
//! such as a ship's masts and yards, a crane or a suspension bridge.
//!
//! The structure attaches to a frame, such as the ground or a moving hull. You can use the force
//! and torque the structure exerts on the frame to update the hull's motion. The workgroup
//! borrows `workgroup::scratch` for the bodies. Keep joints and ropes in your own buffers.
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
//!             load = rigid_load_add_3d(load, held.frame_load);
//!         }
//!         workgroupBarrier();
//!     }
//!     return load;
//! }
//! ```
//!
//! ### Simulate a structure
//!
//! Start with the joints closed and within their limits. Avoid large initial stretches in the
//! ropes. Correcting a large error in one step can send bodies flying.
//!
//! 1. Call `rigging_begin`, store each body with `rigging_store` and call `workgroupBarrier()`.
//! 2. Take several steps as above. In each invocation, add up the loads it receives.
//! 3. Divide each invocation's sum by the number of steps and call `rigging_total_load`. Every
//!    invocation receives the same average load on the frame.
//! 4. Read each body with `rigging_load`, write the results to your buffers and call
//!    `rigging_end`.
//!
//! Between barriers, only one invocation may store or move a given body. The example divides the
//! bodies evenly among invocations. After `workgroupBarrier()`, all invocations can read any body
//! until the next change.
//!
//! ### Work out the order
//!
//! A pass is a group of ropes and joints you can solve together. If two share a body, one
//! correction can overwrite the other and make the structure shake or drift. No function checks
//! for this conflict. Arrange the passes before the simulation starts.
//!
//! 1. Start with the ropes attached to the busiest bodies, those with the most connections.
//! 2. Put each rope in the first pass that uses none of its bodies. Add a pass if necessary. The
//!    frame is exempt, so any number of ropes in a pass may end there.
//! 3. Repeat for joints in separate passes after the ropes. Write each buffer in pass order. Use
//!    a `RiggingPass` to identify each pass's range in both buffers.
//!
//! Later corrections fit best. Solving joints last helps hide gaps, which are easier to see than
//! rope stretch. You need at least as many passes as there are joints and ropes on the busiest
//! body. Pass order changes the result slightly. Workgroup size affects only rounding. See
//! `examples/build_rigging.rs` for the ordering and buffer layout of a ship's mast.
//!
//! ### Choose the step
//!
//! Start at 480 steps per second. Each step corrects every joint and rope once, so a load travels
//! only partway through the structure. Heavier or more sudden loads leave wider gaps at joints.
//! Halving the step reduces gaps to between a quarter and a half of their previous size.
//!
//! The table gives the widest joint gap over 20 seconds on a ship's fore mast. Its three sections
//! and four yards range from 49 kg to 6 tonnes. It has 61 ropes and a springy foot. Wind pressure
//! of 100 N/m² on four sails gives a total force of 51 kN. Damping matches the example above.
//!
//! | Steps per second | Wind builds over 5 s | Wind hits at full strength |
//! |---|---|---|
//! | 240 | 5.5 mm | 17.7 mm |
//! | 480 | 2.7 mm | 8.5 mm |
//! | 960 | 0.8 mm | 2.7 mm |
//!
//! ### Stand on something that moves
//!
//! Measure poses from one point on the frame, along its axes. For a hull, use its centre of mass.
//! Pass the hull's last step to `gale_physics::dynamics::moving_frame::moving_frame_3d`. The
//! returned loads use the same axes, with torque about the chosen point. Rotate the loads into
//! scene coordinates using the hull's orientation and add them to its other loads for the next
//! hull step.
//!
//! Average loads over several steps. Rounding noise in a single step grows with body mass,
//! distance from the origin and steps per second. For this mast it can reach 2 kN out of 96 kN.
//!
//! The hull feels the structure's weight and resistance to motion one step late. This is stable
//! for a light structure. If its mass approaches the hull's mass, or its moment of inertia about
//! the hull's centre approaches the hull's own, each can drive the other into increasingly
//! violent motion.
//!
//! To avoid this instability, or if the hull's mass already includes the structure, follow these
//! steps.
//!
//! 1. Give the hull the combined mass and moments of inertia. Measure every pose from the
//!    combined centre of mass.
//! 2. For each body, subtract `gale_physics::dynamics::moving_frame::moving_frame_rigid_load_3d`
//!    from the load. Apply only the difference to the hull.
//!
//! ### Calm the structure
//!
//! Use `RiggingDamping` to slow motion relative to the frame, much like air resistance. A rate of
//! 0.5 per second removes most of a swing within 5 seconds. Even if you want the swing, use some
//! `spin` damping. A long spar held along its axis can spin around it without any joint or rope
//! slowing it down. The frame feels no load from damping.
//!
//! ### Let things break
//!
//! Choose how much load each part can take and record broken parts in your own buffer. Gale
//! does not remember breaks between steps.
//!
//! - **Cut a rope** when the `tension` from `rigging_relax_tether` exceeds its strength. Set
//!   the rope's `count` to zero.
//! - **Let a joint swing** when the magnitude of `torque` from `rigging_relax_joint` exceeds
//!   its limit. Set `bend_limit` to about 2 radians, `lowest_twist` to -4 and `highest_twist`
//!   to 4. The ends stay connected.
//! - **Detach a joint** when the magnitude of its `force` exceeds its limit. Skip that joint
//!   in later calls to `rigging_relax_joint`. Other joints and ropes can still hold the part
//!   up.
//!
//! An impact can briefly raise the load far above its average. To ignore short spikes, average
//! the load over several steps or require several consecutive overloads. For a flexible joint,
//! you can use the angle at which it breaks instead. See
//! `gale_physics::constraints::joint::joint_angles_3d`.
//!
//! ### Land on the frame
//!
//! By default, bodies pass through the frame and each other. To catch a falling part on a deck
//! or the ground, place a `RiggingContact` sphere at each likely point of contact. For a long
//! pole, start with one at each end. Call `rigging_relax_contact` for each sphere after the
//! joints and ropes in every step. This leaves collisions between bodies to your application.
//!
//! ### Rules for calling
//!
//! Every invocation in the workgroup must call `rigging_begin`, `rigging_total_load` and
//! `rigging_end` in the same order. Arguments must match except for each invocation's `ctx` and
//! share of the load. All invocations must also reach the barriers between passes in the same
//! order.
//!
//! Chrome must be able to verify that every invocation takes the same number of steps and passes.
//! Use constants or read the counts from the same location in a uniform or read-only storage
//! buffer. A `read_write` storage buffer won't work.
//!
//! Individual invocations can call the other functions independently. They have no effect if the
//! reservation fails.
//!
//! ### Memory
//!
//! `rigging_begin` takes 17 words of `workgroup::scratch` per body. While `rigging_total_load`
//! runs it needs 4 extra words per invocation. For a ship with 27 bodies and a workgroup of 64, allow 459 words
//! plus 256 for the sum. That's 2.9 KB of the 16 KB WebGPU guarantees. Set the size when creating
//! the pipeline. The default of 4 words per invocation is often too small.
//!
//! Check `rigging_ok` to see whether the bodies fit. Even if they fit, the sum can run out of
//! memory. Before using results or writing them to buffers, also check that
//! `workgroup::scratch::scratch_max_missing` is zero. It reports shortages from either operation.
//!
//! These functions require the WGSL language feature `unrestricted_pointer_parameters`.

import gale_physics::collision::contact::contact_project_rigid_3d;
import gale_physics::collision::surface::SurfaceSample_3d;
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

// Bound the body count so a valid request fits in the word count.
const max_bodies = 65536u;

/// Use this body index to attach a joint or rope directly to the frame. Express the attachment
/// point in frame coordinates.
public const rigging_frame: u32 = 0xffffffffu;

/// A structure whose bodies share scratch memory. Call `rigging_begin` to create it.
public struct Rigging {
    /// Scratch space for the bodies. A length of zero means the reservation failed.
    allocation: Allocation,
}

/// Connects two bodies or one body and the frame. Each joint uses 96 bytes in a buffer.
public struct RiggingJoint {
    /// Offset from the centre of mass of `a` to the joint, in `a`'s axes.
    a_point: vec3f,
    /// Body index for the first end, or `rigging_frame`.
    a: u32,
    /// Offset from the centre of mass of `b` to the joint, in `b`'s axes.
    b_point: vec3f,
    /// Body index for the second end, or `rigging_frame`. Must differ from `a`.
    b: u32,
    /// Resting orientation, limits and flexibility of the joint.
    settings: JointSettings_3d,
}

/// A rope end or pulley. Each point uses 16 bytes in a buffer.
public struct RiggingPoint {
    /// Offset from the body's centre of mass to the rope contact, in the body's axes.
    point: vec3f,
    /// Index of the supporting body, or `rigging_frame`.
    body: u32,
}

/// A rope that pulls only when taut. Each rope uses 96 bytes in a buffer.
public struct RiggingTether {
    /// List the first end, up to three pulleys and the last end in order. The rope can visit a
    /// body more than once. For longer paths see `gale_physics::constraints::tether`.
    points: array<RiggingPoint, tether_max_points>,
    /// Number of points in use, from 2 to 5. Set it to zero to cut the rope and stop it pulling.
    count: u32,
    /// Maximum path length in length units before the rope starts to pull.
    rest_length: f32,
    /// Distance the rope stretches for each unit of tension.
    compliance: f32,
}

/// A group of ropes and joints to solve in parallel. No two may share a body. Each pass uses 16
/// bytes in a buffer. See the module introduction for how to group them.
public struct RiggingPass {
    /// Index of the first rope in this pass in the rope buffer.
    first_tether: u32,
    /// Rope count for this pass, which may be zero.
    tether_count: u32,
    /// Index of the first joint in this pass in the joint buffer.
    first_joint: u32,
    /// Joint count for this pass, which may be zero.
    joint_count: u32,
}

/// Rates at which motion relative to the frame slows. Give both as nonnegative values per second.
/// At rate `r`, free motion falls to about a third every `1 / r` seconds.
public struct RiggingDamping {
    /// How quickly linear velocity decays.
    velocity: f32,
    /// How quickly spin decays.
    spin: f32,
}

/// A sphere that marks where a body can touch a surface. Uses 32 bytes in a buffer.
public struct RiggingContact {
    /// Offset from the body's centre of mass to the sphere's centre, in the body's axes.
    point: vec3f,
    /// Index of the body carrying the sphere.
    body: u32,
    /// Nonnegative radius of the sphere, such as half the thickness of a spar.
    radius: f32,
    /// Nonnegative coefficient of friction. Try 0.4 for wood on wood.
    friction: f32,
    /// Maximum depth of overlap from earlier steps to correct per call. Use a nonnegative
    /// length.
    max_correction: f32,
}

/// Force and torque at a joint during one step, expressed in the frame's axes.
public struct RiggingHold {
    /// Force on body `a` at the joint. Body `b` feels the opposite force.
    force: vec3f,
    /// Torque on body `a` that resists bending and twisting beyond the joint limits. It is
    /// zero within the limits. Body `b` feels the opposite torque.
    torque: vec3f,
    /// Force on the frame and torque about its origin. Includes loads on bodies fixed to the
    /// frame. Both are zero when both ends can move.
    frame_load: RigidLoad_3d,
}

/// Tension and load from one rope during a step.
public struct RiggingPull {
    /// Force along the rope. A slack rope gives zero.
    tension: f32,
    /// Force on the frame and torque about its origin.
    frame_load: RigidLoad_3d,
}

/// Reserves scratch space for `count` bodies across the workgroup.
///
/// Every invocation must call with the same `count` from 1 to 65536. Other counts fail without
/// reporting a memory shortage. Check `rigging_ok` before using the results.
///
/// The initial contents are unknown. Store every body before the first step. Always finish with
/// `rigging_end`, even when `rigging_ok` is false.
@must_use
public fn rigging_begin(count: u32, ctx: WorkgroupContext) -> Rigging {
    // Request zero words for invalid counts so failure doesn't signal a shortage.
    let words = select(0u, count * words_per_body, count <= max_bodies);
    return Rigging(scratch_acquire(words, ctx));
}

/// Returns true if the bodies fit in scratch memory. All invocations get the same result, so you
/// can use it to guard a branch containing barriers.
@must_use
public fn rigging_ok(rigging: Rigging) -> bool {
    return rigging.allocation.length > 0u;
}

/// Returns the number of bodies in scratch memory, or zero if the reservation failed.
@must_use
public fn rigging_count(rigging: Rigging) -> u32 {
    return rigging.allocation.length / words_per_body;
}

/// Stores one body's state, inverse mass and inverse inertia. Express its pose, velocity and spin
/// relative to the frame. Indices beyond the last body have no effect.
///
/// Set inverse mass and inverse inertia both to zero or both to nonzero values. With both zero,
/// the body rides with the frame. Its joints and ropes contribute to the frame load. Add its own
/// weight and any external forces directly to the frame yourself.
public fn rigging_store(rigging: Rigging, body: u32, state: RigidState_3d, mass: RigidBody_3d) {
    if body < rigging_count(rigging) {
        store_state(rigging, body, state);
        store_vector(body_start(rigging, body) + 13u, vec4f(mass.inverse_inertia, mass.inverse_mass));
    }
}

/// Returns the body's state in frame coordinates. An index beyond the last body gives a body at
/// rest at the frame's origin.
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

/// Advances one body for `dt` seconds. Call once per body at the start of the step, then call
/// `workgroupBarrier()` before solving joints and ropes. An index beyond the last body has no
/// effect.
///
/// Combine wind and other applied forces in `load`. Use the frame's axes and measure torque
/// about the body's centre of mass. Omit weight because `frame` supplies it. For a body with
/// zero inverse mass, apply its weight and external loads directly to the frame. This function
/// ignores its `load`.
///
/// Use the same `frame` and positive `dt` for every body. You can set `damping` separately for
/// each body.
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

    // Damp the previous step's motion before applying gravity so the joints carry the full weight
    // of a body held still.
    let mass = load_mass(rigging, body);
    var state = rigging_load(rigging, body);
    if mass.inverse_mass > 0.0 {
        state.velocity *= exp(-damping.velocity * dt);
        state.spin *= exp(-damping.spin * dt);
    }
    store_state(rigging, body, moving_frame_rigid_step_3d(state, mass, load, frame, dt));
}

/// Adjusts the connected bodies to keep the joint ends together and limit bending and
/// twisting. Returns the force and torque on end `a` and the load on the frame for this step.
///
/// Call once per joint per step in pass order. Only the frame can be shared by calls in
/// the same pass. An index beyond the last body refers to the frame. Use a positive `dt` in seconds.
@must_use
public fn rigging_relax_joint(rigging: Rigging, joint: RiggingJoint, dt: f32) -> RiggingHold {
    // Correct the angles before measuring the gap between attachment points.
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

    // Include each fixed end's push and twist in the frame load.
    var load = RigidLoad_3d();
    if a.body.inverse_mass <= 0.0 {
        load = rigid_force_at_3d(a.pose.position + a_arm, push);
        load.torque += twist;
    }
    if b.body.inverse_mass <= 0.0 {
        load = rigid_load_add_3d(load, rigid_force_at_3d(b.pose.position + b_arm, -push));
        load.torque -= twist;
    }
    let frame_load = RigidLoad_3d(load.force / (dt * dt), load.torque / (dt * dt));
    return RiggingHold(push / (dt * dt), twist / (dt * dt), frame_load);
}

/// Corrects a body's motion where a contact sphere meets a surface such as a ship's deck.
/// Returns the force on the surface and its torque about the frame's origin for this step.
/// If the sphere is clear of the surface, the normal is zero or the body has zero inverse
/// mass, the body stays unchanged and the load is zero.
///
/// Get `pose` from `rigging_load(rigging, contact.body).pose`. Sample `surface` at the
/// sphere's centre, `rigid_point_position_3d(pose, contact.point)`, in frame coordinates.
/// A surface fixed to the frame has zero velocity in these coordinates.
///
/// Call once per contact after the joints and ropes in each step. Use a positive `dt` in
/// seconds. Handle contacts on the same body in sequence, sampling again after each
/// correction. No other invocation may use that body until the next barrier.
@must_use
public fn rigging_relax_contact(
    rigging: Rigging,
    contact: RiggingContact,
    surface: SurfaceSample_3d,
    dt: f32,
) -> RigidLoad_3d {
    let mass = load_mass(rigging, contact.body);
    if mass.inverse_mass <= 0.0 {
        return RigidLoad_3d();
    }
    let before = rigging_load(rigging, contact.body);
    let landed = contact_project_rigid_3d(before, mass, contact.point, contact.radius, surface, contact.friction,
        contact.max_correction, dt);
    store_state(rigging, contact.body, landed.state);
    return rigid_force_at_3d(before.pose.position + landed.offset, -landed.push / (dt * dt));
}

/// Shortens a stretched rope and returns its tension and load on the frame for this step. A rope
/// touching only one body has no effect.
///
/// Call once per rope per step in pass order. No other call in the pass may use any of its
/// bodies. Give a positive `dt` in seconds. An index beyond the last body refers to the frame.
///
/// Use positive compliance if the bodies might be unable to shorten the path. A rope stretched
/// straight between two frame points can throw a block on the rope far away with zero compliance.
@must_use
public fn rigging_relax_tether(rigging: Rigging, tether: RiggingTether, dt: f32) -> RiggingPull {
    var points = tether.points;
    let count = min(tether.count, tether_max_points);

    // Locate each point in frame coordinates to find the pull from its neighbours.
    var path = TetherPath_3d();
    path.count = count;
    for (var i = 0u; i < count; i++) {
        path.points[i] = rigid_point_position_3d(rigging_load(rigging, points[i].body).pose, points[i].point);
    }
    var pull = tether_pull_3d(path, tether.rest_length);
    if pull.stretch <= 0.0 {
        return RiggingPull();
    }

    // A rope may visit a body several times. Sum its pulls at the first visit before calculating
    // how readily the body moves.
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

    // Pulls on a single body cancel. Skip the solve so it can't amplify rounding errors in that
    // sum.
    if body_count < 2u {
        return RiggingPull();
    }

    // Move each free body once and collect the load from every fixed point.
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

/// Sums the workgroup's loads and returns the total to every invocation.
///
/// Each invocation adds the `frame_load` from its calls to `rigging_relax_joint` and
/// `rigging_relax_tether`. Add the result of `rigging_relax_contact` only for surfaces that
/// belong to the frame. Pass this sum as `load`. To average over several steps, divide by the
/// number of steps before calling.
///
/// This collective borrows 4 words of `workgroup::scratch` per invocation. If they don't fit,
/// `workgroup::scratch::scratch_max_missing` is nonzero and the result is unusable.
@must_use
public fn rigging_total_load(load: RigidLoad_3d, ctx: WorkgroupContext) -> RigidLoad_3d {
    let force = reduce_sum_vec3f(load.force, ctx);
    let torque = reduce_sum_vec3f(load.torque, ctx);
    return RigidLoad_3d(force, torque);
}

/// Releases the structure's scratch space. Every invocation must call this once per
/// `rigging_begin`, even when `rigging_ok` is false.
///
/// First release any later allocations from the stack end of `workgroup::scratch`. Otherwise the
/// structure's memory stays reserved.
public fn rigging_end(rigging: Rigging, ctx: WorkgroupContext) {
    // A failed reservation has no memory to release.
    _ = scratch_release(rigging.allocation, ctx);
}

// Returns true at the first point where this rope touches a given body.
fn is_first_visit(tether: RiggingTether, point: u32) -> bool {
    var points = tether.points;
    for (var i = 0u; i < point; i++) {
        if points[i].body == points[point].body {
            return false;
        }
    }
    return true;
}

// Combines an attachment point with its body's pose and mass properties.
fn load_end(rigging: Rigging, body: u32, point: vec3f) -> JointEnd_3d {
    return JointEnd_3d(rigging_load(rigging, body).pose, load_mass(rigging, body), point);
}

// Applies the correction and returns the updated state. Fixed bodies keep their state.
fn shift_body(rigging: Rigging, body: u32, mass: RigidBody_3d, correction: RigidLoad_3d, dt: f32) -> RigidState_3d {
    // Avoid writes to fixed bodies because several calls can share the frame in one pass.
    let state = rigging_load(rigging, body);
    if mass.inverse_mass <= 0.0 {
        return state;
    }
    let shifted = rigid_shift_3d(state, mass, correction, dt);
    store_state(rigging, body, shifted);
    return shifted;
}

// Reads inverse mass and inverse inertia. The frame has zero for both.
fn load_mass(rigging: Rigging, body: u32) -> RigidBody_3d {
    if body >= rigging_count(rigging) {
        return RigidBody_3d(vec3f(0.0), 0.0);
    }
    let first = body_start(rigging, body) + 13u;
    return RigidBody_3d(load_vector(first), bitcast<f32>(scratch[first + 3u]));
}

// Updates a stored body's motion and pose without changing its mass properties.
fn store_state(rigging: Rigging, body: u32, state: RigidState_3d) {
    let first = body_start(rigging, body);
    store_vector(first, vec4f(state.pose.position, state.pose.orientation.x));
    store_vector(first + 4u, vec4f(state.pose.orientation.yzw, state.velocity.x));
    store_vector(first + 8u, vec4f(state.velocity.yz, state.spin.xy));
    scratch[first + 12u] = bitcast<u32>(state.spin.z);
}

// Returns the index where this body's data starts in scratch memory.
fn body_start(rigging: Rigging, body: u32) -> u32 {
    return rigging.allocation.first + body * words_per_body;
}

// Reads three consecutive scratch words as the components of a vector.
fn load_vector(first: u32) -> vec3f {
    return bitcast<vec3f>(vec3u(scratch[first], scratch[first + 1u], scratch[first + 2u]));
}

// Stores the vector's four components in consecutive scratch words.
fn store_vector(first: u32, value: vec4f) {
    let words = bitcast<vec4u>(value);
    scratch[first] = words.x;
    scratch[first + 1u] = words.y;
    scratch[first + 2u] = words.z;
    scratch[first + 3u] = words.w;
}
