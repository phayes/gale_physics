// Test the fore mast of a full-rigged ship with four yards and 61 ropes. The ship defines the
// frame with y up and z towards the bow. Lengths are in metres and masses in kilograms.
// `examples/build_rigging.rs` defines the mast and writes the test buffers.

import gale_physics::constraints::joint::JointSettings_3d;
import gale_physics::dynamics::moving_frame::MovingFrame_3d;
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidState_3d,
    rigid_load_add_3d,
    rigid_point_position_3d
};
import gale_physics::effects::rigging::{
    Rigging,
    RiggingDamping,
    RiggingJoint,
    RiggingPass,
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
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::SCRATCH_SIZE;

struct Spar {
    state: RigidState_3d,
    mass: RigidBody_3d,
    wind: RigidLoad_3d,
}

// The buffer starts with the lower mast, topmast and topgallant mast, followed by the yards from
// bottom to top.
@group(1) @binding(0) var<storage, read> spars: array<Spar>;
@group(1) @binding(1) var<storage, read> joints: array<RiggingJoint>;
@group(1) @binding(2) var<storage, read> tethers: array<RiggingTether>;
@group(1) @binding(3) var<storage, read> passes: array<RiggingPass>;

const spar_count = 7u;
const pass_count = 36u;
const dt = 1.0 / 480.0;

struct MastResult {
    // This invocation's share of the load averaged over the final quarter of the steps.
    load: RigidLoad_3d,
    // Maximum gap in metres across this invocation's joints at the end of any step.
    widest_gap: f32,
    // Largest stretch after any step among this invocation's ropes, divided by rest length.
    stretch: f32,
}

// Returns the total distance between consecutive points along the rope.
fn rope_length(rigging: Rigging, tether: RiggingTether) -> f32 {
    var points = tether.points;
    var total = 0.0;
    var last = vec3f(0.0);
    for (var i = 0u; i < tether.count; i++) {
        let place = rigid_point_position_3d(rigging_load(rigging, points[i].body).pose, points[i].point);
        if i > 0u {
            total += distance(last, place);
        }
        last = place;
    }
    return total;
}

// Fix the position of the mast's foot while letting it turn freely. Only the ropes can then keep
// the mast upright.
fn mast_joint(joint: u32) -> RiggingJoint {
    var result = joints[joint];
    if result.a == rigging_frame {
        result.settings.bend_limit = 4.0;
        result.settings.lowest_twist = -4.0;
        result.settings.highest_twist = 4.0;
    }
    return result;
}

// Apply wind pressure of 100 N per square metre to all four sails.
fn sail(rigging: Rigging, steps: u32, with_ropes: bool, ctx: WorkgroupContext) -> MastResult {
    for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
        rigging_store(rigging, body, spars[body].state, spars[body].mass);
    }
    workgroupBarrier();

    let gravity = MovingFrame_3d(vec3f(0.0, -9.81, 0.0), vec3f(0.0), vec3f(0.0));
    var result = MastResult();
    for (var step = 0u; step < steps; step++) {
        for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
            rigging_move(rigging, body, spars[body].wind, gravity, RiggingDamping(3.0, 3.0), dt);
        }
        workgroupBarrier();

        var load = RigidLoad_3d();
        for (var i = 0u; i < pass_count; i++) {
            let now = passes[i];
            for (var item = ctx.index; item < now.tether_count && with_ropes; item += WORKGROUP_SIZE) {
                let tether = tethers[now.first_tether + item];
                let pull = rigging_relax_tether(rigging, tether, dt);
                load = rigid_load_add_3d(load, pull.frame_load);
            }
            for (var item = ctx.index; item < now.joint_count; item += WORKGROUP_SIZE) {
                load = rigid_load_add_3d(load, rigging_relax_joint(rigging, mast_joint(now.first_joint + item), dt).frame_load);
            }
            workgroupBarrier();
        }

        for (var item = ctx.index; item < arrayLength(&joints); item += WORKGROUP_SIZE) {
            let a = rigid_point_position_3d(rigging_load(rigging, joints[item].a).pose, joints[item].a_point);
            let b = rigid_point_position_3d(rigging_load(rigging, joints[item].b).pose, joints[item].b_point);
            result.widest_gap = max(result.widest_gap, distance(a, b));
        }
        for (var item = ctx.index; item < arrayLength(&tethers); item += WORKGROUP_SIZE) {
            result.stretch = max(result.stretch, rope_length(rigging, tethers[item]) / tethers[item].rest_length - 1.0);
        }
        workgroupBarrier();
        if step >= steps - steps / 4u {
            result.load = rigid_load_add_3d(result.load, load);
        }
    }
    let averaged = f32(steps / 4u);
    result.load = RigidLoad_3d(result.load.force / averaged, result.load.torque / averaged);
    return result;
}

// An independent double-precision simulation used the same buffers to predict these
// centre-of-mass positions after 3 s. By then the mast was nearly still, with its top leaning 2.1
// m to starboard away from the wind. Joint gaps stayed within 0.9 mm and rope stretch within 2%.
//
// The ship should feel both the combined sail force of (-23810, 0, 44873) N and the weight of the
// mast. Its total mass of 9827.23 kg gives a weight of 96405 N.
@expects(vec4(true))
@buffer(spars, fixture(fore_mast.bodies))
@buffer(joints, fixture(fore_mast.joints))
@buffer(tethers, fixture(fore_mast.tethers))
@buffer(passes, fixture(fore_mast.passes))
@pipeline_override(SCRATCH_SIZE, 1143u)
fn test_rigging_mast_stands_in_the_wind(ctx: WorkgroupContext) -> vec4<bool> {
    let rigging = rigging_begin(spar_count, ctx);
    let created = rigging_ok(rigging);
    let result = sail(rigging, 1440u, true, ctx);
    let total = rigging_total_load(result.load, ctx);
    let topmast = rigging_load(rigging, 1u).pose.position;
    let topgallant = rigging_load(rigging, 2u).pose.position;
    let course = rigging_load(rigging, 3u).pose.position;
    let royal = rigging_load(rigging, 6u).pose.position;
    rigging_end(rigging, ctx);
    return vec4(
        created && approx_eq_abs_vec3f(topmast, vec3f(-0.4825, 24.1355, 17.113), 0.005)
            && approx_eq_abs_vec3f(topgallant, vec3f(-1.4552, 36.0925, 17.7343), 0.01),
        approx_eq_abs_vec3f(course, vec3f(-0.3607, 16.7907, 17.4898), 0.005)
            && approx_eq_abs_vec3f(royal, vec3f(-2.1434, 41.8017, 17.9081), 0.015),
        approx_eq_abs_vec3f(total.force, vec3f(-23810.0, -96405.0, 44873.0), 500.0),
        result.widest_gap < 0.0015 && result.stretch < 0.022,
    );
}

// Remove the ropes and the mast falls while the joints keep its sections together. After 2 s the
// same reference simulation puts the topgallant mast's centre 3 m lower and 12 m from its
// starting point, still falling.
@expects(vec3(true))
@buffer(spars, fixture(fore_mast.bodies))
@buffer(joints, fixture(fore_mast.joints))
@buffer(tethers, fixture(fore_mast.tethers))
@buffer(passes, fixture(fore_mast.passes))
@pipeline_override(SCRATCH_SIZE, 1143u)
fn test_rigging_mast_falls_without_ropes(ctx: WorkgroupContext) -> vec3<bool> {
    let rigging = rigging_begin(spar_count, ctx);
    let created = rigging_ok(rigging);
    let result = sail(rigging, 960u, false, ctx);
    let topgallant = rigging_load(rigging, 2u);
    rigging_end(rigging, ctx);
    return vec3(
        created && approx_eq_abs_vec3f(topgallant.pose.position, vec3f(-5.5841, 33.0968, 27.8352), 0.05),
        topgallant.velocity.y < -2.0,
        result.widest_gap < 0.0015,
    );
}
