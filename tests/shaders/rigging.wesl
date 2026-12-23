// Advance one ship's rigging per workgroup by one frame of 8 steps. Report the load on each
// hull and the tension of each rope.

import gale_physics::dynamics::moving_frame::MovingFrame_3d;
import gale_physics::dynamics::rigid_body::{RigidBody_3d, RigidLoad_3d, RigidState_3d, rigid_load_add_3d};
import gale_physics::effects::rigging::{
    RiggingDamping,
    RiggingJoint,
    RiggingPass,
    RiggingTether,
    rigging_begin,
    rigging_count,
    rigging_end,
    rigging_load,
    rigging_move,
    rigging_ok,
    rigging_relax_joint,
    rigging_relax_tether,
    rigging_store,
    rigging_total_load
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_report_exhaustion;

const step_count = 8u;

struct Rig {
    frame: MovingFrame_3d,
    dt: f32,
    body_count: u32,
    pass_count: u32,
    tether_count: u32,
}

struct Spar {
    state: RigidState_3d,
    mass: RigidBody_3d,
    wind: RigidLoad_3d,
}

// All ships share the same joints, ropes and order.
@group(0) @binding(0) var<uniform> rig: Rig;
@group(0) @binding(1) var<storage, read_write> spars: array<Spar>;
@group(0) @binding(2) var<storage, read> joints: array<RiggingJoint>;
@group(0) @binding(3) var<storage, read> tethers: array<RiggingTether>;
@group(0) @binding(4) var<storage, read> passes: array<RiggingPass>;
@group(0) @binding(5) var<storage, read_write> hull_loads: array<RigidLoad_3d>;
@group(0) @binding(6) var<storage, read_write> rope_tensions: array<f32>;
@group(0) @binding(7) var<storage, read_write> rig_missing: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let base = group.x * rig.body_count;
    let rigging = rigging_begin(rig.body_count, ctx);
    for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
        rigging_store(rigging, body, spars[base + body].state, spars[base + body].mass);
    }

    var load = RigidLoad_3d();
    for (var step = 0u; step < step_count; step++) {
        workgroupBarrier();
        for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
            rigging_move(rigging, body, spars[base + body].wind, rig.frame, RiggingDamping(0.3, 0.5), rig.dt);
        }
        workgroupBarrier();

        for (var i = 0u; i < rig.pass_count; i++) {
            let now = passes[i];
            for (var item = ctx.index; item < now.tether_count; item += WORKGROUP_SIZE) {
                let rope = now.first_tether + item;
                let pull = rigging_relax_tether(rigging, tethers[rope], rig.dt);
                load = rigid_load_add_3d(load, pull.frame_load);
                if step == step_count - 1u {
                    rope_tensions[group.x * rig.tether_count + rope] = pull.tension;
                }
            }
            for (var item = ctx.index; item < now.joint_count; item += WORKGROUP_SIZE) {
                load = rigid_load_add_3d(load, rigging_relax_joint(rigging, joints[now.first_joint + item], rig.dt));
            }
            workgroupBarrier();
        }
    }

    // Every step ends with a barrier, so all invocations can now read the result.
    let steps = f32(step_count);
    let total = rigging_total_load(RigidLoad_3d(load.force / steps, load.torque / steps), ctx);
    if rigging_ok(rigging) {
        for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
            spars[base + body].state = rigging_load(rigging, body);
        }
        if ctx.index == 0u {
            hull_loads[group.x] = total;
        }
    }
    rigging_end(rigging, ctx);
    scratch_report_exhaustion(&rig_missing, ctx);
}
