// Give each workgroup one ship. Advance its rigging by 8 steps per frame and report the hull load
// and each rope's tension.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::moving_frame::moving_frame_3d;
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidState_3d,
    rigid_load_add_3d,
    rigid_point_position_3d
};
import gale_physics::effects::rigging::{
    RiggingContact,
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
    rigging_relax_contact,
    rigging_relax_joint,
    rigging_relax_tether,
    rigging_store,
    rigging_total_load
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{scratch_max_missing, scratch_report_exhaustion};

const step_count = 8u;

struct Rig {
    gravity: vec3f,
    // Duration of one of the 8 rigging steps. All 8 together span one hull step.
    dt: f32,
    body_count: u32,
    pass_count: u32,
    tether_count: u32,
    // Greatest force in newtons that a joint withstands.
    joint_strength: f32,
}

// Each mast or yard can move. Include wind on parts fixed to the hull in the hull's own loads.
struct Spar {
    state: RigidState_3d,
    mass: RigidBody_3d,
    wind: RigidLoad_3d,
}

// The hull simulation supplies the states at the start and end of its last step.
struct HullStep {
    before: RigidState_3d,
    after: RigidState_3d,
}

// Use one set of joints, ropes and passes for every ship.
@group(0) @binding(0) var<uniform> rig: Rig;
@group(0) @binding(1) var<storage, read_write> spars: array<Spar>;
@group(0) @binding(2) var<storage, read> joints: array<RiggingJoint>;
@group(0) @binding(3) var<storage, read> tethers: array<RiggingTether>;
@group(0) @binding(4) var<storage, read> passes: array<RiggingPass>;
@group(0) @binding(5) var<storage, read_write> hull_loads: array<RigidLoad_3d>;

// Use tensions only for drawing or sound. Discard them when `rig_missing` is nonzero.
@group(0) @binding(6) var<storage, read_write> rope_tensions: array<f32>;
@group(0) @binding(7) var<storage, read_write> rig_missing: atomic<u32>;
@group(0) @binding(8) var<storage, read> hulls: array<HullStep>;
@group(0) @binding(9) var<storage, read_write> overloaded: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let base = group.x * rig.body_count;
    let hull = hulls[group.x];
    let frame = moving_frame_3d(hull.before, hull.after, rig.gravity, f32(step_count) * rig.dt);
    let rigging = rigging_begin(rig.body_count, ctx);
    for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
        rigging_store(rigging, body, spars[base + body].state, spars[base + body].mass);
    }

    var load = RigidLoad_3d();
    for (var step = 0u; step < step_count; step++) {
        workgroupBarrier();
        for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
            rigging_move(rigging, body, spars[base + body].wind, frame,RiggingDamping(0.3, 0.5), rig.dt);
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
                let held = rigging_relax_joint(rigging, joints[now.first_joint + item], rig.dt);
                load = rigid_load_add_3d(load, held.frame_load);
                if step == step_count - 1u && length(held.force) > rig.joint_strength {
                    atomicAdd(&overloaded, 1u);
                }
            }
            workgroupBarrier();
        }

        // Let the lower end of each spar land on the deck.
        for (var body = ctx.index; body < rigging_count(rigging); body += WORKGROUP_SIZE) {
            let foot = RiggingContact(vec3f(0.0, -1.0, 0.0), body, 0.1, 0.4, 0.01);
            let height = rigid_point_position_3d(rigging_load(rigging, body).pose, foot.point).y;
            let deck = SurfaceSample_3d(height, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
            load = rigid_load_add_3d(load, rigging_relax_contact(rigging, foot, deck, rig.dt));
        }
    }

    // The barrier at the end of each step makes the final state visible to every invocation.
    let steps = f32(step_count);
    let total = rigging_total_load(RigidLoad_3d(load.force / steps, load.torque / steps), ctx);

    // Update the saved state only if scratch space held both the bodies and the load sum.
    let missing = scratch_max_missing(ctx);
    if rigging_ok(rigging) && missing == 0u {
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
