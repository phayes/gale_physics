//! Move the ship's masts and yards under the pull of her sails.

public import workgroup::context::WORKGROUP_SIZE;
import gale_physics::constraints::joint::joint_angles_3d;
import gale_physics::dynamics::moving_frame::moving_frame_rigid_load_3d;
import gale_physics::dynamics::rigid_body::{RigidLoad_3d, rigid_force_at_3d, rigid_load_add_3d};
import gale_physics::effects::rigging::{
    Rigging,
    RiggingDamping,
    rigging_begin,
    rigging_end,
    rigging_load,
    rigging_move,
    rigging_ok,
    rigging_relax_joint,
    rigging_relax_tether,
    rigging_store,
    rigging_total_load
};
import nibe_gpu::transforms::quaternion::quat_rotate;
import package::ship_state::{
    Pin,
    bodies,
    exchanges,
    hoisted_at,
    joints,
    missing,
    mounted,
    on_board,
    passes,
    pin_place,
    pins,
    pulls,
    scene,
    ship,
    spar_count,
    tethers
};
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{scratch_max_missing, scratch_report_exhaustion};

const steps_per_second = 480.0;

// How far a broken mast can hang over, in radians.
const broken_bend = 2.2;

// Break the upper parts of a mast that bend too far on the part below.
fn break_mast(rigging: Rigging, spar: u32) {
    if bodies[spar].kind != 5u {
        return;
    }
    for (var i = 0u; i < arrayLength(&joints); i++) {
        let joint = joints[i];
        if joint.b == spar {
            let below = rigging_load(rigging, joint.a).pose.orientation;
            let bend = joint_angles_3d(below, rigging_load(rigging, spar).pose.orientation, joint.settings).bend;
            if length(bend) > bodies[spar].turned {
                bodies[spar].broken = 1u;
            }
        }
    }
}

// Returns the load of one held point on a spar about its centre, or on the hull about hers. Use
// `spar_count` for the hull.
fn pin_load(pin: Pin, force: vec3f, spar: u32) -> RigidLoad_3d {
    var load = RigidLoad_3d();
    if pin.load_hull == 1u || pin.a >= spar_count {
        if spar == spar_count {
            load = rigid_force_at_3d(pin_place(pin, true), force);
        }
        return load;
    }
    if pin.a == spar {
        let arm = quat_rotate(bodies[spar].now.pose.orientation, pin.a_point);
        load = rigid_force_at_3d(arm, (1.0 - pin.share) * force);
    }
    if pin.b == spar {
        let arm = quat_rotate(bodies[spar].now.pose.orientation, pin.b_point);
        load = rigid_load_add_3d(load, rigid_force_at_3d(arm, pin.share * force));
    }
    if pin.b >= spar_count && spar == spar_count {
        load = rigid_load_add_3d(load, rigid_force_at_3d(mounted(pin.b, pin.b_point, true), pin.share * force));
    }
    return load;
}

// Returns the load of all sails and flags on a spar or on the hull.
fn sail_load(spar: u32) -> RigidLoad_3d {
    var load = RigidLoad_3d();
    for (var i = 0u; i < arrayLength(&pins); i++) {
        // While a sail is partly taken in, its corners hang between two places.
        let pin = pins[i];
        let hoisted = hoisted_at(pin.sheet, true);
        load = rigid_load_add_3d(load, pin_load(pin, hoisted * pulls[i].xyz, spar));
        if hoisted < 1.0 {
            load = rigid_load_add_3d(load, pin_load(pins[pin.gathers_to], (1.0 - hoisted) * pulls[i].xyz, spar));
        }
    }
    return load;
}

// Dispatch one workgroup of at least 27 invocations. The last of them handles the hull.
@compute @workgroup_size(WORKGROUP_SIZE)
fn move_rig(ctx: WorkgroupContext) {
    let steps = clamp(u32(ceil(scene.dt * steps_per_second / f32(exchanges))), 1u, 8u);
    let dt = scene.dt / f32(exchanges * steps);
    let frame = on_board();
    let is_spar = ctx.index < spar_count;

    let rigging = rigging_begin(spar_count, ctx);
    var pull = RigidLoad_3d();
    if ctx.index <= spar_count {
        pull = sail_load(ctx.index);
    }
    if is_spar {
        pull = rigid_load_add_3d(pull, bodies[ctx.index].press);
        rigging_store(rigging, ctx.index, bodies[ctx.index].now, bodies[ctx.index].mass);
    }

    var load = RigidLoad_3d();
    for (var step = 0u; step < steps; step++) {
        workgroupBarrier();
        if is_spar {
            rigging_move(rigging, ctx.index, pull, frame, RiggingDamping(0.5, 1.0), dt);
        }
        workgroupBarrier();

        for (var i = 0u; i < arrayLength(&passes); i++) {
            let now = passes[i];
            for (var item = ctx.index; item < now.tether_count; item += WORKGROUP_SIZE) {
                let taut = rigging_relax_tether(rigging, tethers[now.first_tether + item], dt);
                load = rigid_load_add_3d(load, taut.frame_load);
            }

            // The crew holds each yard at its angle with two ropes.
            for (var item = ctx.index; item < now.joint_count; item += WORKGROUP_SIZE) {
                var joint = joints[now.first_joint + item];
                joint.settings.lowest_twist = ship.angles[joint.b];
                joint.settings.highest_twist = ship.angles[joint.b];
                if bodies[joint.b].broken == 1u {
                    joint.settings.bend_limit = broken_bend;
                }
                load = rigid_load_add_3d(load, rigging_relax_joint(rigging, joint, dt).frame_load);
            }
            workgroupBarrier();
        }
    }

    // The hull's mass includes the spars, so she only feels what they do beyond moving along.
    var share = RigidLoad_3d(load.force / f32(steps), load.torque / f32(steps));
    if ctx.index == spar_count {
        share = rigid_load_add_3d(share, pull);
    }
    if is_spar {
        let along = moving_frame_rigid_load_3d(rigging_load(rigging, ctx.index), bodies[ctx.index].mass, frame);
        share = rigid_load_add_3d(share, RigidLoad_3d(-along.force, -along.torque));
    }
    let total = rigging_total_load(share, ctx);

    // Let every invocation finish reading the old poses before any of them changes.
    storageBarrier();
    if rigging_ok(rigging) && scratch_max_missing(ctx) == 0u {
        if is_spar {
            bodies[ctx.index].before = bodies[ctx.index].now;
            bodies[ctx.index].now = rigging_load(rigging, ctx.index);
            break_mast(rigging, ctx.index);
        }
        if ctx.index == 0u {
            let part = scene.dt / f32(exchanges);
            ship.rig_load = rigid_load_add_3d(ship.rig_load, RigidLoad_3d(part * total.force, part * total.torque));
            ship.exchange++;
        }
    }
    rigging_end(rigging, ctx);
    scratch_report_exhaustion(&missing, ctx);
}
