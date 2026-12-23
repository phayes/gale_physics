//! Move the masts and the poles that carry the sails. Let joints and ropes break under load.

public import workgroup::context::WORKGROUP_SIZE;
import gale_physics::constraints::joint::joint_angles_3d;
import gale_physics::dynamics::moving_frame::moving_frame_rigid_load_3d;
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_load_add_3d,
    rigid_point_position_3d
};
import gale_physics::effects::floating::{FloatingPart, FloatingWater, floating_part_load};
import gale_physics::effects::rigging::{
    Rigging,
    RiggingContact,
    RiggingDamping,
    RiggingJoint,
    rigging_begin,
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
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_mul, quat_rotate};
import package::ship_hull::{hull_surface, rail_crossing, rail_surface};
import package::ship_state::{
    Pin,
    bodies,
    exchanges,
    hoisted_at,
    hull_body,
    joints,
    limp,
    missing,
    mounted,
    on_board,
    pass_count,
    passes,
    pin_place,
    pins,
    pulls,
    scene,
    sea_density,
    ship,
    spar_count,
    tethers,
    torn,
    whole
};
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{scratch_max_missing, scratch_report_exhaustion};

const steps_per_second = 480.0;

// Maximum bend of a damaged but still connected joint, in radians.
const limp_bend = 2.2;

// Time in seconds used to smooth out brief spikes in force and torque.
const strain_seconds = 0.05;

// Fractional increase in length that breaks a rope.
const breaking_stretch = 0.05;

// Wood-on-wood friction coefficient and maximum correction in metres per step for existing
// overlap with the deck.
const friction = 0.4;
const max_correction = 0.005;

// A joint first loses stiffness, then tears free under excessive force. `held` gives its
// average force and torque over the steps in this exchange.
fn break_joint(rigging: Rigging, joint: RiggingJoint, held: RigidLoad_3d, seconds: f32) {
    let spar = joint.b;
    let sizes = vec2f(length(held.force), length(held.torque));
    let strain = mix(bodies[spar].strain, sizes, 1.0 - exp(-seconds / strain_seconds));
    bodies[spar].strain = strain;
    if bodies[spar].broken == whole {
        var load = strain.y;
        if bodies[spar].kind == 5u {
            let below = rigging_load(rigging, joint.a).pose.orientation;
            load = length(joint_angles_3d(below, rigging_load(rigging, spar).pose.orientation, joint.settings).bend);
        }
        if load > bodies[spar].snap {
            bodies[spar].broken = limp;
        }
    } else if strain.x > bodies[spar].tear {
        bodies[spar].broken = torn;
    }
}

// Return the most severe damage along the path from the spar to the hull.
fn hold_on(spar: u32) -> u32 {
    var worst = whole;
    var body = spar;
    for (var i = 0; i < 4 && body < spar_count; i++) {
        worst = max(worst, bodies[body].broken);
        body = bodies[body].below;
    }
    return worst;
}

// Returns the share of a spar's fastenings that still hold their sail.
fn sails_left(spar: u32) -> f32 {
    var all_pins = 0.0;
    var holding = 0.0;
    for (var i = 0u; i < arrayLength(&pins); i++) {
        if pins[i].a == spar || pins[i].b == spar {
            all_pins += 1.0;
            holding += pulls[i].w;
        }
    }
    return holding / max(all_pins, 1.0);
}

// Return the water's force and torque about the spar's centre in ship coordinates. Treat the
// sea as flat here.
fn sea_load(spar: u32, state: RigidState_3d) -> RigidLoad_3d {
    let hull = ship.now;
    let turn = hull.pose.orientation;
    let offset = quat_rotate(turn, state.pose.position);
    let in_sea = RigidState_3d(
        RigidPose_3d(hull.pose.position + offset, quat_mul(turn, state.pose.orientation)),
        hull.velocity + cross(hull.spin, offset) + quat_rotate(turn, state.velocity),
        hull.spin + quat_rotate(turn, state.spin),
    );

    // Float the round spar as a square beam of equal cross-sectional area.
    let start = bodies[spar].start;
    let end = bodies[spar].end;
    let size = max(abs(end - start), vec3f(1.77 * bodies[spar].radius));
    let part = FloatingPart(0.5 * (start + end), size, vec3f(1.0), vec3f(0.5));
    let load = floating_part_load(in_sea, part, FloatingWater(0.0, vec3f(0.0)), sea_density, 9.81);
    let back = quat_conjugate(turn);
    return RigidLoad_3d(quat_rotate(back, load.force), quat_rotate(back, load.torque));
}

// Let a loose spar land on the deck and on the rails. Returns its load on the hull.
fn land(rigging: Rigging, spar: u32, dt: f32) -> RigidLoad_3d {
    let body = bodies[spar];
    var load = RigidLoad_3d();

    // Skip the foot of a mast while it stands inside another mast. The lowest masts start deep
    // inside the hull, so always skip theirs.
    let is_inside = body.kind == 5u && (body.broken != torn || body.below == hull_body);
    for (var i = select(0u, 1u, is_inside); i < 3u; i++) {
        let point = mix(body.start, body.end, 0.5 * f32(i));
        let place = rigid_point_position_3d(rigging_load(rigging, spar).pose, point);
        let contact = RiggingContact(point, spar, body.radius, friction, max_correction);
        load = rigid_load_add_3d(load, rigging_relax_contact(rigging, contact, hull_surface(place), dt));
    }
    for (var side = -1.0; side < 2.0; side += 2.0) {
        let pose = rigging_load(rigging, spar).pose;
        let start = rigid_point_position_3d(pose, body.start);
        let end = rigid_point_position_3d(pose, body.end);
        let share = rail_crossing(start, end, side);
        if share >= 0.0 {
            let contact = RiggingContact(mix(body.start, body.end, share), spar, body.radius, friction, max_correction);
            load = rigid_load_add_3d(load, rigging_relax_contact(rigging, contact, rail_surface(mix(start, end, share)), dt));
        }
    }
    return load;
}

// Return the force from one sail attachment and its torque about the receiving body's centre.
// Use `spar_count` for the hull.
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
        // As a sail folds, its corners move between their fully raised and gathered positions.
        let pin = pins[i];
        let hoisted = hoisted_at(pin.sheet, true);
        load = rigid_load_add_3d(load, pin_load(pin, hoisted * pulls[i].xyz, spar));
        if hoisted < 1.0 {
            load = rigid_load_add_3d(load, pin_load(pins[pin.gathers_to], (1.0 - hoisted) * pulls[i].xyz, spar));
        }
    }
    return load;
}

// Dispatch one workgroup with at least 64 invocations. Each handles at most one spar and, per
// pass, one rope and one joint. Invocation `spar_count` handles the hull.
@compute @workgroup_size(WORKGROUP_SIZE)
fn move_rig(ctx: WorkgroupContext) {
    let steps = clamp(u32(ceil(scene.dt * steps_per_second / f32(exchanges))), 1u, 8u);
    let dt = scene.dt / f32(exchanges * steps);
    let frame = on_board();
    let is_spar = ctx.index < spar_count;

    let rigging = rigging_begin(spar_count, ctx);
    var pull = RigidLoad_3d();
    var state = whole;
    var damping = RiggingDamping(0.5, 1.0);
    if ctx.index <= spar_count {
        pull = sail_load(ctx.index);
    }
    if is_spar {
        pull = rigid_load_add_3d(pull, bodies[ctx.index].press);
        state = hold_on(ctx.index);
        var mass = bodies[ctx.index].mass;
        if state != whole {
            // Sail forces arrive one exchange late. Include the sail's mass to keep a light
            // spar from shaking, then subtract its weight because the sail already pulls down
            // on the spar.
            let canvas = bodies[ctx.index].canvas * sails_left(ctx.index);
            pull.force -= canvas / mass.inverse_mass * frame.gravity;
            mass = RigidBody_3d(mass.inverse_inertia / (1.0 + canvas), mass.inverse_mass / (1.0 + canvas));

            // Ignore torque around a loose spar's length. The sail would wrap around it.
            let length_axis = normalize(bodies[ctx.index].end - bodies[ctx.index].start);
            let along = quat_rotate(bodies[ctx.index].now.pose.orientation, length_axis);
            pull.torque -= dot(pull.torque, along) * along;
        }
        if state == torn {
            // Stop damping the detached spar's motion relative to the ship.
            damping.velocity = 0.0;
        }
        rigging_store(rigging, ctx.index, bodies[ctx.index].now, mass);
    }

    var load = RigidLoad_3d();
    var tensions = array<f32, pass_count>();
    var held = array<RigidLoad_3d, pass_count>();
    for (var step = 0u; step < steps; step++) {
        workgroupBarrier();
        if is_spar {
            var push = pull;
            if state != whole {
                push = rigid_load_add_3d(push, sea_load(ctx.index, rigging_load(rigging, ctx.index)));
            }
            rigging_move(rigging, ctx.index, push, frame, damping, dt);
        }
        workgroupBarrier();

        for (var i = 0u; i < pass_count; i++) {
            let now = passes[i];
            let rope = now.first_tether + ctx.index;
            if ctx.index < now.tether_count && ship.parted[rope] == 0u {
                let taut = rigging_relax_tether(rigging, tethers[rope], dt);
                load = rigid_load_add_3d(load, taut.frame_load);
                tensions[i] += taut.tension / f32(steps);
            }

            // The crew holds each yard at its angle with two ropes.
            var joint = joints[min(now.first_joint + ctx.index, arrayLength(&joints) - 1u)];
            if ctx.index < now.joint_count && bodies[joint.b].broken != torn {
                joint.settings.lowest_twist = ship.angles[joint.b];
                joint.settings.highest_twist = ship.angles[joint.b];
                if bodies[joint.b].broken == limp {
                    joint.settings.bend_limit = limp_bend;
                    joint.settings.lowest_twist = -4.0;
                    joint.settings.highest_twist = 4.0;
                }
                let hold = rigging_relax_joint(rigging, joint, dt);
                load = rigid_load_add_3d(load, hold.frame_load);
                held[i] = rigid_load_add_3d(held[i], RigidLoad_3d(hold.force / f32(steps), hold.torque / f32(steps)));
            }
            workgroupBarrier();
        }
        if state != whole {
            load = rigid_load_add_3d(load, land(rigging, ctx.index, dt));
        }
    }
    workgroupBarrier();

    // The hull mass already includes each spar in its original position. Subtract that load so
    // a fallen spar weighs on the hull only where it still touches or pulls on it.
    var share = RigidLoad_3d(load.force / f32(steps), load.torque / f32(steps));
    if ctx.index == spar_count {
        share = rigid_load_add_3d(share, pull);
    }
    if is_spar {
        var built = rigging_load(rigging, ctx.index);
        built.pose.position = bodies[ctx.index].home;
        let along = moving_frame_rigid_load_3d(built, bodies[ctx.index].mass, frame);
        share = rigid_load_add_3d(share, RigidLoad_3d(-along.force, -along.torque));
    }
    let total = rigging_total_load(share, ctx);

    // Finish reading the old poses across the workgroup before updating them.
    storageBarrier();
    if rigging_ok(rigging) && scratch_max_missing(ctx) == 0u {
        if is_spar {
            bodies[ctx.index].before = bodies[ctx.index].now;
            bodies[ctx.index].now = rigging_load(rigging, ctx.index);
        }

        // Check for joint and rope failures.
        for (var i = 0u; i < pass_count; i++) {
            let now = passes[i];
            if ctx.index < now.joint_count {
                break_joint(rigging, joints[now.first_joint + ctx.index], held[i], dt * f32(steps));
            }
            let rope = now.first_tether + ctx.index;
            if ctx.index < now.tether_count && tensions[i] * tethers[rope].compliance > breaking_stretch * tethers[rope].rest_length {
                ship.parted[rope] = 1u;
            }
        }

        // Clear the pull from torn attachments after applying it one last time.
        for (var i = ctx.index; i < arrayLength(&pins); i += WORKGROUP_SIZE) {
            pulls[i] *= pulls[i].w;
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
