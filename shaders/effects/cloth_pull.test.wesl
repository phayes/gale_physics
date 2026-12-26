// Check the force on each support. Set the scratch size explicitly in every test so
// even small workgroups have enough memory for the intended case.

import gale_physics::dynamics::particle::ParticleState_3d;
import gale_physics::effects::cloth::{
    ClothMaterial,
    ClothOptions,
    cloth_advance,
    cloth_begin,
    cloth_begin_with,
    cloth_end,
    cloth_finish,
    cloth_load,
    cloth_move_pin,
    cloth_ok,
    cloth_predict,
    cloth_pull,
    cloth_pull_ok,
    cloth_rectangle,
    cloth_relax_xpbd,
    cloth_restart_pull,
    cloth_share_pins,
    cloth_solved,
    cloth_store
};
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;
import workgroup::arena::allocation_ok;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{
    SCRATCH_SIZE,
    scratch,
    scratch_acquire,
    scratch_max_missing,
    scratch_release
};

fn level(point: u32) -> vec3f {
    return vec3f(0.1 * f32(point % 4u), 0.0, 0.1 * f32(point / 4u));
}

// Pin one end (`held`) of a two-point strip and let the other move freely for 0.5 seconds.
// Each point has mass 1. The link has rest length 2 and stretch compliance 1.
//
// Wind and gravity alone would give the pin velocity (0, -4.9, 0). The support moves it
// by (0.25, 0, 0), giving it velocity (0.5, 0, 0). The pin's own cloth therefore exerts
// a force of mass × ((0, -4.9, 0) - (0.5, 0, 0)) / 0.5 = (-1, -9.8, 0) on the support.
//
// The predicted free point is 3 from the new pin position, stretching the link by 1.
// The XPBD multiplier has magnitude 1 / (1 + compliance / dt²) = 1 / 5. The link pulls
// the pin towards the free point along `side` × z with force 0.2 / dt² = 0.8.
// The free point moves back by 0.2, leaving a separation of 2.8.
fn one_step_pull(held: u32, side: f32, ctx: WorkgroupContext) -> vec3<bool> {
    let cloth = cloth_begin_with(2u, 1u, cloth_rectangle(vec2f(2.0, 0.25)), ClothOptions(1u, false), ctx);
    let material = ClothMaterial(2.0, 1.0, 0.0, 0.0, 0.0);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(0.0), vec3f(0.0)), p == held);
    }
    cloth_share_pins(cloth, ctx);
    let before = cloth_pull(cloth, material, held);
    workgroupBarrier();
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, select(vec3f(0.5, 0.0, 6.0 * side), vec3f(0.0, -4.9, 0.0), p == held), 0.5);
        cloth_move_pin(cloth, p, vec3f(0.25, 0.0, 0.0), 0.5);
    }
    cloth_relax_xpbd(cloth, material, 0.5, ctx);
    let pull = cloth_pull(cloth, material, held);
    let free = cloth_pull(cloth, material, 1u - held);
    let solved = cloth_solved(cloth, 1u - held);
    cloth_end(cloth, ctx);
    return vec3(
        all(before == vec3f(0.0)) && all(free == vec3f(0.0)),
        approx_eq_abs_vec3f(pull, vec3f(-1.0, -9.8, 0.8 * side), 2e-6),
        approx_eq_abs_vec3f(solved, vec3f(0.25, 0.0, 2.8 * side), 1e-6),
    );
}

// Reserve 12 words for the points, 1 for pin flags and 1 + 3 + 1 for the pin count,
// force record and elapsed time.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 18u)
fn test_cloth_pull_of_one_link(ctx: WorkgroupContext) -> vec3<bool> {
    return one_step_pull(0u, 1.0, ctx);
}

// Switch the pinned end and reverse the free point's motion to reverse the link force.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 18u)
fn test_cloth_pull_of_one_link_from_its_far_end(ctx: WorkgroupContext) -> vec3<bool> {
    return one_step_pull(1u, -1.0, ctx);
}

// Pin all points to exclude link forces. Each has mass 24 / (6 × 4) = 1, so stopping
// its predicted motion transfers an impulse equal to its predicted velocity.
// Wind and gravity give point `p` velocities (p, 1, 0) and (0, p, 2) in steps lasting
// 0.5 and 0.25 seconds. Divide the sum of the impulses by the total time to get the
// average force (p, 1 + p, 2) / 0.75. After restarting the average, only the next
// 0.25 seconds count. A velocity of (0, 0, p) then gives a force of (0, 0, 4 p).
//
// The 35 pin flags span two words. Ignoring the first word's pins would give pin 34
// the wrong record. Allow 212 words for the sheet plus 2 + 105 + 1 for recording.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 320u)
fn test_cloth_pull_averages_over_time(ctx: WorkgroupContext) -> vec3<bool> {
    var cloth = cloth_begin_with(7u, 5u, cloth_rectangle(vec2f(1.0)), ClothOptions(35u, false), ctx);
    let material = ClothMaterial(24.0, 0.0, 0.0, 0.0, 0.0);
    for (var p = ctx.index; p < 35u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(f32(p)), vec3f(0.0)), true);
    }
    cloth_share_pins(cloth, ctx);
    let ready = cloth_pull_ok(cloth);

    var both = true;
    var last = true;
    for (var step = 0u; step < 3u; step++) {
        let dt = select(0.25, 0.5, step == 0u);
        for (var p = ctx.index; p < 35u; p += WORKGROUP_SIZE) {
            let changes = array<vec3f, 3>(vec3f(f32(p), 1.0, 0.0), vec3f(0.0, f32(p), 2.0), vec3f(0.0, 0.0, f32(p)));
            cloth_predict(cloth, p, changes[step], dt);
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        for (var p = ctx.index; p < 35u; p += WORKGROUP_SIZE) {
            cloth_finish(cloth, p, ParticleState_3d(cloth_solved(cloth, p), vec3f(0.0)));
        }
        cloth = cloth_advance(cloth);

        for (var p = 0u; p < 35u; p++) {
            let pull = cloth_pull(cloth, material, p);
            both &= step != 1u || approx_eq_abs_vec3f(pull, vec3f(f32(p), 1.0 + f32(p), 2.0) / 0.75, 2e-5);
            last &= step != 2u || approx_eq_abs_vec3f(pull, vec3f(0.0, 0.0, 4.0 * f32(p)), 4e-5);
        }
        workgroupBarrier();
        if step == 1u {
            cloth_restart_pull(cloth, ctx);
        }
    }
    cloth_end(cloth, ctx);
    return vec3(ready, both, last);
}

// Pin all 9 points but reserve only 2 records. The sheet takes 55 words plus 1 + 6 + 1
// for recording. Guard it with 3 words before and 2 after, filling all 68 words.
// Only the first two pins should report a force. Each has mass 100 × 0.1 × 0.1 = 1,
// so stopping a velocity of 1 over 0.1 seconds gives a force of 10. Later points must
// return zero and leave the surrounding words intact.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 68u)
fn test_cloth_pull_without_enough_room(ctx: WorkgroupContext) -> vec4<bool> {
    let before = scratch_acquire(3u, ctx);
    var cloth = cloth_begin_with(3u, 3u, cloth_rectangle(vec2f(0.2)), ClothOptions(2u, false), ctx);
    let after = scratch_acquire(2u, ctx);
    let created = allocation_ok(before) && cloth_ok(cloth) && allocation_ok(after);
    if created && ctx.index == 0u {
        for (var i = 0u; i < 3u; i++) {
            scratch[before.first + i] = 11u + i;
        }
        scratch[after.first] = 14u;
        scratch[after.first + 1u] = 15u;
    }

    let material = ClothMaterial(100.0, 0.0, 0.0, 0.0, 0.0);
    for (var p = ctx.index; p < 32u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(0.1 * f32(p)), vec3f(0.0)), true);
    }
    cloth_share_pins(cloth, ctx);
    let short = !cloth_pull_ok(cloth);
    for (var p = ctx.index; p < 32u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, vec3f(0.0, 0.0, 1.0), 0.1);
    }
    cloth_relax_xpbd(cloth, material, 0.1, ctx);
    var pulls = true;
    for (var p = 0u; p < 32u; p++) {
        let expected = select(vec3f(0.0), vec3f(0.0, 0.0, 10.0), p < 2u);
        pulls &= approx_eq_abs_vec3f(cloth_pull(cloth, material, p), expected, 1e-5);
    }

    var guarded = false;
    if created {
        guarded = scratch[before.first] == 11u && scratch[before.first + 1u] == 12u && scratch[before.first + 2u] == 13u
            && scratch[after.first] == 14u && scratch[after.first + 1u] == 15u;
    }
    _ = scratch_release(after, ctx);
    cloth_end(cloth, ctx);
    _ = scratch_release(before, ctx);
    return vec4(created, short, pulls, guarded);
}

// With recording, 55 + 8 words exceed the available 60 by 3. Without recording,
// `cloth_begin` fits and every pull should be zero.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 60u)
fn test_cloth_pull_needs_memory(ctx: WorkgroupContext) -> vec3<bool> {
    let cut = cloth_rectangle(vec2f(0.2));
    let cloth = cloth_begin_with(3u, 3u, cut, ClothOptions(2u, false), ctx);
    let failed = !cloth_ok(cloth) && !cloth_pull_ok(cloth);
    let missing = scratch_max_missing(ctx);
    cloth_end(cloth, ctx);

    let plain = cloth_begin(3u, 3u, cut, ctx);
    for (var p = ctx.index; p < 9u; p += WORKGROUP_SIZE) {
        cloth_store(plain, p, ParticleState_3d(vec3f(0.0), vec3f(0.0)), true);
    }
    cloth_share_pins(plain, ctx);
    for (var p = ctx.index; p < 9u; p += WORKGROUP_SIZE) {
        cloth_predict(plain, p, vec3f(1.0), 0.1);
    }
    let material = ClothMaterial(100.0, 0.0, 0.0, 0.0, 0.0);
    cloth_relax_xpbd(plain, material, 0.1, ctx);
    let silent = cloth_ok(plain) && !cloth_pull_ok(plain) && all(cloth_pull(plain, material, 0u) == vec3f(0.0));
    cloth_end(plain, ctx);
    return vec3(failed, missing == 3u, silent);
}

// Fill scratch memory with floating-point ones. Reusing it must start both the pull
// and elapsed time at zero. Check for zero force before the first step and a force of
// 10 afterwards. Each of the 9 pins stops cloth of mass 1 moving at velocity 1 over
// 0.1 seconds, giving 1 × 1 / 0.1 = 10.
//
// Even the largest `max_pins` reserves at most one record per point, so the sheet
// fits in 55 + 1 + 27 + 1 = 84 words.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 84u)
fn test_cloth_pull_starts_from_zero(ctx: WorkgroupContext) -> vec3<bool> {
    let used = scratch_acquire(84u, ctx);
    for (var word = ctx.index; word < used.length; word += WORKGROUP_SIZE) {
        scratch[used.first + word] = bitcast<u32>(1.0);
    }
    _ = scratch_release(used, ctx);

    let material = ClothMaterial(100.0, 0.0, 0.0, 0.0, 0.0);
    let cloth = cloth_begin_with(3u, 3u, cloth_rectangle(vec2f(0.2)), ClothOptions(0xffffffffu, false), ctx);
    for (var p = ctx.index; p < 9u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(0.0), vec3f(0.0)), true);
    }
    cloth_share_pins(cloth, ctx);
    let ready = cloth_ok(cloth) && cloth_pull_ok(cloth);
    var before = true;
    for (var p = 0u; p < 9u; p++) {
        before &= all(cloth_pull(cloth, material, p) == vec3f(0.0));
    }
    workgroupBarrier();

    for (var p = ctx.index; p < 9u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, vec3f(0.0, 0.0, 1.0), 0.1);
    }
    cloth_relax_xpbd(cloth, material, 0.1, ctx);
    var after = true;
    for (var p = 0u; p < 9u; p++) {
        after &= approx_eq_abs_vec3f(cloth_pull(cloth, material, p), vec3f(0.0, 0.0, 10.0), 1e-5);
    }
    cloth_end(cloth, ctx);
    return vec3(ready, before, after);
}

// Reserve all scratch memory to force creation to fail. Calls on the failed sheet
// must leave every reserved word unchanged.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 60u)
fn test_cloth_pull_failed_sheet_writes_nothing(ctx: WorkgroupContext) -> vec2<bool> {
    let taken = scratch_acquire(60u, ctx);
    for (var word = ctx.index; word < taken.length; word += WORKGROUP_SIZE) {
        scratch[taken.first + word] = 7u;
    }
    let material = ClothMaterial(100.0, 0.0, 0.0, 0.0, 0.0);
    var cloth = cloth_begin_with(3u, 3u, cloth_rectangle(vec2f(0.2)), ClothOptions(9u, false), ctx);
    let failed = !cloth_ok(cloth) && !cloth_pull_ok(cloth);
    let state = ParticleState_3d(vec3f(1.0), vec3f(1.0));
    cloth_store(cloth, ctx.index, state, true);
    cloth_share_pins(cloth, ctx);
    cloth_predict(cloth, ctx.index, vec3f(1.0), 0.1);
    cloth_move_pin(cloth, ctx.index, vec3f(1.0), 0.1);
    cloth_relax_xpbd(cloth, material, 0.1, ctx);
    cloth_finish(cloth, ctx.index, state);
    cloth = cloth_advance(cloth);
    cloth_restart_pull(cloth, ctx);
    let silent = all(cloth_pull(cloth, material, 0u) == vec3f(0.0));

    var untouched = taken.length == 60u;
    for (var word = 0u; word < taken.length; word++) {
        untouched &= scratch[taken.first + word] == 7u;
    }
    cloth_end(cloth, ctx);
    _ = scratch_release(taken, ctx);
    return vec2(failed && silent, untouched);
}

// Hang three points from pins at (0, 0) and (0.7, -0.1). The two links of length 0.5
// meet at a right angle when the middle point settles at (0.3, -0.4). Each point has
// mass 1 per unit area × 0.5 × 2 = 1 and weight W = 9.8 × 1.
//
// Resolve the middle point's weight along the links. The first carries 0.8 W along
// (0.6, -0.8). The second carries 0.6 W and runs from the middle to the second pin
// along (0.8, 0.6), so it pulls that pin in the opposite direction. Adding each pin's
// own weight gives W × (0.48, -1.64) and W × (-0.48, -1.36). Together the supports
// carry the weight of all three points.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 27u)
fn test_cloth_pull_of_unequal_pins(ctx: WorkgroupContext) -> vec4<bool> {
    let dt = 1.0 / 480.0;
    let material = ClothMaterial(1.0, 0.0, 0.0, 0.0, 0.0);
    let places = array<vec3f, 3>(vec3f(0.0), vec3f(0.35, 0.1, 0.05), vec3f(0.7, -0.1, 0.0));
    var cloth = cloth_begin_with(3u, 1u, cloth_rectangle(vec2f(1.0, 2.0)), ClothOptions(2u, false), ctx);
    for (var p = ctx.index; p < 3u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(places[p], vec3f(0.0)), p != 1u);
    }
    cloth_share_pins(cloth, ctx);
    for (var i = 0u; i < 1440u; i++) {
        if i == 1200u {
            cloth_restart_pull(cloth, ctx);
        }
        for (var p = ctx.index; p < 3u; p += WORKGROUP_SIZE) {
            let state = cloth_load(cloth, p);
            cloth_predict(cloth, p, state.velocity * exp(-10.0 * dt) + vec3f(0.0, -9.8, 0.0) * dt, dt);
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        for (var p = ctx.index; p < 3u; p += WORKGROUP_SIZE) {
            let solved = cloth_solved(cloth, p);
            cloth_finish(cloth, p, ParticleState_3d(solved, (solved - cloth_load(cloth, p).position) / dt));
        }
        cloth = cloth_advance(cloth);
    }
    let middle = cloth_load(cloth, 1u).position;
    let first = cloth_pull(cloth, material, 0u) / 9.8;
    let second = cloth_pull(cloth, material, 2u) / 9.8;
    cloth_end(cloth, ctx);
    return vec4(
        approx_eq_abs_vec3f(middle, vec3f(0.3, -0.4, 0.0), 1e-3),
        approx_eq_abs_vec3f(first, vec3f(0.48, -1.64, 0.0), 4e-3),
        approx_eq_abs_vec3f(second, vec3f(-0.48, -1.36, 0.0), 4e-3),
        approx_eq_abs_vec3f(first + second, vec3f(0.0, -3.0, 0.0), 1e-3),
    );
}

struct Dragged {
    // Combined force on the pins across the first row.
    total: vec3f,
    // Force on the second pin in the first row.
    second: vec3f,
    // Velocity at the start of the last row when the simulation ends.
    velocity: vec3f,
}

// Suspend a sheet of 4 columns and 6 rows from its first row. Starting from rest,
// accelerate the pins upwards at `lift` while gravity accelerates the cloth downwards
// at `weight`. Match the air velocity to the previous step's pin velocity so drag
// damps oscillations and vanishes once the sheet follows the pins.
// To limit rounding, start the pins 4 × `lift` below the origin and finish the same
// distance above it. Average the force over the last quarter of the 4 seconds.
fn drag_sheet(lift: f32, weight: f32, ctx: WorkgroupContext) -> Dragged {
    let dt = 1.0 / 240.0;
    let material = ClothMaterial(1.0, 1e-4, 1e3, 1e3, 0.0);
    var cloth = cloth_begin_with(4u, 6u, cloth_rectangle(vec2f(0.3, 0.5)), ClothOptions(4u, false), ctx);
    for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
        let start = vec3f(0.1 * f32(p % 4u), -4.0 * lift - 0.1 * f32(p / 4u), 0.0);
        cloth_store(cloth, p, ParticleState_3d(start, vec3f(0.0)), p < 4u);
    }
    cloth_share_pins(cloth, ctx);
    for (var i = 0u; i < 960u; i++) {
        if i == 720u {
            cloth_restart_pull(cloth, ctx);
        }
        let time = f32(i + 1u) * dt;
        let air = vec3f(0.0, lift * (time - 1.5 * dt), 0.0);
        for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
            let state = cloth_load(cloth, p);
            let slowed = air + (state.velocity - air) * exp(-5.0 * dt);
            cloth_predict(cloth, p, slowed + vec3f(0.0, -weight * dt, 0.0), dt);
            let height = lift * (0.5 * time * time - 4.0);
            cloth_move_pin(cloth, p, vec3f(0.1 * f32(p % 4u), height, 0.0), dt);
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
            let solved = cloth_solved(cloth, p);
            cloth_finish(cloth, p, ParticleState_3d(solved, (solved - cloth_load(cloth, p).position) / dt));
        }
        cloth = cloth_advance(cloth);
    }
    var result = Dragged(vec3f(0.0), cloth_pull(cloth, material, 1u), cloth_load(cloth, 20u).velocity);
    for (var p = 0u; p < 4u; p++) {
        result.total += cloth_pull(cloth, material, p);
    }
    cloth_end(cloth, ctx);
    return result;
}

// The 24 points have a combined weight of 24 × 0.01 × 9.8 = 2.352. Each of the four
// pins supports one column of 6 points, giving a downward force of 2.352 / 4 = 0.588.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 159u)
fn test_cloth_pull_of_a_hanging_sheet(ctx: WorkgroupContext) -> vec3<bool> {
    let sheet = drag_sheet(0.0, 9.8, ctx);
    return vec3(
        approx_eq_abs_vec3f(sheet.total, vec3f(0.0, -2.352, 0.0), 2e-3),
        approx_eq_abs_vec3f(sheet.second, vec3f(0.0, -0.588, 0.0), 1e-3),
        length(sheet.velocity) < 1e-3,
    );
}

// An upward acceleration of 1 increases the downward pull to 0.24 × (9.8 + 1) = 2.592,
// or 0.648 per pin. Omitting the pinned row would lose a sixth of the total. The
// average velocity over the last step equals the velocity halfway through that step,
// 4 - 0.5 / 240 = 3.9979.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 159u)
fn test_cloth_pull_of_a_sheet_that_speeds_up(ctx: WorkgroupContext) -> vec3<bool> {
    let sheet = drag_sheet(1.0, 9.8, ctx);
    return vec3(
        approx_eq_abs_vec3f(sheet.total, vec3f(0.0, -2.592, 0.0), 2e-3),
        approx_eq_abs_vec3f(sheet.second, vec3f(0.0, -0.648, 0.0), 1e-3),
        approx_eq_abs_vec3f(sheet.velocity, vec3f(0.0, 3.9979, 0.0), 1e-3),
    );
}

// With no wind or gravity, the flat sheet and pins drift together at constant velocity.
// The pull should be zero. If the solver treated the pins as initially at rest, it
// would count a change of 2 in x velocity for mass 0.01 at each pin. Over 4 steps
// of 1 / 64 seconds, that would give a spurious force of 0.01 × 2 × 64 / 4 = 0.32.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 159u)
fn test_cloth_pull_of_a_drifting_sheet(ctx: WorkgroupContext) -> vec2<bool> {
    let dt = 1.0 / 64.0;
    let material = ClothMaterial(1.0, 0.0, 0.0, 0.0, 0.0);
    let drift = vec3f(2.0, 0.5, -1.0);
    var cloth = cloth_begin_with(4u, 6u, cloth_rectangle(vec2f(0.3, 0.5)), ClothOptions(4u, false), ctx);
    for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(level(p), drift), p < 4u);
    }
    cloth_share_pins(cloth, ctx);
    for (var i = 0u; i < 4u; i++) {
        for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
            let state = cloth_load(cloth, p);
            cloth_predict(cloth, p, state.velocity, dt);
            cloth_move_pin(cloth, p, state.position + drift * dt, dt);
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
            let solved = cloth_solved(cloth, p);
            cloth_finish(cloth, p, ParticleState_3d(solved, (solved - cloth_load(cloth, p).position) / dt));
        }
        cloth = cloth_advance(cloth);
    }
    var calm = true;
    for (var p = 0u; p < 4u; p++) {
        calm &= length(cloth_pull(cloth, material, p)) < 2e-3;
    }
    let moved = approx_eq_abs_vec3f(cloth_load(cloth, 23u).position, level(23u) + 0.0625 * drift, 1e-5);
    let ready = cloth_pull_ok(cloth);
    cloth_end(cloth, ctx);
    return vec2(calm && ready, moved);
}
