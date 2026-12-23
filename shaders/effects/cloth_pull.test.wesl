// Check the force that a sheet reports on its pinned points. Every test sets the scratch
// size, because the default is too small for small workgroups.

import gale_physics::dynamics::particle::ParticleState_3d;
import gale_physics::effects::cloth::{
    ClothMaterial,
    cloth_advance,
    cloth_begin,
    cloth_begin_with_pull,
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

// Check the pull after one step in closed form. The strip has two points of mass 1 each, a
// rest length of 2 and a stretch compliance of 1. Hold point `held` and leave the other
// free. The step takes 0.5 seconds.
//
// The wind and weight would give the pinned point the velocity (0, -4.9, 0). Its holder moves
// it by (0.25, 0, 0) instead, at a velocity of (0.5, 0, 0). So its own cloth pushes the
// holder with mass × ((0, -4.9, 0) - (0.5, 0, 0)) / 0.5 = (-1, -9.8, 0).
//
// The free point goes 3 from the new place of the pin, which stretches the link by 1. The
// XPBD multiplier is 1 / (1 + compliance / dt²) = 1 / 5. The link pulls with 0.2 / dt² =
// 0.8 towards the free point, which lies along `side` × z.
fn one_step_pull(held: u32, side: f32, ctx: WorkgroupContext) -> vec3<bool> {
    let cloth = cloth_begin_with_pull(2u, 1u, cloth_rectangle(vec2f(2.0, 0.25)), 1u, ctx);
    let material = ClothMaterial(2.0, 1.0, 0.0, 0.0);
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

// The sheet needs 12 words for its points, 1 for its pins and 1 + 3 + 1 for the pull.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 18u)
fn test_cloth_pull_of_one_link(ctx: WorkgroupContext) -> vec3<bool> {
    return one_step_pull(0u, 1.0, ctx);
}

// Hold the other end, where the link pulls the opposite way.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 18u)
fn test_cloth_pull_of_one_link_from_its_far_end(ctx: WorkgroupContext) -> vec3<bool> {
    return one_step_pull(1u, -1.0, ctx);
}

// Pin every point, so that links pull on nothing, and give each its own velocity from wind
// and weight. Each point has mass 24 / (6 × 4) = 1. The first step takes 0.5 seconds and the
// second 0.25. The average force over both is the velocity change of both divided by 0.75.
// Point `p` gets (p, 1, 0) in the first step and (0, p, 2) in the second, so the pull is
// (p, 1 + p, 2) / 0.75. After a restart, one step of 0.25 seconds with (0, 0, p) gives
// (0, 0, 4 p).
//
// The 35 points span two words of pin bits. Pin 34 finds the wrong record if the count of
// pins ignores the first word. The sheet needs 212 words and 2 + 105 + 1 for the pull.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 320u)
fn test_cloth_pull_averages_over_time(ctx: WorkgroupContext) -> vec3<bool> {
    var cloth = cloth_begin_with_pull(7u, 5u, cloth_rectangle(vec2f(1.0)), 35u, ctx);
    let material = ClothMaterial(24.0, 0.0, 0.0, 0.0);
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

// Pin all 9 points of a sheet with room for the pull of 2. It needs 55 words and 1 + 6 + 1
// for the pull. With 3 words before it and 2 after it, that fills all 68. The points past
// the room must report nothing and leave the neighbouring words alone. The first two must
// still work: each point has mass 100 × 0.1 × 0.1 = 1, so a velocity of 1 in a step of 0.1
// seconds takes a force of 10.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 68u)
fn test_cloth_pull_without_enough_room(ctx: WorkgroupContext) -> vec4<bool> {
    let before = scratch_acquire(3u, ctx);
    var cloth = cloth_begin_with_pull(3u, 3u, cloth_rectangle(vec2f(0.2)), 2u, ctx);
    let after = scratch_acquire(2u, ctx);
    let created = allocation_ok(before) && cloth_ok(cloth) && allocation_ok(after);
    if created && ctx.index == 0u {
        for (var i = 0u; i < 3u; i++) {
            scratch[before.first + i] = 11u + i;
        }
        scratch[after.first] = 14u;
        scratch[after.first + 1u] = 15u;
    }

    let material = ClothMaterial(100.0, 0.0, 0.0, 0.0);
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

// The words for the pull count towards the shortage: the sheet needs 55 + 8 words and finds
// 60. A sheet from `cloth_begin` fits, but records no pull.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 60u)
fn test_cloth_pull_needs_memory(ctx: WorkgroupContext) -> vec3<bool> {
    let cut = cloth_rectangle(vec2f(0.2));
    let cloth = cloth_begin_with_pull(3u, 3u, cut, 2u, ctx);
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
    let material = ClothMaterial(100.0, 0.0, 0.0, 0.0);
    cloth_relax_xpbd(plain, material, 0.1, ctx);
    let silent = cloth_ok(plain) && !cloth_pull_ok(plain) && all(cloth_pull(plain, material, 0u) == vec3f(0.0));
    cloth_end(plain, ctx);
    return vec3(failed, missing == 3u, silent);
}

// Fill the memory with ones as floats before the sheet takes it over. The old values must
// not count as a pull or as elapsed time, neither before the first step nor after it. Each
// of the 9 pinned points has mass 1, so a velocity of 1 in a step of 0.1 seconds takes a
// force of 10.
//
// The sheet has room for no more pins than points, so even the largest `max_pins` takes only
// 55 + 1 + 27 + 1 = 84 words.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 84u)
fn test_cloth_pull_starts_from_zero(ctx: WorkgroupContext) -> vec3<bool> {
    let used = scratch_acquire(84u, ctx);
    for (var word = ctx.index; word < used.length; word += WORKGROUP_SIZE) {
        scratch[used.first + word] = bitcast<u32>(1.0);
    }
    _ = scratch_release(used, ctx);

    let material = ClothMaterial(100.0, 0.0, 0.0, 0.0);
    let cloth = cloth_begin_with_pull(3u, 3u, cloth_rectangle(vec2f(0.2)), 0xffffffffu, ctx);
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

// All memory is taken, so the sheet fails. Using it anyway must leave every word alone.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 60u)
fn test_cloth_pull_failed_sheet_writes_nothing(ctx: WorkgroupContext) -> vec2<bool> {
    let taken = scratch_acquire(60u, ctx);
    for (var word = ctx.index; word < taken.length; word += WORKGROUP_SIZE) {
        scratch[taken.first + word] = 7u;
    }
    let material = ClothMaterial(100.0, 0.0, 0.0, 0.0);
    var cloth = cloth_begin_with_pull(3u, 3u, cloth_rectangle(vec2f(0.2)), 9u, ctx);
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

// Three points hang in a row, with 0.5 between neighbours. The outer two are pinned at
// (0, 0) and (0.7, -0.1). The middle one falls until it hangs at (0.3, -0.4), where both
// links are 0.5 long and make a right angle. Each point weighs W = 9.8 × 1 (mass 1 per area
// × 0.5 × 2).
//
// The first link runs along (0.6, -0.8) and carries 0.8 W. The second runs along (0.8, 0.6)
// and carries 0.6 W. With each pin's own weight, the pulls are W × (0.48, -1.64) and
// W × (-0.48, -1.36). They add up to the weight of all three points.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 27u)
fn test_cloth_pull_of_unequal_pins(ctx: WorkgroupContext) -> vec4<bool> {
    let dt = 1.0 / 480.0;
    let material = ClothMaterial(1.0, 0.0, 0.0, 0.0);
    let places = array<vec3f, 3>(vec3f(0.0), vec3f(0.35, 0.1, 0.05), vec3f(0.7, -0.1, 0.0));
    var cloth = cloth_begin_with_pull(3u, 1u, cloth_rectangle(vec2f(1.0, 2.0)), 2u, ctx);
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
    // Sum of the pulls of the first row.
    total: vec3f,
    // Pull of the second pin of that row.
    second: vec3f,
    // Final velocity of the first point of the last row.
    velocity: vec3f,
}

// Hang the sheet of 4 columns and 6 rows from its first row and move that row upwards from
// rest with a steady acceleration of `lift`, while gravity pulls with `weight`. The air moves
// at the speed that the pins had in the previous step. It calms the sheet, but doesn't push
// it once the sheet follows the pins. The pins start 4 × `lift` below the origin and end
// as far above it, which keeps rounding small. Average the pull over the last quarter of 4
// seconds.
fn drag_sheet(lift: f32, weight: f32, ctx: WorkgroupContext) -> Dragged {
    let dt = 1.0 / 240.0;
    let material = ClothMaterial(1.0, 1e-4, 1e3, 1e3);
    var cloth = cloth_begin_with_pull(4u, 6u, cloth_rectangle(vec2f(0.3, 0.5)), 4u, ctx);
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

// The 24 points weigh 24 × 0.01 × 9.8 = 2.352. Each of the four pins carries one column of 6
// points, which weighs 0.588.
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

// Speeding up at 1 adds to the weight of the whole sheet, including the pinned row: the pull
// is 0.24 × (9.8 + 1) = 2.592. Leaving out the pinned points' own share would lose a sixth
// of it. In the last step, the sheet moves at 4 - 0.5 / 240 = 3.9979.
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

// A flat sheet and its pins drift at a steady velocity without wind or weight, so nothing
// pulls. If the pins started from rest in the first step, stopping their share of the cloth
// would take a force of 0.01 × 2 × 64 / 4 = 0.32 on each, averaged over the 4 steps.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 159u)
fn test_cloth_pull_of_a_drifting_sheet(ctx: WorkgroupContext) -> vec2<bool> {
    let dt = 1.0 / 64.0;
    let material = ClothMaterial(1.0, 0.0, 0.0, 0.0);
    let drift = vec3f(2.0, 0.5, -1.0);
    var cloth = cloth_begin_with_pull(4u, 6u, cloth_rectangle(vec2f(0.3, 0.5)), 4u, ctx);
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
