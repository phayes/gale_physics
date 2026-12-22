// Every test sets the scratch size, because the default is too small for small workgroups.

import gale_physics::dynamics::particle::ParticleState_3d;
import gale_physics::effects::cloth::{
    Cloth,
    ClothMaterial,
    cloth_advance,
    cloth_begin,
    cloth_count,
    cloth_end,
    cloth_finish,
    cloth_load,
    cloth_normal,
    cloth_ok,
    cloth_pinned,
    cloth_predict,
    cloth_relax_xpbd,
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

// Distort a sheet of 5 columns and 4 rows so every link needs a correction.
fn crumpled(point: u32) -> vec3f {
    let column = f32(point % 5u);
    let row = f32(point / 5u);
    return vec3f(
        0.3 * column + 0.05 * f32((point / 5u) % 2u),
        0.02 * column * column - 0.03 * row,
        0.25 * row + 0.04 * f32((point % 5u) % 3u),
    );
}

// A double-precision reference program pins points 0 and 4 and solves one link
// at a time. For each link it applies the XPBD correction along the line
// joining the two points. These are the positions after one pass.
fn crumpled_reference(point: u32) -> vec3f {
    switch point {
        case 0u: { return vec3f(0.0); }
        case 1u: { return vec3f(0.36655560, 0.03280829, 0.09750925); }
        case 2u: { return vec3f(0.62167966, 0.09681335, 0.10642534); }
        case 3u: { return vec3f(0.89958202, 0.18105438, 0.08891949); }
        case 4u: { return vec3f(1.2, 0.32, 0.04); }
        case 5u: { return vec3f(0.08892235, -0.02781854, 0.28575894); }
        case 6u: { return vec3f(0.36547828, 0.00796682, 0.29686047); }
        case 7u: { return vec3f(0.63228021, 0.06399078, 0.31689698); }
        case 8u: { return vec3f(0.90881246, 0.15594096, 0.28002702); }
        case 9u: { return vec3f(1.14605928, 0.24910226, 0.31536308); }
        case 10u: { return vec3f(0.07812189, -0.04821830, 0.46004491); }
        case 11u: { return vec3f(0.37926165, -0.01570486, 0.50894343); }
        case 12u: { return vec3f(0.62017419, 0.04033139, 0.51414285); }
        case 13u: { return vec3f(0.90207549, 0.12760029, 0.50495131); }
        case 14u: { return vec3f(1.13487600, 0.23342971, 0.48018617); }
        case 15u: { return vec3f(0.09217490, -0.07963147, 0.70993256); }
        case 16u: { return vec3f(0.37865775, -0.04499180, 0.71513828); }
        case 17u: { return vec3f(0.64046472, 0.01229390, 0.73328032); }
        case 18u: { return vec3f(0.91195615, 0.09663644, 0.70298179); }
        default: { return vec3f(1.15581988, 0.19900936, 0.73232345); }
    }
}

// At every workgroup size, the solved positions must match the reference. Each
// free point must move, both pinned points must stay exactly in place and the
// original positions must remain available unchanged.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 121u)
fn test_cloth_relax_matches_sequential_solve(ctx: WorkgroupContext) -> vec4<bool> {
    let cloth = cloth_begin(5u, 4u, ctx);
    let start = vec3f(7.0, 8.0, 9.0);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(start, vec3f(1.0)), p == 0u || p == 4u);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, crumpled(p));
    }
    cloth_relax_xpbd(cloth, ClothMaterial(vec2f(0.25, 0.2), 2.0, 0.1, 0.5, 1.0), 0.5, ctx);

    var matches = true;
    var moves = true;
    var kept = true;
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        let solved = cloth_solved(cloth, p);
        matches &= approx_eq_abs_vec3f(solved, crumpled_reference(p), 2e-6);
        moves &= select(distance(solved, crumpled(p)) > 5e-3, all(solved == crumpled(p)), p == 0u || p == 4u);
        kept &= all(cloth_load(cloth, p).position == start);
    }
    let created = cloth_ok(cloth) && cloth_count(cloth) == 20u;
    cloth_end(cloth, ctx);
    return vec4(created, matches, moves, kept);
}

// Pin every third point in a sheet of 35. The pin bits span two words, so this
// checks that pins survive the word boundary. Pinned points start with zero
// velocity. Free points keep their velocities.
//
// Out-of-range points must read as unpinned with zero state and normal. The
// four words after the sheet's 212 words are nonzero with the low bit set. An
// unchecked read would find point 64 pinned in the first word and a solved
// position for point 36 in the others. For point 42, unrelated positions and
// velocities would give a nonzero normal.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 216u)
fn test_cloth_share_pins(ctx: WorkgroupContext) -> vec4<bool> {
    let cloth = cloth_begin(7u, 5u, ctx);
    let after = scratch_acquire(4u, ctx);
    let created = cloth_ok(cloth) && allocation_ok(after);
    if created && ctx.index == 0u {
        for (var i = 0u; i < 4u; i++) {
            scratch[after.first + i] = bitcast<u32>(1.0) + 1u;
        }
    }
    for (var p = ctx.index; p < 40u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(f32(p)), vec3f(1.0, 2.0, f32(p))), p % 3u == 0u);
    }
    cloth_share_pins(cloth, ctx);

    var pins = true;
    var states = true;
    for (var p = 0u; p < 35u; p++) {
        let state = cloth_load(cloth, p);
        pins &= cloth_pinned(cloth, p) == (p % 3u == 0u);
        states &= all(state.position == vec3f(f32(p)))
            && all(state.velocity == select(vec3f(1.0, 2.0, f32(p)), vec3f(0.0), p % 3u == 0u));
    }
    let past = !cloth_pinned(cloth, 64u) && all(cloth_load(cloth, 36u).position == vec3f(0.0))
        && all(cloth_solved(cloth, 36u) == vec3f(0.0)) && all(cloth_normal(cloth, 42u) == vec3f(0.0));
    _ = scratch_release(after, ctx);
    cloth_end(cloth, ctx);
    return vec4(created, pins, states, past);
}

// Reserve 3 words before a 3 x 3 sheet and 2 after it. The sheet needs 6 * 9 +
// 1 = 55 words, filling all 60 with those reservations. Out-of-range stores
// must preserve both neighbouring regions before
// and after the buffer halves swap.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 60u)
fn test_cloth_stays_in_its_memory(ctx: WorkgroupContext) -> vec2<bool> {
    let before = scratch_acquire(3u, ctx);
    var cloth = cloth_begin(3u, 3u, ctx);
    let after = scratch_acquire(2u, ctx);
    let created = allocation_ok(before) && cloth_ok(cloth) && allocation_ok(after);
    if created && ctx.index == 0u {
        for (var i = 0u; i < 3u; i++) {
            scratch[before.first + i] = 11u + i;
        }
        scratch[after.first] = 14u;
        scratch[after.first + 1u] = 15u;
    }

    let state = ParticleState_3d(vec3f(1.0), vec3f(2.0));
    for (var p = ctx.index; p < 32u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, state, true);
    }
    cloth_share_pins(cloth, ctx);
    for (var round = 0u; round < 2u; round++) {
        for (var p = ctx.index; p < 32u; p += WORKGROUP_SIZE) {
            cloth_predict(cloth, p, vec3f(f32(p), 0.0, 1.0));
        }
        cloth_relax_xpbd(cloth, ClothMaterial(vec2f(0.1), 1.0, 0.0, 0.0, 0.0), 0.1, ctx);
        for (var p = ctx.index; p < 32u; p += WORKGROUP_SIZE) {
            cloth_finish(cloth, p, state);
        }
        cloth = cloth_advance(cloth);
    }

    var guarded = false;
    if created {
        guarded = scratch[before.first] == 11u && scratch[before.first + 1u] == 12u && scratch[before.first + 2u] == 13u
            && scratch[after.first] == 14u && scratch[after.first + 1u] == 15u;
    }
    _ = scratch_release(after, ctx);
    cloth_end(cloth, ctx);
    _ = scratch_release(before, ctx);
    return vec2(created, guarded);
}

// Reject zero sizes and sizes above 4096 without reporting a memory shortage.
// Operations on a rejected sheet must have no effect. Check for overflow too,
// since 65536 * 65536 wraps to zero in 32 bits.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 60u)
fn test_cloth_rejects_bad_sizes(ctx: WorkgroupContext) -> vec3<bool> {
    var empty = cloth_begin(3u, 0u, ctx);
    let empty_ok = cloth_ok(empty) || cloth_count(empty) != 0u;
    let state = ParticleState_3d(vec3f(1.0), vec3f(1.0));
    cloth_store(empty, ctx.index, state, false);
    cloth_share_pins(empty, ctx);
    cloth_predict(empty, ctx.index, vec3f(1.0));
    cloth_relax_xpbd(empty, ClothMaterial(vec2f(0.1), 1.0, 0.0, 0.0, 0.0), 0.1, ctx);
    cloth_finish(empty, ctx.index, state);
    empty = cloth_advance(empty);
    let loaded = cloth_load(empty, 0u).position;
    cloth_end(empty, ctx);

    let wide = cloth_begin(4097u, 1u, ctx);
    let wide_ok = cloth_ok(wide);
    cloth_end(wide, ctx);
    let wrapped = cloth_begin(65536u, 65536u, ctx);
    let wrapped_ok = cloth_ok(wrapped);
    cloth_end(wrapped, ctx);
    return vec3(
        !empty_ok && all(loaded == vec3f(0.0)),
        !wide_ok && !wrapped_ok,
        scratch_max_missing(ctx) == 0u,
    );
}

// A 3 x 3 sheet needs 55 words. Reserving 10 of 60 leaves only 50, so expect a
// shortage of 5 words. Releasing the 10 must let the sheet fit again.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 60u)
fn test_cloth_reports_missing_memory_and_recovers(ctx: WorkgroupContext) -> vec3<bool> {
    let taken = scratch_acquire(10u, ctx);
    let cloth = cloth_begin(3u, 3u, ctx);
    let failed = !cloth_ok(cloth) && cloth_count(cloth) == 0u;
    let missing = scratch_max_missing(ctx);
    cloth_end(cloth, ctx);
    _ = scratch_release(taken, ctx);
    let again = cloth_begin(3u, 3u, ctx);
    let again_ok = cloth_ok(again);
    cloth_end(again, ctx);
    return vec3(failed, missing == 5u, again_ok);
}

// Columns run along x. Rows run along z up to row 1 and then turn up along y, like a step.
// The flat edge has normal x cross z = -y and the upright one x cross y = z. In the middle
// the rows run along (0, 1, 1), which gives (0, -1, 1) / sqrt(2). All three columns must
// agree. A sheet with one row has no normal.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 55u)
fn test_cloth_normal(ctx: WorkgroupContext) -> vec2<bool> {
    let cloth = cloth_begin(3u, 3u, ctx);
    for (var p = ctx.index; p < 9u; p += WORKGROUP_SIZE) {
        let row = p / 3u;
        let place = vec3f(0.01 * f32(p % 3u), select(0.0, 0.01, row == 2u), select(0.0, 0.01, row >= 1u));
        cloth_store(cloth, p, ParticleState_3d(place, vec3f(0.0)), false);
    }
    cloth_share_pins(cloth, ctx);
    var bent = true;
    for (var column = 0u; column < 3u; column++) {
        bent &= approx_eq_abs_vec3f(cloth_normal(cloth, column), vec3f(0.0, -1.0, 0.0), 1e-6)
            && approx_eq_abs_vec3f(cloth_normal(cloth, 3u + column), vec3f(0.0, -0.70710678, 0.70710678), 1e-6)
            && approx_eq_abs_vec3f(cloth_normal(cloth, 6u + column), vec3f(0.0, 0.0, 1.0), 1e-6);
    }
    cloth_end(cloth, ctx);

    let strip = cloth_begin(3u, 1u, ctx);
    for (var p = ctx.index; p < 3u; p += WORKGROUP_SIZE) {
        cloth_store(strip, p, ParticleState_3d(vec3f(f32(p), 0.0, 0.0), vec3f(0.0)), false);
    }
    cloth_share_pins(strip, ctx);
    let flat = cloth_normal(strip, 1u);
    cloth_end(strip, ctx);
    return vec2(bent, all(flat == vec3f(0.0)));
}

// At the collapsed corner the row points along (2, 3, 7) and the column along
// five times that vector. Parallel edges have no normal even if rounding gives
// their cross product a length near 1e-8. When the sine of the angle reaches
// about 1e-3, the normal must reappear.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 25u)
fn test_cloth_normal_collapsed(ctx: WorkgroupContext) -> vec2<bool> {
    let collapsed = corner_normal(vec3f(10.0, 15.0, 35.0), ctx);
    let open = corner_normal(vec3f(10.04, 15.0, 35.0), ctx);
    return vec2(all(collapsed == vec3f(0.0)), abs(length(open) - 1.0) <= 1e-6);
}

// Returns the normal at the first point of a 2 x 2 sheet. The next row starts at `below`.
fn corner_normal(below: vec3f, ctx: WorkgroupContext) -> vec3f {
    let places = array<vec3f, 4>(vec3f(0.0), vec3f(2.0, 3.0, 7.0), below, vec3f(1.0));
    let cloth = cloth_begin(2u, 2u, ctx);
    for (var p = ctx.index; p < 4u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(places[p], vec3f(0.0)), false);
    }
    cloth_share_pins(cloth, ctx);
    let normal = cloth_normal(cloth, 0u);
    cloth_end(cloth, ctx);
    return normal;
}

struct Hanging {
    // Average height of the last row.
    height: f32,
    // Smallest z that the first point of the last row reached.
    furthest: f32,
    // Largest speed of any point at the end.
    speed: f32,
    // Whether the pinned row kept its exact place.
    pinned: bool,
}

// Hold a level sheet of 4 columns and 6 rows by its first row and let it fall for 6
// seconds with drag.
fn hang_sheet(steps: u32, dt: f32, ctx: WorkgroupContext) -> Hanging {
    var cloth = cloth_begin(4u, 6u, ctx);
    for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(level(p), vec3f(0.0)), p < 4u);
    }
    cloth_share_pins(cloth, ctx);

    let material = ClothMaterial(vec2f(0.1), 100.0, 1e-3, 1e3, 1e3);
    var furthest = 1.0;
    for (var i = 0u; i < steps; i++) {
        for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
            let state = cloth_load(cloth, p);
            let velocity = (state.velocity + vec3f(0.0, -9.8, 0.0) * dt) * exp(-3.0 * dt);
            cloth_predict(cloth, p, select(state.position + velocity * dt, state.position, cloth_pinned(cloth, p)));
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
            let solved = cloth_solved(cloth, p);
            cloth_finish(cloth, p, ParticleState_3d(solved, (solved - cloth_load(cloth, p).position) / dt));
        }
        cloth = cloth_advance(cloth);

        // Finish reading point 20 before its owner predicts it again.
        furthest = min(furthest, cloth_load(cloth, 20u).position.z);
        workgroupBarrier();
    }

    var result = Hanging(0.0, furthest, 0.0, true);
    for (var p = 0u; p < 24u; p++) {
        let state = cloth_load(cloth, p);
        result.height += select(0.0, 0.25 * state.position.y, p >= 20u);
        result.speed = max(result.speed, length(state.velocity));
        result.pinned &= p >= 4u || all(state.position == level(p));
    }
    cloth_end(cloth, ctx);
    return result;
}

fn level(point: u32) -> vec3f {
    return vec3f(0.1 * f32(point % 4u), 0.0, 0.1 * f32(point / 4u));
}

// In each column the links support 5, 4, 3, 2 and 1 points of mass 0.01. Each
// supported point adds 0.001 * 9.8 * 0.01 of stretch, so the last row hangs 0.5
// + 15 * 0.000098 = 0.50147 below the first. The sheet must swing past vertical
// before settling. With one solve per step, a CPU model gives extra stretch of
// 0.0079 at 120 Hz and 0.0020 at 240 Hz. The corresponding swings reach z =
// -0.215 and -0.226.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 145u)
fn test_cloth_hangs_and_settles(ctx: WorkgroupContext) -> vec4<bool> {
    let coarse = hang_sheet(720u, 1.0 / 120.0, ctx);
    let fine = hang_sheet(1440u, 1.0 / 240.0, ctx);
    let coarse_error = -coarse.height - 0.50147;
    let fine_error = -fine.height - 0.50147;
    return vec4(
        coarse.furthest < -0.18 && fine.furthest < -0.18,
        coarse.speed <= 2e-3 && fine.speed <= 2e-3,
        abs(coarse_error - 0.0079) <= 5e-4 && abs(fine_error - 0.0020) <= 5e-4,
        coarse.pinned && fine.pinned,
    );
}
