// Every test sets the scratch size, because the default is too small for small workgroups.

import gale_physics::dynamics::particle::ParticleState_3d;
import gale_physics::effects::cloth::{
    Cloth,
    ClothCut,
    ClothMaterial,
    ClothOptions,
    cloth_advance,
    cloth_begin,
    cloth_begin_with,
    cloth_count,
    cloth_cut,
    cloth_end,
    cloth_finish,
    cloth_flat_position,
    cloth_load,
    cloth_mass,
    cloth_move_pin,
    cloth_normal,
    cloth_ok,
    cloth_pinned,
    cloth_predict,
    cloth_pull,
    cloth_rectangle,
    cloth_relax_xpbd,
    cloth_restart_pull,
    cloth_share_pins,
    cloth_solved,
    cloth_store
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_f32, approx_eq_abs_vec2f, approx_eq_abs_vec3f};
import workgroup::arena::allocation_ok;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{
    SCRATCH_SIZE,
    scratch,
    scratch_acquire,
    scratch_max_missing,
    scratch_release
};

// Set the position before solving links. Predict the motion for a free point and
// move a pin directly.
fn place(cloth: Cloth, point: u32, position: vec3f, dt: f32) {
    cloth_predict(cloth, point, (position - cloth_load(cloth, point).position) / dt, dt);
    cloth_move_pin(cloth, point, position, dt);
}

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

// Each cell has area 0.25 × 0.2 = 0.05. At 10 mass units per unit area, each point has mass
// 0.5 and inverse mass 2, as in the sequential reference.
//
// Every workgroup size must reproduce the reference positions. Each free point must move
// and both pins must stay exactly at their predicted positions. The original positions must
// still be available unchanged.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 121u)
fn test_cloth_relax_matches_sequential_solve(ctx: WorkgroupContext) -> vec4<bool> {
    return crumpled_solves(false, ctx);
}

// With no breaks, enabling tears should give the same positions as the sequential
// solve. The 5 by 4 grid needs 20 extra words, one per point for cuts.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 141u)
fn test_cloth_relax_of_a_strong_sheet_matches_sequential_solve(ctx: WorkgroupContext) -> vec4<bool> {
    return crumpled_solves(true, ctx);
}

fn crumpled_solves(tears: bool, ctx: WorkgroupContext) -> vec4<bool> {
    let cloth = cloth_begin_with(5u, 4u, cloth_rectangle(vec2f(1.0, 0.6)), ClothOptions(0u, tears), ctx);
    let start = vec3f(0.5, 0.25, 0.125);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(start, vec3f(1.0)), p == 0u || p == 4u);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        place(cloth, p, crumpled(p), 0.5);
    }

    // Use high strength to keep every link intact. With tearing off, even zero
    // strength should leave the solution unchanged.
    let strength = select(0.0, 1e6, tears);
    cloth_relax_xpbd(cloth, ClothMaterial(10.0, 0.1, 0.5, 1.0, strength), 0.5, ctx);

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

// Give each edge of an asymmetric sheet a different curve so that swaps are visible.
fn lopsided() -> ClothCut {
    return ClothCut(
        vec2f(0.1, 0.05),
        vec2f(0.9, -0.05),
        vec2f(-0.1, 0.7),
        vec2f(1.3, 0.6),
        vec2f(0.02, -0.06),
        vec2f(-0.03, 0.08),
        vec2f(-0.05, 0.01),
        vec2f(0.07, 0.02),
    );
}

// The double-precision reference solves the same 5 columns and 4 rows with this cut. It
// subtracts flat positions to find each link's rest length. It estimates local cell areas
// from numerical derivatives of the flat positions and multiplies by 10 to get the masses.
fn lopsided_reference(point: u32) -> vec3f {
    switch point {
        case 0u: { return vec3f(0.0); }
        case 1u: { return vec3f(0.40959851, 0.05193476, 0.03997867); }
        case 2u: { return vec3f(0.63223937, 0.11279435, 0.04483716); }
        case 3u: { return vec3f(0.89552505, 0.19714861, 0.01927792); }
        case 4u: { return vec3f(1.2, 0.32, 0.04); }
        case 5u: { return vec3f(0.05420329, -0.03468879, 0.29564898); }
        case 6u: { return vec3f(0.33171831, -0.00000020, 0.26531300); }
        case 7u: { return vec3f(0.64297765, 0.06437638, 0.27673232); }
        case 8u: { return vec3f(0.92946281, 0.15990193, 0.23673003); }
        case 9u: { return vec3f(1.20278351, 0.25825651, 0.33805815); }
        case 10u: { return vec3f(0.00010804, -0.06178147, 0.50397753); }
        case 11u: { return vec3f(0.32626704, -0.03553095, 0.52557036); }
        case 12u: { return vec3f(0.61411963, 0.02888289, 0.53164369); }
        case 13u: { return vec3f(0.93556205, 0.13060895, 0.51719732); }
        case 14u: { return vec3f(1.22969749, 0.27007923, 0.57663430); }
        case 15u: { return vec3f(0.01283539, -0.09166469, 0.73563703); }
        case 16u: { return vec3f(0.30610087, -0.07896644, 0.78250728); }
        case 17u: { return vec3f(0.64005065, -0.01472273, 0.82399386); }
        case 18u: { return vec3f(0.95178056, 0.08170824, 0.75357347); }
        default: { return vec3f(1.28055439, 0.24772414, 0.77585932); }
    }
}

// Compare every workgroup size with the reference for the curved sheet. At every free
// point, using the rectangle would shift the result by at least 0.02. Giving all points
// equal mass would shift each free point by at least 1e-3.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 121u)
fn test_cloth_relax_follows_the_cut(ctx: WorkgroupContext) -> vec2<bool> {
    let cloth = cloth_begin(5u, 4u, lopsided(), ctx);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(0.0), vec3f(0.0)), p == 0u || p == 4u);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        place(cloth, p, crumpled(p), 0.5);
    }
    cloth_relax_xpbd(cloth, ClothMaterial(10.0, 0.1, 0.5, 1.0, 0.0), 0.5, ctx);

    var matches = true;
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        matches &= approx_eq_abs_vec3f(cloth_solved(cloth, p), lopsided_reference(p), 3e-6);
    }
    let created = cloth_ok(cloth);
    cloth_end(cloth, ctx);
    return vec2(created, matches);
}

// Slant the rows and columns so all cells are identical but each cell's diagonals have
// different lengths. Binary fractions keep opposite edges exactly equal in `f32`. The
// reference positions use a mass per unit area of 10.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 121u)
fn test_cloth_relax_slanted_sheet(ctx: WorkgroupContext) -> vec2<bool> {
    let cut = cloth_cut(vec2f(0.0), vec2f(1.0, 0.125), vec2f(0.25, 0.5), vec2f(1.25, 0.625));
    let cloth = cloth_begin(5u, 4u, cut, ctx);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(0.0), vec3f(0.0)), p == 0u || p == 4u);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        place(cloth, p, crumpled(p), 0.5);
    }
    cloth_relax_xpbd(cloth, ClothMaterial(10.0, 0.1, 0.5, 1.0, 0.0), 0.5, ctx);
    let matches = approx_eq_abs_vec3f(cloth_solved(cloth, 1u), vec3f(0.31921622, 0.02449683, 0.10684157), 3e-6)
        && approx_eq_abs_vec3f(cloth_solved(cloth, 7u), vec3f(0.61669505, 0.05901936, 0.33855896), 3e-6)
        && approx_eq_abs_vec3f(cloth_solved(cloth, 13u), vec3f(0.91381271, 0.13408114, 0.49085117), 3e-6)
        && approx_eq_abs_vec3f(cloth_solved(cloth, 15u), vec3f(0.12636042, -0.07013570, 0.66999179), 3e-6)
        && approx_eq_abs_vec3f(cloth_solved(cloth, 19u), vec3f(1.17907783, 0.20707001, 0.74581293), 3e-6);
    let created = cloth_ok(cloth);
    cloth_end(cloth, ctx);
    return vec2(created, matches);
}

// A strip with two points has one cell, 2 long and 0.25 wide. Each point gets the full cell
// mass of 2 × 2 × 0.25 = 1. Pin the first point and stretch the link to 3. With compliance
// 1 and a step of 1 second, the correction removes half the excess length, (3 - 2) / 2 =
// 0.5. The free point ends at 2.5 for both a single row and a single column.
//
// The tapered strip has parallel sides of length 2 and 4 separated by 1. Its area is (2 +
// 4) / 2 × 1 = 3. At unit density the point mass is 3 in either orientation.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 13u)
fn test_cloth_strips(ctx: WorkgroupContext) -> vec3<bool> {
    let taper = cloth_cut(vec2f(0.0), vec2f(2.0, 0.0), vec2f(0.0, 1.0), vec2f(4.0, 1.0));
    let material = ClothMaterial(1.0, 0.0, 0.0, 0.0, 0.0);
    let row = cloth_begin(2u, 1u, taper, ctx);
    let row_mass = cloth_mass(row, material, 1u);
    cloth_end(row, ctx);
    let column = cloth_begin(1u, 2u, taper, ctx);
    let column_mass = cloth_mass(column, material, 1u);
    cloth_end(column, ctx);
    return vec3(
        strip_solves(2u, 1u, vec2f(2.0, 0.25), vec2f(2.0, 0.0), ctx),
        strip_solves(1u, 2u, vec2f(0.25, 2.0), vec2f(0.0, 2.0), ctx),
        approx_eq_abs_f32(row_mass, 3.0, 1e-6) && approx_eq_abs_f32(column_mass, 3.0, 1e-6),
    );
}

// Check both flat positions and masses, then stretch the strip along z and check both
// endpoints after one correction.
fn strip_solves(columns: u32, rows: u32, size: vec2f, end: vec2f, ctx: WorkgroupContext) -> bool {
    let cloth = cloth_begin(columns, rows, cloth_rectangle(size), ctx);
    let material = ClothMaterial(2.0, 1.0, 0.0, 0.0, 0.0);
    let shaped = all(cloth_flat_position(cloth, 0u) == vec2f(0.0)) && all(cloth_flat_position(cloth, 1u) == end)
        && approx_eq_abs_f32(cloth_mass(cloth, material, 0u), 1.0, 1e-6)
        && approx_eq_abs_f32(cloth_mass(cloth, material, 1u), 1.0, 1e-6);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(0.0), vec3f(0.0)), p == 0u);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        place(cloth, p, vec3f(0.0, 0.0, 3.0 * f32(p)), 1.0);
    }
    cloth_relax_xpbd(cloth, material, 1.0, ctx);
    let solved = approx_eq_abs_vec3f(cloth_solved(cloth, 1u), vec3f(0.0, 0.0, 2.5), 1e-6)
        && all(cloth_solved(cloth, 0u) == vec3f(0.0));
    let created = cloth_ok(cloth);
    workgroupBarrier();
    cloth_end(cloth, ctx);
    return created && shaped && solved;
}

// Curving an edge leaves its corners fixed. Add the bulge to the average of the two corners
// to find each midpoint. For the first row this gives (0.5, 0) + (0.02, -0.06). For the
// last row it gives (0.6, 0.65) + (-0.03, 0.08).
//
// Point 8 lies three quarters across the grid and one third down. Interpolating between
// straight edges gives (0.78333333, 0.19166667). The four bulges together add (0.02916667,
// -0.00347222). A point past the end must return zero.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 121u)
fn test_cloth_flat_position(ctx: WorkgroupContext) -> vec4<bool> {
    let cloth = cloth_begin(5u, 4u, lopsided(), ctx);
    let corners = approx_eq_abs_vec2f(cloth_flat_position(cloth, 0u), vec2f(0.1, 0.05), 1e-6)
        && approx_eq_abs_vec2f(cloth_flat_position(cloth, 4u), vec2f(0.9, -0.05), 1e-6)
        && approx_eq_abs_vec2f(cloth_flat_position(cloth, 15u), vec2f(-0.1, 0.7), 1e-6)
        && approx_eq_abs_vec2f(cloth_flat_position(cloth, 19u), vec2f(1.3, 0.6), 1e-6);
    let middles = approx_eq_abs_vec2f(cloth_flat_position(cloth, 2u), vec2f(0.52, -0.06), 1e-6)
        && approx_eq_abs_vec2f(cloth_flat_position(cloth, 17u), vec2f(0.57, 0.73), 1e-6);
    let inside = approx_eq_abs_vec2f(cloth_flat_position(cloth, 8u), vec2f(0.8125, 0.18819444), 1e-6);
    let past = all(cloth_flat_position(cloth, 20u) == vec2f(0.0));
    cloth_end(cloth, ctx);

    // Three rows put points 2 and 3 at the midpoints of the two columns.
    let tall = cloth_begin(2u, 3u, lopsided(), ctx);
    let sides = approx_eq_abs_vec2f(cloth_flat_position(tall, 2u), vec2f(-0.05, 0.385), 1e-6)
        && approx_eq_abs_vec2f(cloth_flat_position(tall, 3u), vec2f(1.17, 0.295), 1e-6);
    cloth_end(tall, ctx);
    return vec4(corners, middles && sides, inside, past);
}

// Curve each edge in turn. When the flat positions match the cut, every link is at its rest
// length, so only rounding can move the points. With the same positions and a rectangular
// cut, at least one point must move by more than 0.01. This rules out a solver that never
// moves anything.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 121u)
fn test_cloth_rests_with_one_curved_edge(ctx: WorkgroupContext) -> vec2<bool> {
    let plain = cloth_rectangle(vec2f(1.0, 0.6));
    var rests = true;
    var stirred = true;
    for (var edge = 0u; edge < 4u; edge++) {
        var cut = plain;
        cut.first_row_bulge = select(vec2f(0.0), vec2f(0.0, 0.1), edge == 0u);
        cut.last_row_bulge = select(vec2f(0.0), vec2f(0.0, 0.1), edge == 1u);
        cut.first_column_bulge = select(vec2f(0.0), vec2f(0.1, 0.0), edge == 2u);
        cut.last_column_bulge = select(vec2f(0.0), vec2f(0.1, 0.0), edge == 3u);
        rests &= largest_correction(cut, cut, ctx) <= 1e-6;
        stirred &= largest_correction(cut, plain, ctx) > 0.01;
    }
    return vec2(rests, stirred);
}

// Return the largest distance any point moves in one solve. Lay out 5 columns and 4 rows
// using `laid`, then use `cut` to set the rest lengths and masses.
fn largest_correction(laid: ClothCut, cut: ClothCut, ctx: WorkgroupContext) -> f32 {
    let pattern = cloth_begin(5u, 4u, laid, ctx);
    var places = array<vec3f, 20>();
    for (var p = 0u; p < 20u; p++) {
        places[p] = vec3f(cloth_flat_position(pattern, p), 0.0);
    }
    cloth_end(pattern, ctx);

    let cloth = cloth_begin(5u, 4u, cut, ctx);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(places[p], vec3f(0.0)), false);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 20u; p += WORKGROUP_SIZE) {
        place(cloth, p, places[p], 0.1);
    }
    cloth_relax_xpbd(cloth, ClothMaterial(1.0, 0.0, 0.0, 0.0, 0.0), 0.1, ctx);
    var largest = 0.0;
    for (var p = 0u; p < 20u; p++) {
        largest = max(largest, distance(cloth_solved(cloth, p), places[p]));
    }
    workgroupBarrier();
    cloth_end(cloth, ctx);
    return largest;
}

// The triangle has area 3 × 4 / 2 = 6. Put the fourth grid corner at (1.5, 2), halfway
// along the longest side. Divide the triangle into 2 by 2 cells. Applying the shoelace
// formula to each cell's corners gives these areas.
//
// - The cell at the right angle has area 2.25.
// - The cells at the other two triangle corners each have area 1.5.
// - The cell at the fourth grid corner has area 0.75.
//
// The areas sum to 6. For each point, average the areas of the cells that touch it and
// multiply by the mass per unit area of 2.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 121u)
fn test_cloth_mass_of_a_triangle(ctx: WorkgroupContext) -> vec3<bool> {
    let cut = cloth_cut(vec2f(0.0), vec2f(3.0, 0.0), vec2f(0.0, 4.0), vec2f(1.5, 2.0));
    let cloth = cloth_begin(3u, 3u, cut, ctx);
    let material = ClothMaterial(2.0, 0.0, 0.0, 0.0, 0.0);
    let expected = array<f32, 9>(4.5, 3.75, 3.0, 3.75, 3.0, 2.25, 3.0, 2.25, 1.5);
    var matches = true;
    for (var p = 0u; p < 9u; p++) {
        matches &= approx_eq_abs_f32(cloth_mass(cloth, material, p), expected[p], 1e-5);
    }
    let past = cloth_mass(cloth, material, 9u) == 0.0;
    cloth_end(cloth, ctx);

    // For the curved sheet, multiply cell areas from numerical derivatives by 10.
    let curved = cloth_begin(5u, 4u, lopsided(), ctx);
    let heavy = ClothMaterial(10.0, 0.0, 0.0, 0.0, 0.0);
    let bulging = approx_eq_abs_f32(cloth_mass(curved, heavy, 0u), 0.56274851, 1e-5)
        && approx_eq_abs_f32(cloth_mass(curved, heavy, 8u), 0.69109581, 1e-5)
        && approx_eq_abs_f32(cloth_mass(curved, heavy, 11u), 0.77895255, 1e-5)
        && approx_eq_abs_f32(cloth_mass(curved, heavy, 17u), 0.91545428, 1e-5);
    cloth_end(curved, ctx);
    return vec3(matches, past, bulging);
}

// Pin every third point among 35 to check flags on both sides of the boundary between
// two words. Vary the low bits of the x velocities. Free and pinned points must keep
// their velocities except for the last bit of x. A set bit there must never cause
// a free point to appear pinned.
//
// Beyond the sheet, expect no pin, zero state and a zero normal. Set the low bit in
// each of the four nonzero words following the sheet's 212 words. Without bounds checks,
// the first would mark point 64 as pinned and the others would give point 36 a nonzero
// solved position. Unrelated positions and velocities would yield a nonzero normal
// for point 42.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 216u)
fn test_cloth_share_pins(ctx: WorkgroupContext) -> vec4<bool> {
    let cloth = cloth_begin(7u, 5u, cloth_rectangle(vec2f(1.0)), ctx);
    let after = scratch_acquire(4u, ctx);
    let created = cloth_ok(cloth) && allocation_ok(after);
    if created && ctx.index == 0u {
        for (var i = 0u; i < 4u; i++) {
            scratch[after.first + i] = bitcast<u32>(1.0) + 1u;
        }
    }
    for (var p = ctx.index; p < 40u; p += WORKGROUP_SIZE) {
        let velocity = vec3f(bitcast<f32>(0x3f800000u + p), 2.0, f32(p));
        cloth_store(cloth, p, ParticleState_3d(vec3f(f32(p)), velocity), p % 3u == 0u);
    }
    cloth_share_pins(cloth, ctx);

    var pins = true;
    var states = true;
    for (var p = 0u; p < 35u; p++) {
        let state = cloth_load(cloth, p);
        pins &= cloth_pinned(cloth, p) == (p % 3u == 0u);
        states &= all(state.position == vec3f(f32(p)))
            && (bitcast<u32>(state.velocity.x) | 1u) == ((0x3f800000u + p) | 1u)
            && all(state.velocity.yz == vec2f(2.0, f32(p)));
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
    var cloth = cloth_begin(3u, 3u, cloth_rectangle(vec2f(0.2)), ctx);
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
            place(cloth, p, vec3f(f32(p), 0.0, 1.0), 0.1);
        }
        cloth_relax_xpbd(cloth, ClothMaterial(100.0, 0.0, 0.0, 0.0, 0.0), 0.1, ctx);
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

// A dimension of zero or more than 4096 must fail without a memory shortage. Updating a
// rejected sheet must leave it empty. The product 641 × 6700417 = 2^32 + 1 wraps to 1 in
// `u32`, so checking only the product would let a one-point sheet fit.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 60u)
fn test_cloth_rejects_bad_sizes(ctx: WorkgroupContext) -> vec3<bool> {
    let cut = cloth_rectangle(vec2f(0.2));
    var empty = cloth_begin(3u, 0u, cut, ctx);
    let empty_ok = cloth_ok(empty) || cloth_count(empty) != 0u;
    let state = ParticleState_3d(vec3f(1.0), vec3f(1.0));
    cloth_store(empty, ctx.index, state, false);
    cloth_share_pins(empty, ctx);
    cloth_predict(empty, ctx.index, vec3f(1.0), 0.1);
    cloth_move_pin(empty, ctx.index, vec3f(1.0), 0.1);
    cloth_relax_xpbd(empty, ClothMaterial(100.0, 0.0, 0.0, 0.0, 0.0), 0.1, ctx);
    cloth_finish(empty, ctx.index, state);
    empty = cloth_advance(empty);
    cloth_restart_pull(empty, ctx);
    let loaded = cloth_load(empty, 0u).position + cloth_pull(empty, ClothMaterial(100.0, 0.0, 0.0, 0.0, 0.0), 0u);
    cloth_end(empty, ctx);

    let wide = cloth_begin(4097u, 1u, cut, ctx);
    let wide_ok = cloth_ok(wide);
    cloth_end(wide, ctx);
    let wrapped = cloth_begin(641u, 6700417u, cut, ctx);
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
    let cut = cloth_rectangle(vec2f(0.2));
    let taken = scratch_acquire(10u, ctx);
    let cloth = cloth_begin(3u, 3u, cut, ctx);
    let failed = !cloth_ok(cloth) && cloth_count(cloth) == 0u;
    let missing = scratch_max_missing(ctx);
    cloth_end(cloth, ctx);
    _ = scratch_release(taken, ctx);
    let again = cloth_begin(3u, 3u, cut, ctx);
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
    let cut = cloth_rectangle(vec2f(0.02));
    let cloth = cloth_begin(3u, 3u, cut, ctx);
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

    let strip = cloth_begin(3u, 1u, cut, ctx);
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
    let cloth = cloth_begin(2u, 2u, cloth_rectangle(vec2f(1.0)), ctx);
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
    var cloth = cloth_begin(4u, 6u, cloth_rectangle(vec2f(0.3, 0.5)), ctx);
    for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(level(p), vec3f(0.0)), p < 4u);
    }
    cloth_share_pins(cloth, ctx);

    // Each point has mass 0.1 × 0.1 × 1 = 0.01 from the cell dimensions and mass per unit
    // area.
    let material = ClothMaterial(1.0, 1e-3, 1e3, 1e3, 0.0);
    var furthest = 1.0;
    for (var i = 0u; i < steps; i++) {
        for (var p = ctx.index; p < 24u; p += WORKGROUP_SIZE) {
            let state = cloth_load(cloth, p);
            let velocity = (state.velocity + vec3f(0.0, -9.8, 0.0) * dt) * exp(-3.0 * dt);
            cloth_predict(cloth, p, velocity, dt);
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

const sail_points = 506u;

struct Sail {
    // Final position of the point selected by `first`.
    first: vec3f,
    // Final position of the point selected by `second`.
    second: vec3f,
    // Largest fractional change in length, counting both stretch and compression, among
    // links between immediate neighbours along rows, columns and diagonals.
    strain: f32,
    // True if the sheet was created and every pin ends exactly where it started.
    held: bool,
    // Force at the start of the first row, averaged over all steps.
    head: vec3f,
    // Force at the start of the last row, averaged over all steps.
    foot: vec3f,
    // Combined average force on all supports.
    total: vec3f,
}

// Run `steps` steps on a sail with 23 columns and 22 rows. Start the flat sail at 97%
// of its width and height to leave enough slack for it to billow under a constant
// acceleration of 100 along z.
//
// For `edge` 0, hold the first row and both corners of the last row. For `edge` 1,
// hold the first column and the last point in the first row. Measure the force at
// up to `max_pins` of these points.
fn fill_sail(
    cut: ClothCut,
    edge: u32,
    first: u32,
    second: u32,
    drag_rate: f32,
    steps: u32,
    dt: f32,
    max_pins: u32,
    ctx: WorkgroupContext,
) -> Sail {
    var cloth = cloth_begin_with(23u, 22u, cut, ClothOptions(max_pins, false), ctx);
    for (var p = ctx.index; p < sail_points; p += WORKGROUP_SIZE) {
        let start = vec3f(0.97 * cloth_flat_position(cloth, p), 0.0);
        cloth_store(cloth, p, ParticleState_3d(start, vec3f(0.0)), sail_held(p, edge));
    }
    cloth_share_pins(cloth, ctx);

    let material = ClothMaterial(0.8, 1e-6, 1e-4, 3e-2, 0.0);
    for (var i = 0u; i < steps; i++) {
        for (var p = ctx.index; p < sail_points; p += WORKGROUP_SIZE) {
            let state = cloth_load(cloth, p);
            let velocity = (state.velocity + vec3f(0.0, -9.8, 100.0) * dt) * exp(-drag_rate * dt);
            cloth_predict(cloth, p, velocity, dt);
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        for (var p = ctx.index; p < sail_points; p += WORKGROUP_SIZE) {
            let solved = cloth_solved(cloth, p);
            cloth_finish(cloth, p, ParticleState_3d(solved, (solved - cloth_load(cloth, p).position) / dt));
        }
        cloth = cloth_advance(cloth);
    }

    // Measure each link's final change in length as a fraction of its flat length.
    var sail = Sail();
    sail.first = cloth_load(cloth, first).position;
    sail.second = cloth_load(cloth, second).position;
    sail.held = cloth_ok(cloth);
    sail.head = cloth_pull(cloth, material, 0u);
    sail.foot = cloth_pull(cloth, material, 483u);
    for (var p = 0u; p < sail_points; p++) {
        sail.total += cloth_pull(cloth, material, p);
        let here = cloth_load(cloth, p).position;
        let flat = cloth_flat_position(cloth, p);
        if sail_held(p, edge) {
            sail.held &= all(here == vec3f(0.97 * flat, 0.0));
        }
        let ends = array<u32, 4>(p + 1u, p + 23u, p + 24u, p + 22u);
        for (var k = 0u; k < 4u; k++) {
            let inside = select(p % 23u < 22u, p % 23u > 0u, k == 3u) || k == 1u;
            if inside && ends[k] < sail_points {
                let rest = distance(flat, cloth_flat_position(cloth, ends[k]));
                sail.strain = max(sail.strain, abs(distance(here, cloth_load(cloth, ends[k]).position) / rest - 1.0));
            }
        }
    }
    cloth_end(cloth, ctx);
    return sail;
}

fn sail_held(point: u32, edge: u32) -> bool {
    if edge == 0u {
        return point < 23u || point == 483u || point == 505u;
    }
    return point % 23u == 0u || point == 22u;
}

// Simulate a tall ship's lower mainsail, about 24 m wide, at 600 steps per second. An
// independent double-precision CPU model gives the final positions at the middle of the
// bottom edge and near the centre, plus the largest fractional change in link length. The
// same model in single precision agrees within 1e-4. The 506 points need 6 × 506 words and
// their pins need 16 more, for a total of 3052.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 3052u)
fn test_cloth_fills_a_large_square_sail(ctx: WorkgroupContext) -> vec4<bool> {
    var cut = cloth_cut(vec2f(-11.86, 0.0), vec2f(11.86, 0.0), vec2f(-12.25, -11.54), vec2f(12.25, -11.54));
    cut.last_row_bulge = vec2f(0.0, 1.06);
    let sail = fill_sail(cut, 0u, 494u, 241u, 8.0, 480u, 1.0 / 600.0, 0u, ctx);
    return vec4(
        approx_eq_abs_vec3f(sail.first, vec3f(0.0019, -9.6796, 3.2126), 3e-3),
        approx_eq_abs_vec3f(sail.second, vec3f(-0.0003, -4.6154, 2.8145), 3e-3),
        approx_eq_abs_f32(sail.strain, 0.0977, 1e-3),
        sail.held,
    );
}

// Measuring all 25 pins on the same sail costs 16 + 3 × 25 + 1 = 92 extra words.
// The same CPU model sums the forces from all links at each pin and averages over
// 480 steps. Using single precision changes the results by at most 0.12. The two lower
// corners carry the largest forces, about 8000 each. The sail pulls the end of the
// top row on the yard upwards and outwards.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 3144u)
fn test_cloth_pull_of_a_large_square_sail(ctx: WorkgroupContext) -> vec4<bool> {
    var cut = cloth_cut(vec2f(-11.86, 0.0), vec2f(11.86, 0.0), vec2f(-12.25, -11.54), vec2f(12.25, -11.54));
    cut.last_row_bulge = vec2f(0.0, 1.06);
    let sail = fill_sail(cut, 0u, 494u, 241u, 8.0, 480u, 1.0 / 600.0, 25u, ctx);
    return vec4(
        approx_eq_abs_vec3f(sail.head, vec3f(-587.59, 289.89, -65.95), 1.0),
        approx_eq_abs_vec3f(sail.foot, vec3f(5278.37, 4844.24, 3793.96), 1.0),
        approx_eq_abs_vec3f(sail.total, vec3f(-2.48, -2908.15, 18526.92), 1.0),
        sail.held && approx_eq_abs_vec3f(sail.first, vec3f(0.0019, -9.6796, 3.2126), 3e-3),
    );
}

// Simulate a triangular sail at 1200 steps per second. The first sampled point is the
// fourth grid corner. Its triangular cell has a 2 cm diagonal among links 20 to 45 cm long.
// Strong drag limits flutter, which would amplify small rounding differences. The CPU model
// supplies the expected positions and maximum strain. Its single- and double-precision
// results differ by 2e-4.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 3052u)
fn test_cloth_fills_a_triangular_sail(ctx: WorkgroupContext) -> vec4<bool> {
    let cut = cloth_cut(vec2f(0.0), vec2f(7.38, 4.62), vec2f(0.0, 9.18), vec2f(3.69, 6.9));
    let sail = fill_sail(cut, 1u, 505u, 241u, 60.0, 1500u, 1.0 / 1200.0, 0u, ctx);
    return vec4(
        approx_eq_abs_vec3f(sail.first, vec3f(3.4706, 6.7103, 1.0626), 3e-3),
        approx_eq_abs_vec3f(sail.second, vec3f(2.6336, 4.8795, 0.9778), 3e-3),
        approx_eq_abs_f32(sail.strain, 0.0974, 1e-3),
        sail.held,
    );
}
