// Check when a link breaks and which other links stop pulling across a tear.
// Each test reserves enough scratch even for a small workgroup. Allow 7 words
// per point and 1 more for each group of up to 32 points before recording forces.

import gale_physics::dynamics::particle::ParticleState_3d;
import gale_physics::effects::cloth::{
    Cloth,
    ClothCut,
    ClothMaterial,
    ClothOptions,
    cloth_advance,
    cloth_begin_with,
    cloth_cell_cuts,
    cloth_count,
    cloth_cut,
    cloth_end,
    cloth_finish,
    cloth_flat_position,
    cloth_load,
    cloth_mass,
    cloth_normal,
    cloth_ok,
    cloth_pinned,
    cloth_predict,
    cloth_pull,
    cloth_puncture,
    cloth_rectangle,
    cloth_relax_xpbd,
    cloth_restart_pull,
    cloth_share_pins,
    cloth_solved,
    cloth_store,
    cloth_store_tears,
    cloth_tears,
    cloth_tears_reinforced
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_f32, approx_eq_abs_vec3f};
import workgroup::arena::allocation_ok;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{SCRATCH_SIZE, scratch, scratch_acquire, scratch_release};

// Set every bit in the next allocation of `words` words. If `cloth_store` fails
// to clear the cut bits, the sheet will start with every link broken.
fn dirty_scratch(words: u32, ctx: WorkgroupContext) {
    let used = scratch_acquire(words, ctx);
    for (var word = ctx.index; word < used.length; word += WORKGROUP_SIZE) {
        scratch[used.first + word] = 0xffffffffu;
    }
    _ = scratch_release(used, ctx);
}

// Advance to the solved positions. Each new velocity is displacement divided by `dt`.
fn finish_step(cloth: Cloth, dt: f32, ctx: WorkgroupContext) -> Cloth {
    for (var p = ctx.index; p < cloth_count(cloth); p += WORKGROUP_SIZE) {
        let solved = cloth_solved(cloth, p);
        cloth_finish(cloth, p, ParticleState_3d(solved, (solved - cloth_load(cloth, p).position) / dt));
    }
    return cloth_advance(cloth);
}

struct Pair {
    // Separation after one solver step.
    gap: f32,
    // Cut bits read at the two indices chosen by the test.
    tears: vec2u,
}

// Start two points `separation` apart. Pin the first and pin the second only
// if `both` is true. Use a column when `down` is true and a row otherwise.
// Solve once over 0.5 seconds with mass per unit area 2 and stretch compliance 1.
fn solve_pair(
    cut: ClothCut,
    down: bool,
    separation: f32,
    both: bool,
    strength: f32,
    ctx: WorkgroupContext,
) -> Pair {
    dirty_scratch(15u, ctx);
    let size = select(vec2u(2u, 1u), vec2u(1u, 2u), down);
    let cloth = cloth_begin_with(size.x, size.y, cut, ClothOptions(0u, true), ctx);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        let position = vec3f(0.0, 0.0, separation * f32(p));
        cloth_store(cloth, p, ParticleState_3d(position, vec3f(0.0)), p == 0u || both);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, vec3f(0.0), 0.5);
    }
    cloth_relax_xpbd(cloth, ClothMaterial(2.0, 1.0, 0.0, 0.0, strength), 0.5, ctx);
    let pair = Pair(
        distance(cloth_solved(cloth, 0u), cloth_solved(cloth, 1u)),
        vec2u(cloth_tears(cloth, 0u), cloth_tears(cloth, 1u)),
    );
    cloth_end(cloth, ctx);
    return pair;
}

// The strip is 2 long and 0.25 wide at rest. Each point represents the full
// strip area, so its mass is 2 × 2 × 0.25 = 1.
//
// Starting 3 apart stretches the link by 1. Only the free point moves. The XPBD
// multiplier has magnitude 1 / (1 + 1 / 0.5²) = 0.2. With unit mass the point
// moves back 0.2, leaving a gap of 2.8. The pull is 0.2 / 0.5² = 0.8, or
// 0.8 / 0.25 = 3.2 per unit width. The link breaks at strength 3.1 and holds
// at 3.3. Both cases give the same gap because the link pulls as it breaks.
//
// Starting 1 apart reverses the correction. The gap grows by 0.2 to 1.2.
// Compression cannot tear the strip even at zero strength. Two pins keep the
// gap at 3 and give zero solver force, so their link also holds.
fn pair_breaks(cut: ClothCut, down: bool, mark: u32, ctx: WorkgroupContext) -> vec4<bool> {
    let weak = solve_pair(cut, down, 3.0, false, 3.1, ctx);
    let strong = solve_pair(cut, down, 3.0, false, 3.3, ctx);
    let squeezed = solve_pair(cut, down, 1.0, false, 0.0, ctx);
    let pinned = solve_pair(cut, down, 3.0, true, 0.0, ctx);
    return vec4(
        all(weak.tears == vec2u(mark, 0u)) && approx_eq_abs_f32(weak.gap, 2.8, 1e-6),
        all(strong.tears == vec2u(0u)) && approx_eq_abs_f32(strong.gap, 2.8, 1e-6),
        all(squeezed.tears == vec2u(0u)) && approx_eq_abs_f32(squeezed.gap, 1.2, 1e-6),
        all(pinned.tears == vec2u(0u)) && pinned.gap == 3.0,
    );
}

@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 15u)
fn test_cloth_link_to_next_column_breaks(ctx: WorkgroupContext) -> vec4<bool> {
    return pair_breaks(cloth_rectangle(vec2f(2.0, 0.25)), false, 1u, ctx);
}

@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 15u)
fn test_cloth_link_to_next_row_breaks(ctx: WorkgroupContext) -> vec4<bool> {
    return pair_breaks(cloth_rectangle(vec2f(0.25, 2.0)), true, 2u, ctx);
}

// Shift the last row sideways by 1. The slanted sides now measure about
// sqrt(1.0625) = 1.03, but the perpendicular width stays 0.25. The threshold
// should still be 3.2. Using the side length would give 0.8 / 1.03 ≈ 0.78.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 15u)
fn test_cloth_slanted_link_breaks(ctx: WorkgroupContext) -> vec4<bool> {
    let cut = cloth_cut(vec2f(0.0), vec2f(2.0, 0.0), vec2f(1.0, 0.25), vec2f(3.0, 0.25));
    return pair_breaks(cut, false, 1u, ctx);
}

// The strip narrows from 0.5 to 0.25 over a horizontal distance of 2. Each
// of the three points represents a cell 1 across. Sample the height at 1/4,
// 1/2 and 3/4 of the strip to get areas of 0.4375, 0.375 and 0.3125.
//
// Pin the middle point. At mass per unit area 2, the free ends have masses
// 0.875 and 0.625. To estimate the pull, take each rest length as 1. Each
// end starts 2 from the pin, an excess of 1. With compliance 1 and a step of
// 0.5, the approximate forces are
//
//     (1 / (1 / 0.875 + 4)) / 0.25 = 0.77778
//     (1 / (1 / 0.625 + 4)) / 0.25 = 0.71429
//
// Average the areas at each link's ends to get 0.40625 and 0.34375. The
// single row follows the sloping edge, so the actual rest length is
// L = sqrt(1 + 0.0625²). Multiply each estimated force by 2 - L and divide
// each mean area by L to get the width. Force divided by width gives 1.9145
// and 2.0779. Only the second exceeds strength 2. Using just the starting
// area would break neither link, and using just the ending area would break both.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 22u)
fn test_cloth_tapered_links_break(ctx: WorkgroupContext) -> vec2<bool> {
    let cut = cloth_cut(vec2f(0.0, -0.25), vec2f(2.0, -0.125), vec2f(0.0, 0.25), vec2f(2.0, 0.125));
    let cloth = cloth_begin_with(3u, 1u, cut, ClothOptions(0u, true), ctx);
    for (var p = ctx.index; p < 3u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(2.0 * f32(p), 0.0, 0.0), vec3f(0.0)), p == 1u);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 3u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, vec3f(0.0), 0.5);
    }
    // Give the link spanning the strip high compliance so it barely resists bending.
    cloth_relax_xpbd(cloth, ClothMaterial(2.0, 1.0, 0.0, 1e9, 2.0), 0.5, ctx);
    let holds = cloth_tears(cloth, 0u) == 0u;
    let breaks = cloth_tears(cloth, 1u) == 1u;
    cloth_end(cloth, ctx);
    return vec2(holds, breaks);
}

// Start the points from `pair_breaks` at a gap of 3 and write `word` at point 0.
// Also try writes past the end. Read back point 0 and the out-of-range point 2.
fn solve_marked_pair(tears: bool, word: u32, ctx: WorkgroupContext) -> Pair {
    let options = ClothOptions(0u, tears);
    let cloth = cloth_begin_with(2u, 1u, cloth_rectangle(vec2f(2.0, 0.25)), options, ctx);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(3.0 * f32(p), 0.0, 0.0), vec3f(0.0)), p == 0u);
        cloth_store_tears(cloth, p, select(0u, word, p == 0u));
        cloth_store_tears(cloth, p + 2u, 0xffffffffu);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, vec3f(0.0), 0.5);
    }
    let strength = select(0.0, 100.0, tears);
    cloth_relax_xpbd(cloth, ClothMaterial(2.0, 1.0, 0.0, 0.0, strength), 0.5, ctx);
    let pair = Pair(
        distance(cloth_solved(cloth, 0u), cloth_solved(cloth, 1u)),
        vec2u(cloth_tears(cloth, 0u), cloth_tears(cloth, 2u)),
    );
    cloth_end(cloth, ctx);
    return pair;
}

// A cut towards the next column leaves the gap at 3. A mark towards the next
// row survives even though there is no such row. The intact link pulls the
// points to 2.8 as in `pair_breaks`.
//
// With tearing off, the link still pulls at zero strength and reads return
// zero. Writes past the end should have no effect in any case.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 15u)
fn test_cloth_stored_cuts(ctx: WorkgroupContext) -> vec3<bool> {
    let cut = solve_marked_pair(true, 1u, ctx);
    let other = solve_marked_pair(true, 2u, ctx);
    let plain = solve_marked_pair(false, 1u, ctx);
    return vec3(
        cut.gap == 3.0 && all(cut.tears == vec2u(1u, 0u)),
        approx_eq_abs_f32(other.gap, 2.8, 1e-6) && all(other.tears == vec2u(2u, 0u)),
        approx_eq_abs_f32(plain.gap, 2.8, 1e-6) && all(plain.tears == vec2u(0u)),
    );
}

// With tearing off, even a link of zero strength must hold and leave the pin flags
// alone. Pin only the second point and stretch the link from 2 to 3. As in
// `pair_breaks`, it pulls the free point back by 0.2, leaving a gap of 2.8.
//
// The sheet has 12 words for motion and 1 for pin flags.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 13u)
fn test_cloth_without_tearing_keeps_its_pins(ctx: WorkgroupContext) -> vec3<bool> {
    let cloth = cloth_begin_with(2u, 1u, cloth_rectangle(vec2f(2.0, 0.25)), ClothOptions(0u, false), ctx);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(3.0 * f32(p), 0.0, 0.0), vec3f(0.0)), p == 1u);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, vec3f(0.0), 0.5);
    }
    cloth_relax_xpbd(cloth, ClothMaterial(2.0, 1.0, 0.0, 0.0, 0.0), 0.5, ctx);
    let gap = distance(cloth_solved(cloth, 0u), cloth_solved(cloth, 1u));
    let free = !cloth_pinned(cloth, 0u);
    let held = cloth_pinned(cloth, 1u);
    cloth_end(cloth, ctx);
    return vec3(approx_eq_abs_f32(gap, 2.8, 1e-6), free, held);
}

// Shift the bottom row of two unit squares sideways and apply `mark` at `point`.
// Report the two diagonals of the left cell first, then those of the right.
//
//     0 - 1 - 2
//     |   |   |
//     3 - 4 - 5
//
// Each outer corner belongs to just one diagonal. The shift stretches one
// diagonal in each cell and compresses the other. Either correction moves its
// corner by more than 1e-3 (return 1). With compliance 1e9, the other links
// move it by less than 1e-6 (return 0). Return 2 for an ambiguous result.
fn diagonals_act(point: u32, mark: u32, ctx: WorkgroupContext) -> vec4u {
    let cloth = cloth_begin_with(3u, 2u, cloth_rectangle(vec2f(2.0, 1.0)), ClothOptions(0u, true), ctx);
    for (var p = ctx.index; p < 6u; p += WORKGROUP_SIZE) {
        let row = f32(p / 3u);
        cloth_store(cloth, p, ParticleState_3d(vec3f(f32(p % 3u) + 0.5 * row, row, 0.0), vec3f(0.0)), false);
        cloth_store_tears(cloth, p, select(0u, mark, p == point));
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 6u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, vec3f(0.0), 0.5);
    }
    cloth_relax_xpbd(cloth, ClothMaterial(1.0, 1e9, 0.0, 1e9, 1e9), 0.5, ctx);

    // Compare each outer corner with its starting position, left cell first.
    let corners = array<u32, 4>(0u, 3u, 2u, 5u);
    var moved = vec4f(0.0);
    for (var i = 0u; i < 4u; i++) {
        moved[i] = distance(cloth_solved(cloth, corners[i]), cloth_load(cloth, corners[i]).position);
    }
    cloth_end(cloth, ctx);
    return select(select(vec4u(2u), vec4u(0u), moved < vec4f(1e-6)), vec4u(1u), moved > vec4f(1e-3));
}

// Cutting a side disables both diagonals in every cell sharing that side.
// Only the middle edge belongs to both cells. All four diagonals should act
// on intact cloth or when a mark points off the grid.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 43u)
fn test_cloth_cut_stops_diagonals(ctx: WorkgroupContext) -> vec4<bool> {
    let all_act = vec4u(1u);
    let whole = all(diagonals_act(0u, 0u, ctx) == all_act)
        && all(diagonals_act(2u, 1u, ctx) == all_act)
        && all(diagonals_act(4u, 2u, ctx) == all_act);

    // Cut each outside edge of the left cell in turn. Only the right cell acts.
    let right_acts = vec4u(0u, 0u, 1u, 1u);
    let left_cut = all(diagonals_act(0u, 1u, ctx) == right_acts)
        && all(diagonals_act(0u, 2u, ctx) == right_acts)
        && all(diagonals_act(3u, 1u, ctx) == right_acts);

    // Repeat on the right. Only the left cell's diagonals should act.
    let left_acts = vec4u(1u, 1u, 0u, 0u);
    let right_cut = all(diagonals_act(1u, 1u, ctx) == left_acts)
        && all(diagonals_act(2u, 2u, ctx) == left_acts)
        && all(diagonals_act(4u, 1u, ctx) == left_acts);

    let middle_cut = all(diagonals_act(1u, 2u, ctx) == vec4u(0u));
    return vec4(whole, left_cut, right_cut, middle_cut);
}

// Stretch four points to 1.3 times their original spacing along a row or,
// for `down`, a column. Cut just after `point`. The outer points show whether
// the bending links from 0 to 2 and from 1 to 3 still pull.
fn bends_act(down: bool, point: u32, ctx: WorkgroupContext) -> vec2u {
    let size = select(vec2u(4u, 1u), vec2u(1u, 4u), down);
    let flat = select(vec2f(3.0, 1.0), vec2f(1.0, 3.0), down);
    let cloth = cloth_begin_with(size.x, size.y, cloth_rectangle(flat), ClothOptions(0u, true), ctx);
    for (var p = ctx.index; p < 4u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(1.3 * f32(p), 0.0, 0.0), vec3f(0.0)), false);
        cloth_store_tears(cloth, p, select(0u, select(1u, 2u, down), p == point));
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 4u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, vec3f(0.0), 0.5);
    }
    cloth_relax_xpbd(cloth, ClothMaterial(1.0, 1e9, 1e9, 0.0, 1e9), 0.5, ctx);
    let first = distance(cloth_solved(cloth, 0u), cloth_load(cloth, 0u).position);
    let last = distance(cloth_solved(cloth, 3u), cloth_load(cloth, 3u).position);
    cloth_end(cloth, ctx);

    // Each active link spans 2 × 1.3 instead of 2. Equal masses split the
    // excess of 0.6 evenly, so each end moves 0.3.
    // Return 2 for any other distance.
    let moved = vec2f(first, last);
    return select(select(vec2u(2u), vec2u(0u), moved < vec2f(1e-6)), vec2u(1u), abs(moved - 0.3) < vec2f(1e-6));
}

// The first and last cuts each cross one bending link. The middle cut crosses
// both. The strip has only three sides, so a mark at the last point crosses none.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 29u)
fn test_cloth_cut_stops_bending(ctx: WorkgroupContext) -> vec4<bool> {
    var first = true;
    var middle = true;
    var last = true;
    var none = true;
    for (var turn = 0u; turn < 2u; turn++) {
        let down = turn == 1u;
        first &= all(bends_act(down, 0u, ctx) == vec2u(0u, 1u));
        middle &= all(bends_act(down, 1u, ctx) == vec2u(0u, 0u));
        last &= all(bends_act(down, 2u, ctx) == vec2u(1u, 0u));
        none &= all(bends_act(down, 3u, ctx) == vec2u(1u, 1u));
    }
    return vec4(first, middle, last, none);
}

struct Dropped {
    // Count of consecutive breaks from the top, or 99 for an unexpected pattern.
    broken: u32,
    // Mean fall of the four free points measured from the end of the trial step.
    drop: f32,
}

// Pin the top of a column of five points spaced 0.1 apart. Let drag settle
// the strip, then test `strength` for one step. Restore high strength and
// follow the strip for nine more steps without drag.
fn hang_strip(strength: f32, ctx: WorkgroupContext) -> Dropped {
    let dt = 0.01;
    var cloth = cloth_begin_with(1u, 5u, cloth_rectangle(vec2f(0.1, 0.4)), ClothOptions(0u, true), ctx);
    for (var p = ctx.index; p < 5u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(0.0, -0.1 * f32(p), 0.0), vec3f(0.0)), p == 0u);
    }
    cloth_share_pins(cloth, ctx);

    let settle = 600u;
    var before = 0.0;
    for (var step = 0u; step < settle + 10u; step++) {
        let slowed = select(1.0, 0.8, step < settle);
        for (var p = ctx.index; p < 5u; p += WORKGROUP_SIZE) {
            cloth_predict(cloth, p, slowed * cloth_load(cloth, p).velocity + vec3f(0.0, -9.8 * dt, 0.0), dt);
        }
        let holds = select(1e6, strength, step == settle);
        cloth_relax_xpbd(cloth, ClothMaterial(1.0, 1e-3, 1e3, 1e3, holds), dt, ctx);
        cloth = finish_step(cloth, dt, ctx);
        if step == settle {
            before = mean_height(cloth);
            workgroupBarrier();
        }
    }

    // Reject any break below an intact link or in the wrong direction.
    var dropped = Dropped(0u, before - mean_height(cloth));
    for (var p = 0u; p < 5u; p++) {
        let word = cloth_tears(cloth, p);
        if word == 2u && dropped.broken == p {
            dropped.broken++;
        } else if word != 0u {
            dropped.broken = 99u;
        }
    }
    cloth_end(cloth, ctx);
    return dropped;
}

fn mean_height(cloth: Cloth) -> f32 {
    var sum = 0.0;
    for (var p = 1u; p < 5u; p++) {
        sum += cloth_load(cloth, p).position.y;
    }
    return 0.25 * sum;
}

// Each point has mass 1 × 0.1 × 0.1 = 0.01 and weighs 0.098. At rest the
// links support 4, 3, 2 and 1 points from top to bottom. Divide those multiples
// of 0.098 by the width 0.1 to get pulls per unit width of 3.92, 2.94, 1.96
// and 0.98. Strength 4.0 holds all four links. At 3.84 or 3.0 only the top
// one breaks. At 2.88 the top two break.
//
// The intact strip should stay at rest. When the top link breaks, internal
// forces cancel across the four free points. Gravity adds 9.8 × 0.01 to
// their mean downward speed each step. Starting from rest, their mean drop
// over nine steps is 9.8 × 0.01² × (1 + 2 + ... + 9) = 0.0441.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 36u)
fn test_cloth_strip_breaks_under_its_own_weight(ctx: WorkgroupContext) -> vec4<bool> {
    let whole = hang_strip(4.0, ctx);
    let high = hang_strip(3.84, ctx);
    let low = hang_strip(3.0, ctx);
    let two = hang_strip(2.88, ctx);
    return vec4(
        whole.broken == 0u && approx_eq_abs_f32(whole.drop, 0.0, 1e-5),
        high.broken == 1u && approx_eq_abs_f32(high.drop, 0.0441, 1e-5),
        low.broken == 1u && approx_eq_abs_f32(low.drop, 0.0441, 1e-5),
        two.broken == 2u,
    );
}

// Pin the first of two points. At zero strength the stretched link breaks
// on the first step, pulling the pin along x with force 0.8 as in `pair_breaks`.
// Gravity on the pin's mass of 1 adds a downward force of 9.8. In the second
// step the gap widens, but only the downward force should remain.
//
// The sheet needs 15 words. Recording one pull adds 1 + 3 + 1 for the pin
// count, force and time. Reserve 3 guard words before and 2 after the sheet
// to fill all 25 words. Check that none of the guards changed.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 25u)
fn test_cloth_broken_link_stops_pulling(ctx: WorkgroupContext) -> vec4<bool> {
    let before = scratch_acquire(3u, ctx);
    let options = ClothOptions(1u, true);
    var cloth = cloth_begin_with(2u, 1u, cloth_rectangle(vec2f(2.0, 0.25)), options, ctx);
    let after = scratch_acquire(2u, ctx);
    let created = allocation_ok(before) && cloth_ok(cloth) && allocation_ok(after);
    if created && ctx.index == 0u {
        for (var i = 0u; i < 3u; i++) {
            scratch[before.first + i] = 11u + i;
        }
        scratch[after.first] = 14u;
        scratch[after.first + 1u] = 15u;
    }

    let material = ClothMaterial(2.0, 1.0, 0.0, 0.0, 0.0);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(3.0 * f32(p), 0.0, 0.0), vec3f(0.0)), p == 0u);
    }
    cloth_share_pins(cloth, ctx);

    // Apply gravity only at the fixed pin so the free point moves along x.
    var pulls = array<vec3f, 2>();
    for (var step = 0u; step < 2u; step++) {
        for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
            cloth_predict(cloth, p, select(vec3f(1.0, 0.0, 0.0) * f32(step), vec3f(0.0, -4.9, 0.0), p == 0u), 0.5);
        }
        cloth_relax_xpbd(cloth, material, 0.5, ctx);
        pulls[step] = cloth_pull(cloth, material, 0u);
        workgroupBarrier();
        cloth = finish_step(cloth, 0.5, ctx);
        cloth_restart_pull(cloth, ctx);
    }

    var guarded = false;
    if created {
        guarded = scratch[before.first] == 11u && scratch[before.first + 1u] == 12u && scratch[before.first + 2u] == 13u
            && scratch[after.first] == 14u && scratch[after.first + 1u] == 15u;
    }
    _ = scratch_release(after, ctx);
    cloth_end(cloth, ctx);
    _ = scratch_release(before, ctx);
    return vec4(
        created,
        approx_eq_abs_vec3f(pulls[0], vec3f(0.8, -9.8, 0.0), 2e-6),
        approx_eq_abs_vec3f(pulls[1], vec3f(0.0, -9.8, 0.0), 2e-6),
        guarded,
    );
}

const side = 12u;
const notch_row = 5u;

struct Pulled {
    // Number of links that broke after the initial notch was cut.
    broken: u32,
    // Bit `i` marks a cut to the next row in column `i` within one row of the notch.
    columns: u32,
    // Average displacement along y of the points in the pulled row.
    stretch: f32,
    // Displacement along y of the last point in the pulled row.
    last_column: f32,
}

// Pin the first row of a square sheet of width 1 and strength 60. Starting at
// the left edge, cut `notch` links from `notch_row` to the row below. Give points
// in column `seam` and beyond 6 times the usual strength.
//
// Increase the pull on each point in the last row to `load` times the point
// spacing over 0.25 seconds. Hold that force for another 0.25 seconds.
fn pull_sheet(load: f32, notch: u32, seam: u32, ctx: WorkgroupContext) -> Pulled {
    let dt = 1.0 / 1200.0;
    let steps = 600u;
    let material = ClothMaterial(0.8, 1e-3, 1e-2, 1e-1, 60.0);
    let count = side * side;
    var cloth = cloth_begin_with(side, side, cloth_rectangle(vec2f(1.0)), ClothOptions(0u, true), ctx);
    for (var p = ctx.index; p < count; p += WORKGROUP_SIZE) {
        let start = vec3f(cloth_flat_position(cloth, p), 0.0);
        cloth_store(cloth, p, ParticleState_3d(start, vec3f(0.0)), p < side);
        var tears = select(0u, 2u, p / side == notch_row && p % side < notch);
        if p % side >= seam {
            tears = cloth_tears_reinforced(tears, 6.0);
        }
        cloth_store_tears(cloth, p, tears);
    }
    cloth_share_pins(cloth, ctx);

    for (var step = 0u; step < steps; step++) {
        let force = load / f32(side - 1u) * min(f32(step + 1u) / f32(steps / 2u), 1.0);
        for (var p = ctx.index; p < count; p += WORKGROUP_SIZE) {
            var velocity = cloth_load(cloth, p).velocity * exp(-10.0 * dt);
            if p / side == side - 1u {
                velocity.y += force / cloth_mass(cloth, material, p) * dt;
            }
            cloth_predict(cloth, p, velocity, dt);
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        cloth = finish_step(cloth, dt, ctx);
    }

    // Count all broken links, including the notch that we subtract at the end.
    // Record columns where a cut starts on the notch row or either adjacent row
    // and runs to the row below.
    var result = Pulled(0u, 0u, 0.0, cloth_load(cloth, count - 1u).position.y - 1.0);
    for (var column = 0u; column < side; column++) {
        for (var row = 0u; row < side; row++) {
            let cuts = cloth_tears(cloth, row * side + column) & 3u;
            result.broken += countOneBits(cuts);
            if cuts >= 2u && row + 1u >= notch_row && row <= notch_row + 1u {
                result.columns |= 1u << column;
            }
        }
        result.stretch += (cloth_load(cloth, count - side + column).position.y - 1.0) / f32(side);
    }
    result.broken -= notch;
    cloth_end(cloth, ctx);
    return result;
}

// At a pull of 10 per unit width, each column carries about 10 times its
// spacing. With compliance 1e-3 per link, the fractional stretch is about
// 10 × 1e-3 = 1%. This load is well below strength 60. The notch should stay put.
//
// A pull of 35 should stretch intact cloth by about 3.5% without breaking it.
// The same pull concentrates at the tip of a notch. Look for breaks across
// the sheet near that row and much greater travel of the pulled edge.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1013u)
fn test_cloth_notch_grows_only_under_a_heavy_pull(ctx: WorkgroupContext) -> vec4<bool> {
    let light = pull_sheet(10.0, 3u, side, ctx);
    let whole = pull_sheet(35.0, 0u, side, ctx);
    let ripped = pull_sheet(35.0, 3u, side, ctx);
    return vec4(
        light.broken == 0u && light.stretch > 0.008 && light.stretch < 0.03,
        whole.broken == 0u && whole.stretch > 0.028,
        ripped.columns == 0xfffu,
        ripped.stretch > 0.2,
    );
}

// Reinforce the last 4 of 12 columns. At 6 times the usual strength, they can
// carry 6 × 60 = 360 per unit width. If they share the pull of all 12 columns
// evenly, they carry 35 × 12 / 4 = 105 per unit width. With compliance 1e-3,
// that suggests about 10% stretch. Allow the far corner to move between 0.03
// and 0.2 on a sheet of height 1 because the load can shift as the sheet rips.
//
// Expect the rip to cross columns 0 to 7 and stop at the seam. That sets the
// lowest 8 bits (0xff), with 5 new cuts beyond the 3 in the notch. The pull
// continues on the flap below. The links from column 7 to column 8 have one
// unreinforced end, so the rip can turn down the seam. One break in each of
// the 6 rows below the notch gives 5 + 6 = 11 new cuts in all.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 1013u)
fn test_cloth_strong_seam_stops_a_rip(ctx: WorkgroupContext) -> vec3<bool> {
    let held = pull_sheet(35.0, 3u, 8u, ctx);
    return vec3(held.columns == 0xffu, held.broken == 11u, held.last_column > 0.03 && held.last_column < 0.2);
}

// Multiply each scale by 16 to get the value stored in bits 8 to 15. For 2
// that gives 32 (0x20), and for 0.5 it gives 8 (0x08). Replace the old scale
// and keep the cut bits, giving 0x2003 and 0x0801. Rounding 1.03 to 16/16
// gives 0x1000. Clamping 0 and 100 to 1/16 and 255/16 gives 0x0100 and 0xff00.
@expects(array<u32, 5>(0x2003u, 0x0801u, 0x1000u, 0x0100u, 0xff00u))
fn test_cloth_tears_reinforced() -> array<u32, 5> {
    return array<u32, 5>(
        cloth_tears_reinforced(3u, 2.0),
        cloth_tears_reinforced(0xff01u, 0.5),
        cloth_tears_reinforced(0u, 1.03),
        cloth_tears_reinforced(0u, 0.0),
        cloth_tears_reinforced(0u, 100.0),
    );
}

// Use the stretched link from `pair_breaks`, which pulls with 3.2 per unit width.
// Store `first` and `second` at its ends and read back the first end after one step.
fn reinforced_pair(first: u32, second: u32, strength: f32, ctx: WorkgroupContext) -> u32 {
    let cloth = cloth_begin_with(2u, 1u, cloth_rectangle(vec2f(2.0, 0.25)), ClothOptions(0u, true), ctx);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_store(cloth, p, ParticleState_3d(vec3f(3.0 * f32(p), 0.0, 0.0), vec3f(0.0)), p == 0u);
        cloth_store_tears(cloth, p, select(first, second, p == 1u));
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 2u; p += WORKGROUP_SIZE) {
        cloth_predict(cloth, p, vec3f(0.0), 0.5);
    }
    cloth_relax_xpbd(cloth, ClothMaterial(2.0, 1.0, 0.0, 0.0, strength), 0.5, ctx);
    let tears = cloth_tears(cloth, 0u);
    cloth_end(cloth, ctx);
    return tears;
}

// The link breaks when its pull of 3.2 per unit width exceeds the base strength
// times the smaller scale. Doubling both ends (0x2000) puts the base strength
// threshold at 3.2 / 2 = 1.6. Halving both (0x0800) gives 3.2 / 0.5 = 6.4.
// Doubling just one end leaves the threshold at 3.2 whichever end is stronger.
// Test just below and above each threshold. A break sets bit 0 and keeps the scale.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 15u)
fn test_cloth_strength_scale(ctx: WorkgroupContext) -> vec4<bool> {
    return vec4(
        reinforced_pair(0x2000u, 0x2000u, 1.55, ctx) == 0x2001u && reinforced_pair(0x2000u, 0x2000u, 1.65, ctx) == 0x2000u,
        reinforced_pair(0x0800u, 0x0800u, 6.3, ctx) == 0x0801u && reinforced_pair(0x0800u, 0x0800u, 6.5, ctx) == 0x0800u,
        reinforced_pair(0x2000u, 0u, 3.1, ctx) == 0x2001u && reinforced_pair(0x2000u, 0u, 3.3, ctx) == 0x2000u,
        reinforced_pair(0u, 0x2000u, 3.1, ctx) == 1u && reinforced_pair(0u, 0x2000u, 3.3, ctx) == 0u,
    );
}

// Fold a sheet of 4 by 3 points between columns 1 and 2. The first two columns
// lie flat, so their normal is x cross z = -y. The last two stand upright,
// giving y cross z = x. Swapping rows and columns with `down` reverses the
// order of the cross product and the sign of each normal.
//
// The outer columns see only their own side of the fold. Beside the fold,
// an intact link mixes the two directions, so the normal should differ from
// that side's normal. Cutting the link should restore the side's own normal.
fn folded_normals(down: bool, is_cut: bool, ctx: WorkgroupContext) -> vec2<bool> {
    let size = select(vec2u(4u, 3u), vec2u(3u, 4u), down);
    let cloth = cloth_begin_with(size.x, size.y, cloth_rectangle(vec2f(1.0)), ClothOptions(0u, true), ctx);
    for (var p = ctx.index; p < 12u; p += WORKGROUP_SIZE) {
        let place = vec2u(p % size.x, p / size.x);
        let across = select(place.x, place.y, down);
        let along = f32(select(place.y, place.x, down));
        let position = select(vec3f(f32(across), 0.0, along), vec3f(1.5, f32(across) - 1.5, along), across >= 2u);
        cloth_store(cloth, p, ParticleState_3d(position, vec3f(0.0)), false);
        cloth_store_tears(cloth, p, select(0u, select(1u, 2u, down), is_cut && across == 1u));
    }
    cloth_share_pins(cloth, ctx);
    var outer = true;
    var beside = true;
    let direction = select(1.0, -1.0, down);
    for (var p = 0u; p < 12u; p++) {
        let across = select(p % size.x, p / size.x, down);
        let own = direction * select(vec3f(0.0, -1.0, 0.0), vec3f(1.0, 0.0, 0.0), across >= 2u);
        let matches = approx_eq_abs_vec3f(cloth_normal(cloth, p), own, 1e-6);
        if across == 0u || across == 3u {
            outer &= matches;
        } else {
            beside &= matches == is_cut;
        }
    }
    cloth_end(cloth, ctx);
    return vec2(outer, beside);
}

@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 85u)
fn test_cloth_normal_beside_a_cut(ctx: WorkgroupContext) -> vec4<bool> {
    return vec4(
        all(folded_normals(false, true, ctx)),
        all(folded_normals(true, true, ctx)),
        all(folded_normals(false, false, ctx)),
        all(folded_normals(true, false, ctx)),
    );
}

// On a flat sheet of 3 by 3 points, disconnect the centre from both neighbours
// in its row, then try both neighbours in its column instead. Either case leaves
// one direction zero, so the cross product is zero. With only one link cut,
// the row still runs along x and the column along z, giving x cross z = -y.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 64u)
fn test_cloth_normal_of_a_loose_point(ctx: WorkgroupContext) -> vec3<bool> {
    // Cut from point 3 or 1 towards the centre (4) and from 4 to the other side.
    // In the last case both marks cut the same link from 4 to the right.
    let marks = array<vec3u, 3>(vec3u(3u, 1u, 1u), vec3u(1u, 2u, 2u), vec3u(4u, 1u, 1u));
    var normals = array<vec3f, 3>();
    for (var i = 0u; i < 3u; i++) {
        let cloth = cloth_begin_with(3u, 3u, cloth_rectangle(vec2f(1.0)), ClothOptions(0u, true), ctx);
        for (var p = ctx.index; p < 9u; p += WORKGROUP_SIZE) {
            let position = vec3f(f32(p % 3u), 0.0, f32(p / 3u));
            cloth_store(cloth, p, ParticleState_3d(position, vec3f(0.0)), false);
            let first = select(0u, marks[i].y, p == marks[i].x);
            cloth_store_tears(cloth, p, first | select(0u, marks[i].z, p == 4u));
        }
        cloth_share_pins(cloth, ctx);
        normals[i] = cloth_normal(cloth, 4u);
        cloth_end(cloth, ctx);
    }
    return vec3(
        all(normals[0] == vec3f(0.0)),
        all(normals[1] == vec3f(0.0)),
        approx_eq_abs_vec3f(normals[2], vec3f(0.0, -1.0, 0.0), 1e-6),
    );
}

// Fold a sheet of 6 by 2 points back over itself. In the first row, points
// 0 to 2 run along x at height 0. Points 3 to 5 run back at height 0.5.
// The spacing along x is 1. Points 6 to 11 repeat the row at z = 1.
//
//     height 0.5    5 - 4 - 3
//                           |
//     height 0      0 - 1 - 2
//
// Move the ball from `start` to `end`. Only points `lower` and `upper` should
// gain the cut bits in `mark`. Use an index outside the sheet for a layer
// that should stay intact.
fn punctures(
    start: vec3f,
    end: vec3f,
    radius: f32,
    lower: u32,
    upper: u32,
    mark: u32,
    ctx: WorkgroupContext,
) -> bool {
    let cloth = cloth_begin_with(6u, 2u, cloth_rectangle(vec2f(5.0, 1.0)), ClothOptions(0u, true), ctx);
    for (var p = ctx.index; p < 12u; p += WORKGROUP_SIZE) {
        let column = p % 6u;
        let x = f32(select(column, 5u - column, column >= 3u));
        let position = vec3f(x, select(0.0, 0.5, column >= 3u), f32(p / 6u));
        cloth_store(cloth, p, ParticleState_3d(position, vec3f(0.0)), false);

        // A scale of 2 takes 32 sixteenths (0x2000). A cut must preserve it.
        cloth_store_tears(cloth, p, 0x2000u);
    }
    cloth_share_pins(cloth, ctx);
    for (var p = ctx.index; p < 16u; p += WORKGROUP_SIZE) {
        cloth_puncture(cloth, p, start, end, radius);
    }
    workgroupBarrier();
    var exact = true;
    for (var p = 0u; p < 12u; p++) {
        exact &= cloth_tears(cloth, p) == (0x2000u | select(0u, mark, p == lower || p == upper));
    }
    cloth_end(cloth, ctx);
    return exact;
}

// Drop the ball at x = 0.5 and z = 0.1. The links from 0 to 1 and from 4 to 5
// both span that x at z = 0, so the path passes 0.1 from each. Every other
// link is at least 0.5 away.
//
// - A radius of 0.12 reaches both layers. A radius of 0.08 reaches neither.
// - Stop at height 0.3 to hit only the upper layer. The lower layer is still
//   0.3 below the centre, beyond the radius of 0.12.
// - A stationary ball at x = 1 halfway between rows sits on the lower link
//   from 1 to 7. The upper layer is 0.5 away, beyond the radius of 0.3.
//
// The downward paths cut across columns (mask 1) when they hit. The stationary
// ball cuts between rows (mask 2).
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 85u)
fn test_cloth_puncture(ctx: WorkgroupContext) -> vec4<bool> {
    let above = vec3f(0.5, 3.0, 0.1);
    let below = vec3f(0.5, -1.0, 0.1);
    let none = 99u;
    let still = vec3f(1.0, 0.0, 0.5);
    return vec4(
        punctures(above, below, 0.12, 0u, 4u, 1u, ctx),
        punctures(above, below, 0.08, none, none, 1u, ctx),
        punctures(above, vec3f(0.5, 0.3, 0.1), 0.12, none, 4u, 1u, ctx),
        punctures(still, still, 0.3, 1u, none, 2u, ctx),
    );
}

// Read the flags clockwise from the top. The top left point stores the top
// (mask 1) and left (mask 2) cuts. The top right stores the right cut (mask 2)
// and the bottom left stores the bottom cut (mask 1). In the last case both
// marks point out of the cell, so all flags stay false even with scales set.
@expects(array<bool, 5>(true, true, true, true, true))
fn test_cloth_cell_cuts() -> array<bool, 5> {
    return array<bool, 5>(
        all(cloth_cell_cuts(1u, 0u, 0u) == vec4(true, false, false, false)),
        all(cloth_cell_cuts(0u, 2u, 0u) == vec4(false, true, false, false)),
        all(cloth_cell_cuts(0u, 0u, 1u) == vec4(false, false, true, false)),
        all(cloth_cell_cuts(2u, 0u, 0u) == vec4(false, false, false, true)),
        !any(cloth_cell_cuts(0xff00u, 0xff01u, 0xff02u)),
    );
}
