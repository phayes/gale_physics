// Each rope point needs its own invocation. Smaller workgroups return true
// without checking a rope that does not fit. Only
// larger groups cover those cases.

import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
import gale_physics::effects::rope::{
    RopeMaterial,
    rope_begin,
    rope_end,
    rope_load,
    rope_ok,
    rope_relax_xpbd,
    rope_share_masses,
    rope_store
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

// An uneven zigzag makes every link and bend need a correction.
fn zigzag(point: u32) -> vec3f {
    let i = f32(point);
    return vec3f(0.3 * i, 0.1 * f32(point % 2u), 0.05 * i * i);
}

// The first point is pinned and the others get lighter along the rope.
fn zigzag_inverse_mass(point: u32) -> f32 {
    return f32(point);
}

const zigzag_material = RopeMaterial(0.25, 0.5, 2.0);
const zigzag_dt = 0.5;

// A double-precision reference program solves links 0-1, 2-3, 1-2 and 3-4 in
// that order, then bends starting at 0, 1 and 2. For each constraint it
// minimizes the sum of stored energy and |movement|^2 / (2 * inverse_mass *
// dt^2). These are the positions after one pass.
fn zigzag_reference(point: u32) -> vec3f {
    switch point {
        case 0u: { return vec3f(0.0); }
        case 1u: { return vec3f(0.29828726, 0.06283986, 0.06283508); }
        case 2u: { return vec3f(0.60001749, 0.05761633, 0.22071354); }
        case 3u: { return vec3f(0.88223736, 0.05047059, 0.45828953); }
        default: { return vec3f(1.13350995, 0.02755602, 0.70408886); }
    }
}

// Every point must match the reference. The solve must have moved the free points, and
// the pinned one must keep its exact position. Invocations past the end load zero.
@expects(true)
fn test_rope_relax_matches_sequential_solve(ctx: WorkgroupContext) -> bool {
    let rope = rope_begin(min(5u, WORKGROUP_SIZE), ctx);
    let masses = rope_share_masses(rope, zigzag_inverse_mass(ctx.index), ctx);
    rope_store(rope, ctx.index, zigzag(ctx.index));
    rope_relax_xpbd(rope, masses, zigzag_material, zigzag_dt, ctx);
    let solved = rope_load(rope, ctx.index);
    let created = rope_ok(rope);
    rope_end(rope, ctx);

    if WORKGROUP_SIZE < 5u {
        return true;
    }
    if ctx.index >= 5u {
        return created && all(solved == vec3f(0.0));
    }
    let moved = distance(solved, zigzag(ctx.index)) > 1e-3;
    return created && approx_eq_abs_vec3f(solved, zigzag_reference(ctx.index), 1e-6) && moved == (ctx.index > 0u);
}

// Give up to 5 points inverse masses 10, 11, 12 and so on. Each invocation must
// read its own inverse mass and the next two, with zero for every index beyond
// the rope. An invocation without a point must get three zeros. Nonzero words
// after the rope expose stray reads and must remain unchanged.
@expects(vec3(true))
fn test_rope_share_masses(ctx: WorkgroupContext) -> vec3<bool> {
    let count = min(5u, WORKGROUP_SIZE);
    let rope = rope_begin(count, ctx);
    let after = scratch_acquire(WORKGROUP_SIZE, ctx);
    let created = rope_ok(rope) && allocation_ok(after);
    if created {
        scratch[after.first + ctx.index] = bitcast<u32>(1.0) + ctx.index;
    }
    let masses = rope_share_masses(rope, f32(10u + ctx.index), ctx);
    var untouched = false;
    if created {
        untouched = scratch[after.first + ctx.index] == bitcast<u32>(1.0) + ctx.index;
    }
    _ = scratch_release(after, ctx);
    rope_end(rope, ctx);

    let points = vec3u(ctx.index, ctx.index + 1u, ctx.index + 2u);
    let expected = select(vec3f(0.0), vec3f(points + 10u), points < vec3u(count));
    return vec3(created, untouched, all(masses.inverse == expected));
}

// Reserve 3 words before the rope and 2 after it. With one point per
// invocation, 256 invocations fill the remaining space. An out-of-range store
// must preserve both reservations. Both consecutive solves must move free
// points, and the pinned end must stay fixed at every rope length.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 773u)
fn test_rope_stays_in_its_memory(ctx: WorkgroupContext) -> vec3<bool> {
    let before = scratch_acquire(3u, ctx);
    let rope = rope_begin(WORKGROUP_SIZE, ctx);
    let after = scratch_acquire(2u, ctx);
    let created = allocation_ok(before) && rope_ok(rope) && allocation_ok(after);
    if created && ctx.index == 0u {
        scratch[before.first] = 11u;
        scratch[before.first + 1u] = 12u;
        scratch[before.first + 2u] = 13u;
        scratch[after.first] = 14u;
        scratch[after.first + 1u] = 15u;
    }

    // Points start 0.2 apart in a straight line and should be 0.1 apart.
    let start = vec3f(0.2 * f32(ctx.index), 1.0, 0.0);
    let masses = rope_share_masses(rope, select(1.0, 0.0, ctx.index == 0u), ctx);
    rope_store(rope, ctx.index, start);
    rope_store(rope, WORKGROUP_SIZE + ctx.index, vec3f(9.0));
    rope_relax_xpbd(rope, masses, RopeMaterial(0.1, 0.0, 1.0), 0.5, ctx);
    let first = rope_load(rope, WORKGROUP_SIZE - 1u);
    rope_relax_xpbd(rope, masses, RopeMaterial(0.1, 0.0, 1.0), 0.5, ctx);
    let second = rope_load(rope, WORKGROUP_SIZE - 1u);
    let pinned = rope_load(rope, 0u);

    var guarded = false;
    if created {
        guarded = scratch[before.first] == 11u && scratch[before.first + 1u] == 12u && scratch[before.first + 2u] == 13u
            && scratch[after.first] == 14u && scratch[after.first + 1u] == 15u;
    }
    _ = scratch_release(after, ctx);
    rope_end(rope, ctx);
    _ = scratch_release(before, ctx);

    let far_end = 0.2 * f32(WORKGROUP_SIZE - 1u);
    let shortens = WORKGROUP_SIZE == 1u || (first.x < far_end - 0.01 && second.x < first.x - 0.001);
    return vec3(created && guarded, shortens, all(pinned == vec3f(0.0, 1.0, 0.0)));
}

// Reject zero points and counts above the workgroup size without reporting a
// memory shortage. Operations on an invalid rope must have no effect.
@expects(vec3(true))
fn test_rope_rejects_bad_lengths(ctx: WorkgroupContext) -> vec3<bool> {
    let empty = rope_begin(0u, ctx);
    let empty_ok = rope_ok(empty);
    let masses = rope_share_masses(empty, 1.0, ctx);
    rope_store(empty, ctx.index, vec3f(1.0));
    rope_relax_xpbd(empty, masses, zigzag_material, zigzag_dt, ctx);
    let loaded = rope_load(empty, 0u);
    rope_end(empty, ctx);

    // In 32 bits, 3 * 1431655767 wraps to 5 words. An unchecked allocation
    // would fit except at one invocation, where it
    // would falsely report a shortage.
    let long = rope_begin(WORKGROUP_SIZE + 1u, ctx);
    let long_ok = rope_ok(long);
    rope_end(long, ctx);
    let wrapped = rope_begin(1431655767u, ctx);
    let wrapped_ok = rope_ok(wrapped);
    rope_end(wrapped, ctx);

    return vec3(
        !empty_ok && all(loaded == vec3f(0.0)),
        !long_ok && !wrapped_ok,
        scratch_max_missing(ctx) == 0u,
    );
}

// Reserve 1 of 5 words. A one-point rope takes 3, leaving just 1 for a second
// rope. Expect a shortage of 2 words. After both
// requests end, another rope must fit.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 5u)
fn test_rope_reports_missing_memory_and_recovers(ctx: WorkgroupContext) -> vec4<bool> {
    let taken = scratch_acquire(1u, ctx);
    let first = rope_begin(1u, ctx);
    let second = rope_begin(1u, ctx);
    let first_ok = rope_ok(first);
    let second_ok = rope_ok(second);
    let missing = scratch_max_missing(ctx);
    rope_end(second, ctx);
    rope_end(first, ctx);
    let again = rope_begin(1u, ctx);
    let again_ok = rope_ok(again);
    rope_end(again, ctx);
    _ = scratch_release(taken, ctx);
    return vec4(first_ok, !second_ok, missing == 2u, again_ok);
}

const chain_points = 7u;
const chain_spacing = 0.1;
const chain_inverse_mass = 100.0;
const chain_compliance = 1e-3;

struct ChainState {
    position: vec3f,
    velocity: vec3f,
    // Smallest x that this point reached.
    furthest_left: f32,
}

// Hang a chain by its first point and let it move for `steps` steps with drag. Return the
// state of this invocation's point.
fn hang_chain(start: vec3f, drag: f32, bend_compliance: f32, steps: u32, dt: f32, ctx: WorkgroupContext) -> ChainState {
    return move_chain(ChainState(start, vec3f(0.0), start.x), drag, bend_compliance, steps, dt, ctx);
}

// Advance the chain by `steps` steps. Reset `furthest_left` to each point's
// starting x so earlier swings do not count.
fn move_chain(before: ChainState, drag: f32, bend_compliance: f32, steps: u32, dt: f32, ctx: WorkgroupContext) -> ChainState {
    let material = RopeMaterial(chain_spacing, chain_compliance, bend_compliance);
    let pinned = ctx.index == 0u;
    var state = ChainState(before.position, before.velocity, before.position.x);
    let rope = rope_begin(min(chain_points, WORKGROUP_SIZE), ctx);
    let masses = rope_share_masses(rope, select(chain_inverse_mass, 0.0, pinned), ctx);
    for (var i = 0u; i < steps; i++) {
        // Predict the position using the end-of-step velocity. Correct the
        // rope's shape, then recompute velocity from the displacement.
        let particle = ParticleState_3d(state.position, state.velocity);
        let velocity = particle_step_3d(particle, vec3f(0.0, -9.8, 0.0), vec3f(0.0), drag, dt).velocity;
        let predicted = select(state.position + velocity * dt, state.position, pinned);
        rope_store(rope, ctx.index, predicted);
        rope_relax_xpbd(rope, masses, material, dt, ctx);
        let solved = rope_load(rope, ctx.index);
        state.velocity = (solved - state.position) / dt;
        state.position = solved;
        state.furthest_left = min(state.furthest_left, solved.x);
    }
    rope_end(rope, ctx);
    return state;
}

// Each link supporting k points of mass 0.01 stretches by 0.001 * 9.8 * 0.01 *
// k. Sum the rest lengths and stretches above point i, starting with 6 points
// on the top link, 5 on the next and so on.
fn chain_depth(point: u32) -> f32 {
    var depth = 0.0;
    for (var link = 0u; link < point; link++) {
        depth += chain_spacing + chain_compliance * 9.8 / chain_inverse_mass * f32(chain_points - 1u - link);
    }
    return depth;
}

// One solve per step leaves extra stretch even after the chain comes to rest.
// Halving the step should reduce that error about fourfold. A CPU model gives
// 0.0111 at the last point at 120 Hz and 0.0028 at 240 Hz. The bend constraint
// is too soft to affect the result appreciably.
@expects(vec3(true))
fn test_rope_hanging_chain_approaches_exact_stretch(ctx: WorkgroupContext) -> vec3<bool> {
    let start = vec3f(0.0, -chain_spacing * f32(ctx.index), 0.0);
    let coarse = hang_chain(start, 4.0, 1e3, 360u, 1.0 / 120.0, ctx);
    let fine = hang_chain(start, 4.0, 1e3, 720u, 1.0 / 240.0, ctx);
    if ctx.index == 0u || ctx.index >= chain_points || WORKGROUP_SIZE < chain_points {
        return vec3(true);
    }
    let exact = chain_depth(ctx.index);
    let coarse_error = -coarse.position.y - exact;
    let fine_error = -fine.position.y - exact;
    let at_rest = max(length(coarse.velocity), length(fine.velocity)) <= 1e-3;
    let small = coarse_error > 0.0 && coarse_error < 0.012 && fine_error < 0.003;
    let fourfold = coarse_error > 3.5 * fine_error && coarse_error < 4.5 * fine_error;
    return vec3(at_rest, small, fourfold);
}

// Released level, the chain must swing past the vertical and then settle straight below
// its fixed end. In the CPU model the last point reaches x = -0.26.
@expects(vec3(true))
fn test_rope_swings_and_settles(ctx: WorkgroupContext) -> vec3<bool> {
    let start = vec3f(chain_spacing * f32(ctx.index), 0.0, 0.0);
    let state = hang_chain(start, 3.0, 1e-3, 1440u, 1.0 / 240.0, ctx);
    if WORKGROUP_SIZE < chain_points || ctx.index >= chain_points {
        return vec3(true);
    }
    if ctx.index == 0u {
        return vec3(all(state.position == vec3f(0.0)), true, true);
    }
    return vec3(
        ctx.index < chain_points - 1u || state.furthest_left < -0.2,
        abs(state.position.x) <= 2e-3 && length(state.velocity) <= 5e-3,
        abs(-state.position.y - chain_depth(ctx.index)) <= 5e-3,
    );
}

// Release the straight chain 0.15 radians from vertical. Compare two intervals
// long enough for a full swing each. Return the point's greatest distance left
// of vertical from 4 to 5.4 seconds divided by that distance in the first
// 1.4 seconds. Return -1 if the point never swings left in the first interval.
fn swing_left_after_4_seconds(drag: f32, ctx: WorkgroupContext) -> f32 {
    let along = chain_spacing * f32(ctx.index);
    let first = hang_chain(along * vec3f(sin(0.15), -cos(0.15), 0.0), drag, 1e3, 336u, 1.0 / 240.0, ctx);
    let between = move_chain(first, drag, 1e3, 624u, 1.0 / 240.0, ctx);
    let last = move_chain(between, drag, 1e3, 336u, 1.0 / 240.0, ctx);
    if first.furthest_left >= 0.0 {
        return -1.0;
    }
    return last.furthest_left / first.furthest_left;
}

// After 4 seconds, drag alone should leave exp(-0.5 * 4 / 2) ≈ 0.37 of the
// swing at a rate of 0.5 per second. Without drag, the full swing should remain.
// The solver also removes energy. In a double-precision CPU model,
// 0.297 remains with drag and 0.818 without it at 240 Hz. At 960 Hz, the
// fractions rise to 0.348 and 0.955 as the shorter steps lose less energy.
// The tolerances allow for rounding but catch a drag rate a fifth too low.
@expects(vec2(true))
fn test_rope_swing_fades_with_drag(ctx: WorkgroupContext) -> vec2<bool> {
    let dragged = swing_left_after_4_seconds(0.5, ctx);
    let free = swing_left_after_4_seconds(0.0, ctx);
    if WORKGROUP_SIZE < chain_points || ctx.index != chain_points - 1u {
        return vec2(true);
    }
    return vec2(abs(dragged - 0.297) <= 0.02, abs(free - 0.818) <= 0.03);
}
