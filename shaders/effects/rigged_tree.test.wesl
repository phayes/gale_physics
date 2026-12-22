// A workgroup needs one invocation per tree point. Smaller groups return true
// without checking the result, so only larger groups cover those cases. Unless
// stated otherwise, reserve 7 words per invocation at the largest size of 256.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::effects::rigged_tree::{
    RiggedTreePoint,
    rigged_tree_begin,
    rigged_tree_connect,
    rigged_tree_end,
    rigged_tree_ok,
    rigged_tree_pose,
    rigged_tree_push,
    rigged_tree_step
};
import nibe_gpu::animation::spring::SpringState_vec3f;
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;
import nibe_gpu::transforms::affine::{Similarity, similarity_point};
import workgroup::arena::allocation_ok;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{
    SCRATCH_SIZE,
    scratch,
    scratch_acquire,
    scratch_max_missing,
    scratch_release
};

const at_rest = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
const no_turn = Similarity(vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0), 1.0);
const no_surface = SurfaceSample_3d(1.0, vec3f(0.0), vec3f(0.0));

// Point 1 branches into points 2 through 5. Point 2 continues through 6, 7 and
// 8. Points 3 and 5 carry 9 and 10 respectively. Distinct masses and
// compliances make a mix-up between points visible.
const fork_points = 11u;

fn fork_point(point: u32) -> RiggedTreePoint {
    let i = f32(point);
    var parent = 1u;
    var offset = vec3f(0.0);
    switch point {
        case 0u: { parent = 7u; }
        case 1u: { parent = 0u; offset = vec3f(0.0, 1.0, 0.0); }
        case 2u: { offset = vec3f(0.1, 0.9, 0.2); }
        case 3u: { offset = vec3f(0.6, 0.3, 0.0); }
        case 4u: { offset = vec3f(-0.5, 0.4, 0.1); }
        case 5u: { offset = vec3f(0.0, 0.3, -0.6); }
        case 6u: { parent = 2u; offset = vec3f(0.2, 0.7, 0.0); }
        case 7u: { parent = 6u; offset = vec3f(0.0, 0.5, 0.3); }
        case 8u: { parent = 7u; offset = vec3f(0.3, 0.4, 0.0); }
        case 9u: { parent = 3u; offset = vec3f(0.5, 0.5, 0.1); }
        case 10u: { parent = 5u; offset = vec3f(-0.1, 0.2, -0.6); }
        // Give unused invocations an invalid parent so
        // the test detects accidental use.
        default: { parent = 4000000000u; }
    }
    return RiggedTreePoint(offset, parent, 0.5 + 0.1 * i, 0.01 * (i + 1.0), 0.25, 1.5);
}

fn fork_state(point: u32) -> SpringState_vec3f {
    let i = f32(point);
    return SpringState_vec3f(vec3f(0.1 * f32(point % 3u), 0.05 * i - 0.2, 0.3 - 0.08 * i), vec3f(0.2, -0.1 * i, 0.3));
}

// The tree stands at (2, 3, 4) after a quarter turn about z.
const fork_root = Similarity(vec4f(0.0, 0.0, 0.70710678, 0.70710678), vec3f(2.0, 3.0, 4.0), 1.0);

// Expected positions, from a double-precision program that multiplies rotation matrices from
// the root to each point.
fn fork_position(point: u32) -> vec3f {
    switch point {
        case 0u: { return vec3f(2.0, 3.0, 4.0); }
        case 1u: { return vec3f(1.0290037, 2.7755048, 4.082268); }
        case 2u: { return vec3f(0.26264041, 2.4838284, 4.5154103); }
        case 3u: { return vec3f(0.58509926, 3.2559176, 4.2311048); }
        case 4u: { return vec3f(0.76184573, 2.1923052, 4.1744896); }
        case 5u: { return vec3f(0.56562687, 2.7624437, 3.5973852); }
        case 6u: { return vec3f(-0.42867877, 2.5263332, 4.7396226); }
        case 7u: { return vec3f(-0.77533829, 2.5716438, 5.2062854); }
        case 8u: { return vec3f(-1.0296486, 2.9974343, 5.269757); }
        case 9u: { return vec3f(0.16537798, 3.8227578, 4.3430256); }
        case 10u: { return vec3f(0.11936115, 2.6033761, 3.1666366); }
        default: { return vec3f(0.0); }
    }
}

// The same double-precision program transforms a vertex offset by (0.3, 0.2,
// 0.1) from each point at rest. These are its expected positions.
fn fork_vertex(point: u32) -> vec3f {
    switch point {
        case 0u: { return vec3f(1.8, 3.3, 4.1); }
        case 1u: { return vec3f(0.7834302, 3.0063363, 4.2447811); }
        case 2u: { return vec3f(0.02219479, 2.6613375, 4.7405246); }
        case 3u: { return vec3f(0.32798684, 3.4635641, 4.4065361); }
        case 4u: { return vec3f(0.5341918, 2.428027, 4.355069); }
        case 5u: { return vec3f(0.3692087, 3.0247193, 3.7780269); }
        case 6u: { return vec3f(-0.64084227, 2.7672889, 4.9317866); }
        case 7u: { return vec3f(-0.91975647, 2.8868422, 5.3469742); }
        case 8u: { return vec3f(-1.0682132, 3.3664711, 5.3179714); }
        case 9u: { return vec3f(0.01653443, 4.1521195, 4.4398062); }
        case 10u: { return vec3f(0.05546123, 2.9690034, 3.2138959); }
        default: { return vec3f(0.3, 0.2, 0.1); }
    }
}

// Expected states after 0.05 s with a force of (1 + 0.2 i, -0.5, 0.1 i) on point i. The program
// uses matrices for all rotations and for the derivative of a rotation vector.
fn fork_stepped(point: u32) -> SpringState_vec3f {
    switch point {
        case 1u: { return SpringState_vec3f(vec3f(0.11018056, -0.15482566, 0.23482108), vec3f(0.20697665, -0.09295049, 0.29255401)); }
        case 2u: { return SpringState_vec3f(vec3f(0.21021807, -0.10993027, 0.15462097), vec3f(0.20831493, -0.19687307, 0.28439895)); }
        case 3u: { return SpringState_vec3f(vec3f(0.01010921, -0.06516846, 0.07301466), vec3f(0.20365874, -0.30567214, 0.2203579)); }
        case 4u: { return SpringState_vec3f(vec3f(0.10820745, -0.01776348, -0.00203391), vec3f(0.12775026, -0.308085, 0.41212462)); }
        case 5u: { return SpringState_vec3f(vec3f(0.2082509, 0.02604311, -0.08451304), vec3f(0.13002195, -0.45717782, 0.31846464)); }
        case 6u: { return SpringState_vec3f(vec3f(0.01094062, 0.06971343, -0.16506896), vec3f(0.23685879, -0.60976657, 0.29644388)); }
        case 7u: { return SpringState_vec3f(vec3f(0.11169054, 0.11436993, -0.24491823), vec3f(0.2659287, -0.7212305, 0.30163807)); }
        case 8u: { return SpringState_vec3f(vec3f(0.20983984, 0.15733906, -0.32443441), vec3f(0.19125222, -0.89466725, 0.31852451)); }
        case 9u: { return SpringState_vec3f(vec3f(0.0105384, 0.20331824, -0.40422464), vec3f(0.21989987, -0.96033296, 0.32857879)); }
        case 10u: { return SpringState_vec3f(vec3f(0.10703058, 0.25057576, -0.48097898), vec3f(0.08149889, -0.97065234, 0.45668428)); }
        // The root and invocations without a point keep their state.
        default: { return fork_state(point); }
    }
}

// Compare each pose and the state after one step with the reference. The step
// must preserve the poses so repeating it from the same
// initial states gives the same result.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_matches_reference(ctx: WorkgroupContext) -> vec4<bool> {
    let point = fork_point(ctx.index);
    let state = fork_state(ctx.index);
    let i = f32(ctx.index);
    let force = vec3f(1.0 + 0.2 * i, -0.5, 0.1 * i);
    let tree = rigged_tree_begin(min(fork_points, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    let pose = rigged_tree_pose(tree, links, point, state.position, fork_root, ctx);
    let first = rigged_tree_step(tree, links, point, state, force, 0.05, ctx);
    let second = rigged_tree_step(tree, links, point, state, force, 0.05, ctx);
    let created = rigged_tree_ok(tree, links);
    rigged_tree_end(tree, ctx);

    if WORKGROUP_SIZE < fork_points {
        return vec4(true);
    }
    let expected = fork_stepped(ctx.index);
    return vec4(
        created && approx_eq_abs_vec3f(pose.translation, fork_position(ctx.index), 5e-6),
        approx_eq_abs_vec3f(similarity_point(pose, vec3f(0.3, 0.2, 0.1)), fork_vertex(ctx.index), 5e-6),
        approx_eq_abs_vec3f(first.position, expected.position, 1e-6) && approx_eq_abs_vec3f(first.velocity, expected.velocity, 1e-5),
        all(second.position == first.position) && all(second.velocity == first.velocity),
    );
}

// Expected states after pushing point 8. The reference program turns each bone
// in proportion to its compliance (how easily it bends). In rotation-vector
// coordinates it finds the direction that turns the bone fastest around the
// correction axis. Removing velocity along that direction prevents the bone
// from immediately turning back.
fn fork_pushed(point: u32) -> SpringState_vec3f {
    let state = fork_state(point);
    switch point {
        case 1u: { return SpringState_vec3f(vec3f(0.10062446, -0.15006946, 0.21995432), vec3f(-0.01343665, 0.07903132, -0.31329106)); }
        case 2u: { return SpringState_vec3f(vec3f(0.20073632, -0.10031341, 0.13983982), vec3f(-0.02002042, 0.12334545, -0.33856897)); }
        case 6u: { return SpringState_vec3f(vec3f(0.00161239, 0.09881404, -0.18044918), vec3f(0.1446991, 0.34639533, -0.39590613)); }
        case 7u: { return SpringState_vec3f(vec3f(0.10175953, 0.14878516, -0.26030787), vec3f(0.21818499, 0.4115908, -0.37352826)); }
        case 8u: { return SpringState_vec3f(vec3f(0.20120181, 0.19872699, -0.34005757), vec3f(0.28628754, 0.28497505, -0.32335282)); }
        default: { return SpringState_vec3f(state.position, -state.velocity); }
    }
}

// At point 8 the branch radius is 0.02 and the surface distance is 0.01. The
// point must move 0.01 along (0.6, 0, 0.8) to clear the overlap. Only bones on
// the path to the root should turn, and every bone on that path must turn. The
// initial velocities oppose the turn.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_push_clears_overlap(ctx: WorkgroupContext) -> vec4<bool> {
    let point = fork_point(ctx.index);
    var state = fork_state(ctx.index);
    state.velocity = -state.velocity;
    let normal = vec3f(0.6, 0.0, 0.8);
    var surface = no_surface;
    if ctx.index == 8u {
        surface = SurfaceSample_3d(0.01, normal, vec3f(0.0));
    }
    let tree = rigged_tree_begin(min(fork_points, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    let before = rigged_tree_pose(tree, links, point, state.position, fork_root, ctx);
    let pushed = rigged_tree_push(tree, links, point, state, 0.02, surface, 1.5, ctx);
    let after = rigged_tree_pose(tree, links, point, pushed.position, fork_root, ctx);
    rigged_tree_end(tree, ctx);

    if WORKGROUP_SIZE < fork_points {
        return vec4(true);
    }
    let moved = dot(after.translation - before.translation, normal);
    let turned = any(pushed.position != state.position);
    let on_the_way = ctx.index == 1u || ctx.index == 2u || (ctx.index >= 6u && ctx.index <= 8u);
    let expected = fork_pushed(ctx.index);
    return vec4(
        ctx.index != 8u || abs(moved - 0.01) <= 3e-6,
        approx_eq_abs_vec3f(pushed.position, expected.position, 3e-6),
        turned == on_the_way,
        approx_eq_abs_vec3f(pushed.velocity, expected.velocity, 5e-5),
    );
}

// Check three cases where a small turn gives little
// or no movement along the push.
//
// Push down on an upright bone of length 1 with a sideways component of 0.002.
// Turning by p radians moves the tip approximately 0.002 sin(p) + 1 - cos(p)
// along the push. Clearing 0.0004 takes p = 0.026355
// from y towards x, around -z.
//
// The second bone points along x and ends directly above the root. An upward
// push of 0.01 at that tip has no leverage around the root. Even though the
// first bone bends more easily, the stiff second bone
// must turn by 0.01 radians alone.
//
// Along (0.6, 0.8, 0) the upright tip moves 0.6 sin(p) + 0.8 cos(p) - 0.8, at
// most 0.2. The solver's quadratic approximation, 0.6 p - 0.4 p^2, peaks at p =
// 0.75. A requested move of 1 must stop the turn at that peak.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_push_along_a_bone(ctx: WorkgroupContext) -> vec3<bool> {
    let upright = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), 0u, 1.0, 0.1, 0.2, 1.5);
    var tree = rigged_tree_begin(min(2u, WORKGROUP_SIZE), ctx);
    var links = rigged_tree_connect(tree, upright, ctx);
    _ = rigged_tree_pose(tree, links, upright, vec3f(0.0), no_turn, ctx);
    let down = SurfaceSample_3d(-0.0004, vec3f(0.002, -0.999998, 0.0), vec3f(0.0));
    let bent = rigged_tree_push(tree, links, upright, at_rest, 0.0, down, 0.2, ctx);
    let too_high = SurfaceSample_3d(-1.0, vec3f(0.6, 0.8, 0.0), vec3f(0.0));
    let furthest = rigged_tree_push(tree, links, upright, at_rest, 0.0, too_high, 1.5, ctx);
    rigged_tree_end(tree, ctx);

    var hook = RiggedTreePoint(vec3f(-1.0, 1.0, 0.0), 0u, 1.0, 1.0, 0.2, 1.5);
    if ctx.index == 2u {
        hook = RiggedTreePoint(vec3f(1.0, 0.0, 0.0), 1u, 1.0, 1e-7, 0.2, 1.5);
    }
    tree = rigged_tree_begin(min(3u, WORKGROUP_SIZE), ctx);
    links = rigged_tree_connect(tree, hook, ctx);
    _ = rigged_tree_pose(tree, links, hook, vec3f(0.0), no_turn, ctx);
    let up = SurfaceSample_3d(select(1.0, -0.01, ctx.index == 2u), vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let lifted = rigged_tree_push(tree, links, hook, at_rest, 0.0, up, 0.2, ctx);
    rigged_tree_end(tree, ctx);
    if WORKGROUP_SIZE < 3u {
        return vec3(true);
    }
    return vec3(
        ctx.index != 1u || approx_eq_abs_vec3f(bent.position, vec3f(0.0, 0.0, -0.026355), 2e-5),
        approx_eq_abs_vec3f(lifted.position, vec3f(0.0, 0.0, select(0.0, 0.01, ctx.index == 2u)), 1e-6),
        ctx.index != 1u || approx_eq_abs_vec3f(furthest.position, vec3f(0.0, 0.0, -0.75), 1e-3),
    );
}

// Three branches end at the same position and need the same correction. Their
// shared trunk must turn once. The branches are much stiffer, so nearly all the
// turn comes from the trunk. Moving 0.02 at height 2 takes 0.01 radians from y
// towards x, around -z. With a cap of 0.004 the turn must stop there.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_push_does_not_add_up(ctx: WorkgroupContext) -> vec2<bool> {
    let compliance = select(1e-6, 1.0, ctx.index == 1u);
    let point = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), min(max(ctx.index, 1u) - 1u, 1u), 1.0, compliance, 0.2, 1.5);
    let touching = ctx.index >= 2u;
    let surface = SurfaceSample_3d(select(1.0, -0.02, touching), vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    let tree = rigged_tree_begin(min(5u, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    _ = rigged_tree_pose(tree, links, point, vec3f(0.0), no_turn, ctx);
    let free = rigged_tree_push(tree, links, point, at_rest, 0.0, surface, 1.5, ctx);
    let capped = rigged_tree_push(tree, links, point, at_rest, 0.0, surface, 0.004, ctx);
    rigged_tree_end(tree, ctx);
    if WORKGROUP_SIZE < 5u || ctx.index != 1u {
        return vec2(true);
    }
    return vec2(
        approx_eq_abs_vec3f(free.position, vec3f(0.0, 0.0, -0.01), 1e-5),
        approx_eq_abs_vec3f(capped.position, vec3f(0.0, 0.0, -0.004), 1e-6),
    );
}

// A bone of length 1 leans 1.4 radians from y towards x around -z. A ceiling
// pushes its tip down by 0.3. The height falls by sin(1.4) = 0.985 per radian,
// so the push would add about 0.30 radians. Stop at 1.5 and remove any velocity
// that would bend it further.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_push_stops_at_limit(ctx: WorkgroupContext) -> vec2<bool> {
    let point = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), 0u, 1.0, 0.1, 0.2, 1.5);
    var state = SpringState_vec3f(vec3f(0.0, 0.0, -1.4), vec3f(0.5, 0.0, -2.0));
    let tree = rigged_tree_begin(min(2u, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    _ = rigged_tree_pose(tree, links, point, state.position, no_turn, ctx);
    let ceiling = SurfaceSample_3d(-0.3, vec3f(0.0, -1.0, 0.0), vec3f(0.0));
    let pushed = rigged_tree_push(tree, links, point, state, 0.0, ceiling, 1.5, ctx);
    rigged_tree_end(tree, ctx);
    if ctx.index != 1u {
        return vec2(true);
    }
    return vec2(
        approx_eq_abs_vec3f(pushed.position, vec3f(0.0, 0.0, -1.5), 1e-5),
        approx_eq_abs_vec3f(pushed.velocity, vec3f(0.5, 0.0, 0.0), 1e-5),
    );
}

// Expect no change for a gap, a missing normal, and a push down on a straight tree, both
// exactly and within 0.03 degrees.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_push_without_effect(ctx: WorkgroupContext) -> vec4<bool> {
    let point = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), max(ctx.index, 1u) - 1u, 1.0, 0.1, 0.2, 1.5);
    // Naga rejects a constant `let` here (https://github.com/gfx-rs/wgpu/issues/7793).
    var state = SpringState_vec3f(vec3f(0.0), vec3f(1.0, 0.0, -2.0));
    let tree = rigged_tree_begin(min(3u, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    _ = rigged_tree_pose(tree, links, point, state.position, no_turn, ctx);
    let gap = rigged_tree_push(tree, links, point, state, 0.1, SurfaceSample_3d(0.101, vec3f(1.0, 0.0, 0.0), vec3f(5.0)), 1.5, ctx);
    let lost = rigged_tree_push(tree, links, point, state, 0.1, SurfaceSample_3d(-1.0, vec3f(0.0), vec3f(5.0)), 1.5, ctx);
    let down = rigged_tree_push(tree, links, point, state, 0.1, SurfaceSample_3d(-1.0, vec3f(0.0, -1.0, 0.0), vec3f(5.0)), 1.5, ctx);
    let slanted = SurfaceSample_3d(-1.0, vec3f(0.0005, -0.999999875, 0.0), vec3f(5.0));
    let nearly_down = rigged_tree_push(tree, links, point, state, 0.1, slanted, 1.5, ctx);
    rigged_tree_end(tree, ctx);
    return vec4(same_state(gap, state), same_state(lost, state), same_state(down, state), same_state(nearly_down, state));
}

fn same_state(a: SpringState_vec3f, b: SpringState_vec3f) -> bool {
    return all(a.position == b.position) && all(a.velocity == b.velocity);
}

// Link each point to its predecessor to reach the maximum depth for this
// workgroup. Bones of length 1/64 turn by 1/256 radians each about z, forming a
// polygon. Bone k points k / 256 radians from y towards -x. After n bones the
// chord from the root has length sin(n / 512) / sin(1 / 512) / 64 and direction
// (n + 1) / 512 radians from y towards -x.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_pose_reaches_every_depth(ctx: WorkgroupContext) -> vec2<bool> {
    let point = RiggedTreePoint(vec3f(0.0, 0.015625, 0.0), max(ctx.index, 1u) - 1u, 1.0, 0.1, 0.2, 1.5);
    let tree = rigged_tree_begin(WORKGROUP_SIZE, ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    let pose = rigged_tree_pose(tree, links, point, vec3f(0.0, 0.0, 0.00390625), no_turn, ctx);
    let created = rigged_tree_ok(tree, links);
    rigged_tree_end(tree, ctx);
    let n = f32(ctx.index);
    let chord = sin(n / 512.0) / 0.0019531238 * 0.015625;
    let direction = (n + 1.0) / 512.0;
    return vec2(created, approx_eq_abs_vec3f(pose.translation, chord * vec3f(-sin(direction), cos(direction), 0.0), 2e-3));
}

// Give point 3 parent `third` and attach the other children to the root. Return
// true if the tree is accepted or a rejected tree still produces a translation
// or changes state. Invalid inputs must fail both checks.
fn accepts(count: u32, third: u32, ctx: WorkgroupContext) -> bool {
    let parent = select(0u, third, ctx.index == 3u);
    let point = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), parent, 1.0, 0.1, 0.2, 1.5);
    // Naga rejects a constant `let` here (https://github.com/gfx-rs/wgpu/issues/7793).
    var state = SpringState_vec3f(vec3f(0.5, 0.0, 0.0), vec3f(1.0, 0.0, 0.0));
    let tree = rigged_tree_begin(count, ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    let ok = rigged_tree_ok(tree, links);
    let pose = rigged_tree_pose(tree, links, point, state.position, fork_root, ctx);
    let stepped = rigged_tree_step(tree, links, point, state, vec3f(1.0), 0.1, ctx);
    let surface = SurfaceSample_3d(-1.0, vec3f(0.6, 0.0, 0.8), vec3f(0.0));
    let pushed = rigged_tree_push(tree, links, point, state, 0.0, surface, 1.5, ctx);
    rigged_tree_end(tree, ctx);
    let idle = all(pose.translation == vec3f(0.0)) && same_state(stepped, state) && same_state(pushed, state);
    return ok || !idle;
}

// Five children at one point are fine. A point may not come before its parent, hang from
// itself or name a parent that does not exist. Every invocation must get the same answer.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_checks_parents(ctx: WorkgroupContext) -> vec4<bool> {
    let count = min(6u, WORKGROUP_SIZE);
    let good = accepts(count, 0u, ctx);
    let itself = accepts(count, 3u, ctx);
    let later = accepts(count, 4u, ctx);
    let missing = accepts(count, 4000000000u, ctx);
    if WORKGROUP_SIZE < 6u {
        return vec4(true);
    }
    return vec4(good, !itself, !later, !missing);
}

// Reject zero points and counts above the workgroup size without reporting a
// memory shortage. In 32 bits, 7 * 613566757 wraps to 3 words, so checking only
// the allocation size would let the last count fit.
@expects(vec3(true))
fn test_rigged_tree_rejects_bad_counts(ctx: WorkgroupContext) -> vec3<bool> {
    let empty = accepts(0u, 0u, ctx);
    let long = accepts(WORKGROUP_SIZE + 1u, 0u, ctx);
    let wrapped = accepts(613566757u, 0u, ctx);
    return vec3(!empty, !long && !wrapped, scratch_max_missing(ctx) == 0u);
}

// Reserve 3 words before the tree and 2 after it. At 256 invocations, one point
// per invocation fills all remaining space. Changes to either neighbouring
// region indicate an out-of-bounds write.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 1797u)
fn test_rigged_tree_stays_in_its_memory(ctx: WorkgroupContext) -> vec2<bool> {
    let before = scratch_acquire(3u, ctx);
    let tree = rigged_tree_begin(WORKGROUP_SIZE, ctx);
    let after = scratch_acquire(2u, ctx);
    let created = allocation_ok(before) && allocation_ok(after);
    if created && ctx.index == 0u {
        scratch[before.first] = 11u;
        scratch[before.first + 1u] = 12u;
        scratch[before.first + 2u] = 13u;
        scratch[after.first] = 14u;
        scratch[after.first + 1u] = 15u;
    }
    let point = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), max(ctx.index, 1u) - 1u, 1.0, 0.1, 0.2, 1.5);
    let links = rigged_tree_connect(tree, point, ctx);
    _ = rigged_tree_pose(tree, links, point, vec3f(0.01, 0.0, 0.0), no_turn, ctx);
    let stepped = rigged_tree_step(tree, links, point, at_rest, vec3f(0.001), 0.1, ctx);
    _ = rigged_tree_push(tree, links, point, at_rest, 0.0, SurfaceSample_3d(-0.1, vec3f(1.0, 0.0, 0.0), vec3f(0.0)), 0.1, ctx);
    let ok = rigged_tree_ok(tree, links);

    var guarded = false;
    if created {
        guarded = scratch[before.first] == 11u && scratch[before.first + 1u] == 12u && scratch[before.first + 2u] == 13u
            && scratch[after.first] == 14u && scratch[after.first + 1u] == 15u;
    }
    _ = scratch_release(after, ctx);
    rigged_tree_end(tree, ctx);
    _ = scratch_release(before, ctx);
    return vec2(ok && guarded, ctx.index == 0u || any(stepped.position != vec3f(0.0)));
}

// Reserve 1 of 9 words. A one-point tree uses 7, leaving 1 for the next tree.
// The second request must report 6 missing words. After both requests end,
// another tree must fit.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 9u)
fn test_rigged_tree_reports_missing_memory_and_recovers(ctx: WorkgroupContext) -> vec4<bool> {
    let root = RiggedTreePoint(vec3f(0.0), 0u, 1.0, 0.1, 0.2, 1.5);
    let taken = scratch_acquire(1u, ctx);
    let first = rigged_tree_begin(1u, ctx);
    let first_ok = rigged_tree_ok(first, rigged_tree_connect(first, root, ctx));
    let second = rigged_tree_begin(1u, ctx);
    let second_ok = rigged_tree_ok(second, rigged_tree_connect(second, root, ctx));
    let missing = scratch_max_missing(ctx);
    rigged_tree_end(second, ctx);
    rigged_tree_end(first, ctx);
    let again = rigged_tree_begin(1u, ctx);
    let again_ok = rigged_tree_ok(again, rigged_tree_connect(again, root, ctx));
    rigged_tree_end(again, ctx);
    _ = scratch_release(taken, ctx);
    return vec4(first_ok, !second_ok, missing == 6u, again_ok);
}

struct SwayState {
    state: SpringState_vec3f,
    // Smallest x that this point reached.
    furthest_left: f32,
    // Largest turn of this bone.
    largest: f32,
}

// Push two bones of length 1, one above the other, along x with `force` on each point. The
// points have a mass of 1. A turn by one radian needs a torque of 20 at the lower bone and 5
// at the upper one.
fn sway(start: SpringState_vec3f, force: f32, steps: u32, ctx: WorkgroupContext) -> SwayState {
    let compliance = select(0.2, 0.05, ctx.index == 1u);
    let point = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), max(ctx.index, 1u) - 1u, 1.0, compliance, 0.2, 1.5);
    var sway = SwayState(start, 9.0, 0.0);
    let tree = rigged_tree_begin(min(3u, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    for (var i = 0u; i < steps; i++) {
        let pose = rigged_tree_pose(tree, links, point, sway.state.position, no_turn, ctx);
        sway.furthest_left = min(sway.furthest_left, pose.translation.x);
        sway.state = rigged_tree_step(tree, links, point, sway.state, vec3f(force, 0.0, 0.0), 1.0 / 30.0, ctx);
        sway.largest = max(sway.largest, length(sway.state.position));
    }
    rigged_tree_end(tree, ctx);
    return sway;
}

// Let p and q be the lower and upper bones' angles from upright. Balancing
// torques gives 20 p = 2 (2 cos(p) + cos(q)) and 5 (q - p) = 2 cos(q). Thus p =
// 0.27480 and q = 0.60402, so the upper joint turns by q - p = 0.32922. The
// lower bone must respond to the upper load. On release the tip must swing past
// upright and settle there. The double-precision reference reaches x = -0.450.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_bends_and_recovers(ctx: WorkgroupContext) -> vec4<bool> {
    let held = sway(at_rest, 2.0, 900u, ctx);
    let released = sway(held.state, 0.0, 900u, ctx);
    if WORKGROUP_SIZE < 3u || ctx.index >= 3u || ctx.index == 0u {
        return vec4(true);
    }
    let expected = vec3f(0.0, 0.0, select(-0.32922, -0.2748, ctx.index == 1u));
    return vec4(
        approx_eq_abs_vec3f(held.state.position, expected, 1e-4),
        length(held.state.velocity) <= 1e-4,
        ctx.index != 2u || abs(released.furthest_left + 0.45024) <= 1e-3,
        length(released.state.position) <= 1e-3 && length(released.state.velocity) <= 1e-3,
    );
}

// In a storm the lower bone stops at its limit of 1.5 radians. The upper bone
// turns almost parallel to x. Its additional angle q satisfies 5 q = 5000
// cos(1.5 + q), giving q = 0.0707256. Both bones must settle and stay within
// the limit even after the wind stops.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_survives_storm(ctx: WorkgroupContext) -> vec3<bool> {
    let storm = sway(at_rest, 5000.0, 300u, ctx);
    let calm = sway(storm.state, 0.0, 1200u, ctx);
    if WORKGROUP_SIZE < 3u || ctx.index >= 3u || ctx.index == 0u {
        return vec3(true);
    }
    let expected = vec3f(0.0, 0.0, select(-0.0707256, -1.5, ctx.index == 1u));
    return vec3(
        approx_eq_abs_vec3f(storm.state.position, expected, 1e-4) && length(storm.state.velocity) <= 1e-3,
        storm.largest <= 1.50001 && calm.largest <= 1.50001,
        length(calm.state.position) <= 1e-3,
    );
}

// A bone of length 1/32 and mass 1024 has inertia 1024 * (1/32)^2 = 1.
// Stiffness (20 pi)^2 gives ten swings per second. The wind force is 32 times
// the stiffness, so force times length equals stiffness. The equilibrium angle
// solves p = cos(p), giving 0.7390851 radians. Expect the same result far from
// the origin, even with only six steps per swing.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_settles_in_steady_wind(ctx: WorkgroupContext) -> vec2<bool> {
    let stiffness = 3947.8418;
    let point = RiggedTreePoint(vec3f(0.0, 0.03125, 0.0), 0u, 1024.0, 0.0009765625 / stiffness, 0.1, 1.5);
    var states = array<SpringState_vec3f, 2>(at_rest, at_rest);
    let tree = rigged_tree_begin(min(2u, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    for (var place = 0u; place < 2u; place++) {
        let root = Similarity(no_turn.rotation, vec3f(0.0, 1048576.0 * f32(place), 0.0), 1.0);
        for (var i = 0u; i < 300u; i++) {
            _ = rigged_tree_pose(tree, links, point, states[place].position, root, ctx);
            states[place] = rigged_tree_step(tree, links, point, states[place], vec3f(32.0 * stiffness, 0.0, 0.0), 1.0 / 60.0, ctx);
        }
    }
    rigged_tree_end(tree, ctx);
    if ctx.index != 1u {
        return vec2(true);
    }
    return vec2(
        approx_eq_abs_vec3f(states[0].position, vec3f(0.0, 0.0, -0.7390851), 1e-5) && length(states[0].velocity) <= 1e-3,
        same_state(states[0], states[1]),
    );
}

// A chain with a point for every invocation. Its bones have a length of 1/64 and a stiffness of
// 1. A tiny push on the last point alone must bend every bone by force times height, where the
// height is that of the last point above the bone's joint.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_hands_forces_down_a_long_chain(ctx: WorkgroupContext) -> vec2<bool> {
    let spacing = 0.015625;
    let point = RiggedTreePoint(vec3f(0.0, spacing, 0.0), max(ctx.index, 1u) - 1u, 0.001, spacing * spacing, 1.0, 1.5);
    let last = ctx.index == WORKGROUP_SIZE - 1u;
    let force = vec3f(select(0.0, 1e-6, last), 0.0, 0.0);
    var state = at_rest;
    let tree = rigged_tree_begin(WORKGROUP_SIZE, ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    for (var i = 0u; i < 8u; i++) {
        _ = rigged_tree_pose(tree, links, point, state.position, no_turn, ctx);
        state = rigged_tree_step(tree, links, point, state, force, 10.0, ctx);
    }
    rigged_tree_end(tree, ctx);
    let height = f32(WORKGROUP_SIZE - max(ctx.index, 1u)) * spacing;
    let expected = select(1e-6 * height, 0.0, ctx.index == 0u);
    return vec2(abs(state.position.z + expected) <= 2e-3 * expected + 1e-12, all(state.position.xy == vec2f(0.0)));
}

// A bone that is far beyond its limit must stop there, whichever way it moves. Only velocity
// across the bend may stay.
@expects(vec2(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_stops_at_limit(ctx: WorkgroupContext) -> vec2<bool> {
    let point = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), 0u, 1.0, 0.1, 0.2, 0.5);
    var state = SpringState_vec3f(vec3f(0.6, 0.0, 0.8), vec3f(-5.0, 1.0, 0.0));
    let tree = rigged_tree_begin(min(2u, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    _ = rigged_tree_pose(tree, links, point, state.position, no_turn, ctx);
    let stopped = rigged_tree_step(tree, links, point, state, vec3f(0.0), 0.0, ctx);
    rigged_tree_end(tree, ctx);
    if ctx.index != 1u {
        return vec2(true);
    }

    // The velocity along (0.6, 0, 0.8) is -3. Without it, (-5 + 1.8, 1, 2.4) is left.
    return vec2(
        approx_eq_abs_vec3f(stopped.position, vec3f(0.3, 0.0, 0.4), 1e-6),
        approx_eq_abs_vec3f(stopped.velocity, vec3f(-3.2, 1.0, 2.4), 1e-5),
    );
}

// A trunk with four branches of two bones each. One twig starts with a small turn. Without wind
// and with little damping, no bone may ever turn further than that. The twig must swing past
// rest, and then the motion must die down.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_motion_dies_down(ctx: WorkgroupContext) -> vec3<bool> {
    let branch = (ctx.index + 2u) % 4u;
    var point = RiggedTreePoint(vec3f(0.2 * f32(branch) - 0.3, 1.0, 0.0), 1u, 1.0, 1e-5, 0.02, 1.5);
    if ctx.index <= 1u {
        point = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), 0u, 2.5, 1e-6, 0.02, 1.5);
    }
    if ctx.index >= 6u {
        point.parent = ctx.index - 4u;
        point.mass = 0.5;
    }
    let start = vec3f(select(0.0, 0.01, ctx.index == 6u), 0.0, 0.0);
    var state = SpringState_vec3f(start, vec3f(0.0));
    var largest = 0.0;
    var lowest = 0.0;
    let tree = rigged_tree_begin(min(10u, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    for (var i = 0u; i < 300u; i++) {
        _ = rigged_tree_pose(tree, links, point, state.position, no_turn, ctx);
        state = rigged_tree_step(tree, links, point, state, vec3f(0.0), 1.0 / 60.0, ctx);
        largest = max(largest, length(state.position));
        lowest = min(lowest, state.position.x);
    }
    rigged_tree_end(tree, ctx);
    if WORKGROUP_SIZE < 10u || ctx.index >= 10u {
        return vec3(true);
    }
    return vec3(largest <= 0.01, ctx.index != 6u || lowest <= -0.005, length(state.position) <= 1e-5);
}

// A wall at x = 0.3 holds the tip of a two-bone tree away from upright. The tip
// must reach the wall without sinking into it or building up speed as the
// springs pull back. Once the wall disappears, the tree must return upright.
@expects(vec3(true))
@pipeline_override(SCRATCH_SIZE, 1792u)
fn test_rigged_tree_is_held_by_wall(ctx: WorkgroupContext) -> vec3<bool> {
    let point = RiggedTreePoint(vec3f(0.0, 1.0, 0.0), max(ctx.index, 1u) - 1u, 1.0, 0.05, 0.3, 1.5);
    var state = at_rest;
    var tip = 0.0;
    var held = at_rest;
    let tree = rigged_tree_begin(min(3u, WORKGROUP_SIZE), ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    for (var i = 0u; i < 900u; i++) {
        _ = rigged_tree_pose(tree, links, point, state.position, no_turn, ctx);
        state = rigged_tree_step(tree, links, point, state, vec3f(0.0), 1.0 / 60.0, ctx);
        let pose = rigged_tree_pose(tree, links, point, state.position, no_turn, ctx);
        let wall = select(10.0, pose.translation.x - 0.3, ctx.index == 2u && i < 300u);
        state = rigged_tree_push(tree, links, point, state, 0.0, SurfaceSample_3d(wall, vec3f(1.0, 0.0, 0.0), vec3f(0.0)), 0.2, ctx);
        if i == 299u {
            tip = rigged_tree_pose(tree, links, point, state.position, no_turn, ctx).translation.x;
            held = state;
        }
    }
    rigged_tree_end(tree, ctx);
    if WORKGROUP_SIZE < 3u || ctx.index >= 3u || ctx.index == 0u {
        return vec3(true);
    }
    return vec3(
        ctx.index != 2u || abs(tip - 0.3) <= 2e-3,
        length(held.velocity) <= 1e-2,
        length(state.position) <= 1e-2,
    );
}
