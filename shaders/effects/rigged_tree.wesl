//! Animate trees and large plants with several joints per branch. Use one workgroup
//! per tree.
//!
//! A bone is a straight segment joining a point to its parent. It pivots at the
//! parent, where a damped spring pulls it back towards its rest direction. When a
//! branch turns, it carries its twigs with it. A push on a twig also bends the
//! branches below it, all the way to the trunk. For stems that bend independently,
//! `gale_physics::effects::plant` costs less.
//!
//! Assign one invocation to each point. Store a `SpringState_vec3f` per point and
//! start it at zero. Its `position` describes how far the bone has turned from rest
//! relative to its parent's bone. The vector points along the rotation axis and its
//! length gives the angle in radians. Its `velocity` measures how fast that vector
//! changes in radians per second.
//!
//! ```wesl
//! import gale_physics::effects::rigged_tree::{
//!     RiggedTreePoint, rigged_tree_begin, rigged_tree_connect, rigged_tree_end, rigged_tree_ok, rigged_tree_pose,
//!     rigged_tree_step
//! };
//! import nibe_gpu::animation::spring::SpringState_vec3f;
//! import nibe_gpu::transforms::affine::Similarity;
//! import workgroup::context::WorkgroupContext;
//!
//! // Advance one point per invocation by one frame in the wind.
//! fn sway(point: RiggedTreePoint, state: SpringState_vec3f, root: Similarity, wind: vec3f, count: u32, dt: f32, ctx: WorkgroupContext) -> SpringState_vec3f {
//!     let tree = rigged_tree_begin(count, ctx);
//!     let links = rigged_tree_connect(tree, point, ctx);
//!     _ = rigged_tree_pose(tree, links, point, state.position, root, ctx);
//!     let force = point.mass * 2.0 * wind;
//!     let moved = rigged_tree_step(tree, links, point, state, force, dt, ctx);
//!     rigged_tree_end(tree, ctx);
//!     return moved;
//! }
//! ```
//!
//! One step per frame is enough, however stiff the tree is.
//!
//! ### Order of calls
//!
//! 1. `rigged_tree_begin`, then `rigged_tree_connect` once.
//! 2. `rigged_tree_pose` works out where every point is. Use the result to sample the wind.
//! 3. `rigged_tree_step` advances the springs.
//! 4. For contact, call `rigged_tree_pose` again, sample the surface at each point, and call
//!    `rigged_tree_push`.
//! 5. Call `rigged_tree_pose` a last time if you draw the result in the same frame.
//! 6. `rigged_tree_end`.
//!
//! ### Build the tree
//!
//! Start with point 0, the root, which never bends. Number every parent before its
//! children. A point can have any number of children. Place points at forks and tips,
//! and add points along branches where you want them to curve. Use at most 256 points
//! and at least as many workgroup invocations as points.
//!
//! To attach a branch midway along a bone, add a point at the branch base. Set its
//! parent to the far end of the bone. Give the new point a very small `compliance`,
//! such as a thousandth of the others, so it moves with the bone. This layout fits
//! about 10 branches in 32 points or 20 in 64.
//!
//! To save points, leave out the smallest twigs and attach their vertices to the bone that
//! carries them. They then move with the branch, but do not sway on their own. Animate them
//! with `gale_physics::effects::plant` if they should.
//!
//! ### Choose stiffness and mass
//!
//! A bone's `compliance` measures how far its tip moves per unit of sideways force.
//! For round branches, use `length^3 / (stiffness * thickness^4)` with the same
//! stiffness throughout the tree. Thin twigs then bend much more than the trunk. A
//! branch with one bone can bend up to three times as far as the same branch with
//! many bones.
//!
//! At each point, add up half the mass of each bone that meets there. Use about that
//! much mass for the point. For a given force, mass affects only how fast the tree
//! sways.
//!
//! ### Strong wind
//!
//! A light push bends each bone in proportion to its compliance. A strong wind lines the
//! branches up with it, as far as `max_angle` allows. The tree comes to rest in any steady
//! wind if it has some damping, at any frame rate. Where the wind overpowers a branch, the
//! branch takes several frames to lean in, and longer at a low frame rate.
//!
//! ### Draw the tree
//!
//! `rigged_tree_pose` returns where the point is and how its bone is turned. A vertex that
//! belongs to the bone moves to `similarity_point(pose, rest_vertex - rest_point)`. Near a
//! joint, blend the results for the bones that meet there.
//!
//! ### Rules for calling
//!
//! `rigged_tree_begin`, `rigged_tree_connect`, `rigged_tree_pose`, `rigged_tree_step`,
//! `rigged_tree_push` and `rigged_tree_end` are collective. Every invocation in the workgroup
//! must call them in the same order, including invocations without a point. `count`, `root`
//! and `dt` must be the same in all of them. Calls must not depend on a condition that
//! differs between invocations.
//!
//! ### Limits
//!
//! - Only the forces you supply pass down the tree. A moving twig does not jolt the
//!   branch that carries it.
//! - A bone resists twisting about its own length as much as bending.
//! - Bending does not change how fast a tree sways.
//!
//! For each bone, keep the following three values between 2^-60 and 2^60. Forces may
//! also be zero.
//!
//! - Stiffness is the squared bone length divided by its compliance.
//! - Inertia is the sum of mass times squared distance from the joint over all points
//!   the bone carries.
//! - Push is the sum of force magnitude times distance from the joint over those same
//!   points.
//!
//! Multiply the largest push on any bone by the number of points to get `load`.
//!
//! - For each bone, `(stiffness + load) / inertia` must be at most 2^60. Multiply its
//!   square root by `dt` and keep the result at most 65536.
//! - If `load` is more than ten thousand times a bone's stiffness, rounding can keep that bone
//!   from settling at the right angle for as long as the push lasts.
//! - Where surfaces push on the tree, bone lengths must be between 2^-7 and 2^10, and
//!   stiffnesses between 2^-30 and 2^40.
//! - Add up the bone lengths along the path from the root to each bone's tip. That
//!   bone must be at least a millionth as long as the total.
//!
//! ### Memory
//!
//! Scratch is temporary memory shared by the workgroup. From `rigged_tree_begin` to
//! `rigged_tree_end`, a tree of `count` points holds `7 * count` four-byte words at the
//! stack end of `workgroup::scratch`. Allow extra space for anything else using scratch
//! at the same time.
//!
//! The default of 4 words per invocation is enough if only the tree uses scratch and the
//! workgroup has at least 1.75 invocations per point. For example, 32 points fit in
//! a workgroup of 64. If the default is too small, raise `SCRATCH_SIZE` (in words) when
//! creating the pipeline.
//!
//! WebGPU guarantees 16 KB of memory per workgroup. The tree uses 896 bytes for 32 points
//! or 7 KB for the maximum of 256 points.
//!
//! If the tree does not fit, `rigged_tree_ok` returns false and the springs stay unchanged.
//! Call `workgroup::scratch::scratch_report_exhaustion` to record the largest shortfall in words.
//!
//! The shader compiler must support the WGSL language feature `unrestricted_pointer_parameters`.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::spring::{SpringParams, anchored_spring_step_vec3f};
import nibe_gpu::animation::spring::SpringState_vec3f;
import nibe_gpu::bits::power_of_two::is_power_of_two_u32;
import nibe_gpu::collections::bitset::{bitset_mask, bitset_test};
import nibe_gpu::math::vector::{length_squared_vec3f, normalize_or_zero_vec3f};
import nibe_gpu::transforms::affine::{Similarity, similarity_compose};
import nibe_gpu::transforms::quaternion::{
    quat_conjugate,
    quat_from_rotation_vector,
    quat_identity,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_to_rotation_vector
};
import workgroup::arena::Allocation;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{scratch, scratch_acquire, scratch_release};

// In a stored pose, words 0 to 3 hold the rotation and words 4 to 6 hold the position
// relative to the root.
const words_per_point = 7u;
const max_points = 256u;

const no_pose = Similarity(vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0), 1.0);

// Ignore a push when the squared sine of the angle between the push and the lever is
// at or below this threshold.
const min_leverage_squared = 1e-6;

/// A tree held in scratch memory. Create it with `rigged_tree_begin`.
public struct RiggedTree {
    /// The scratch memory that holds the points. Its length is zero if the tree could not
    /// be created.
    allocation: Allocation,
}

/// One point of the tree, and the bone between it and its parent.
public struct RiggedTreePoint {
    /// Position at rest minus the parent's position at rest. Must not be zero. The root
    /// ignores this and all other fields.
    offset: vec3f,
    /// Number of the parent, which must be smaller than the point's own.
    parent: u32,
    /// Mass at the point. Must be positive.
    mass: f32,
    /// Distance that the bone's end gives per unit of force across it. Must be positive.
    compliance: f32,
    /// How the bone settles. At 0 it keeps swinging, and at 1 it returns without
    /// swinging. Must be nonnegative. Try 0.1 to 0.3.
    damping_ratio: f32,
    /// Largest turn from rest relative to the parent's bone, in radians. Must be positive
    /// and at most 1.5.
    max_angle: f32,
}

/// Connections and inertia for one point. Each invocation uses its own result from
/// `rigged_tree_connect`.
public struct RiggedTreeLinks {
    /// One bit for each point that this point carries, directly or indirectly.
    descendants: array<vec4u, 2>,
    /// Indices of ancestors 1, 2, 4 and successive powers of two up to 128 bones
    /// towards the root. Each index uses 8 bits.
    ancestors: vec2u,
    /// Number of the parent. The root is its own parent.
    parent: u32,
    /// Number of bones between the point and the root.
    depth: u32,
    /// Resistance to changes in rotation at rest. Sum each point's mass times its
    /// squared distance from the joint for this point and all its descendants.
    inertia: f32,
    /// Whether the tree is usable. The same in every invocation.
    valid: bool,
}

/// Reserves scratch memory for a tree of `count` points. Collective.
///
/// Every invocation must pass the same `count`, from 1 to `WORKGROUP_SIZE` and at
/// most 256. Counts outside that range fail without reporting a memory shortage.
/// Always call `rigged_tree_end` when finished, even if allocation fails.
@must_use
public fn rigged_tree_begin(count: u32, ctx: WorkgroupContext) -> RiggedTree {
    // A request for zero words fails without counting as a shortage.
    let words = select(0u, count * words_per_point, count <= min(WORKGROUP_SIZE, max_points));
    return RiggedTree(scratch_acquire(words, ctx));
}

/// Returns the connections and inertia for this invocation's point. Call this
/// collective once after `rigged_tree_begin` and again only when a parent, offset or
/// mass changes. It discards the poses, so call `rigged_tree_pose` next.
///
/// `point` describes this invocation's point. It is ignored in invocations without one.
///
/// The tree is not usable if a parent does not come before its child. `rigged_tree_ok` then
/// returns false in every invocation.
@must_use
public fn rigged_tree_connect(tree: RiggedTree, point: RiggedTreePoint, ctx: WorkgroupContext) -> RiggedTreeLinks {
    let count = point_count(tree);
    let has_point = ctx.index < count;
    let is_root = ctx.index == 0u;
    var links = RiggedTreeLinks();
    links.parent = select(point.parent, 0u, is_root);

    // Share parent indices, marking any parent that fails to precede its child.
    workgroupBarrier();
    if has_point {
        let ordered = is_root || links.parent < ctx.index;
        scratch[first_word(tree, ctx.index)] = select(max_points, links.parent, ordered);
    }
    workgroupBarrier();

    // Check every parent and mark descendants. Since parents come first, each
    // parent's bit is already known when processing its children.
    links.valid = count > 0u;
    for (var other = 1u; other < count; other++) {
        let above = scratch[first_word(tree, other)];
        links.valid = links.valid && above < max_points;
        if above < max_points && (above == ctx.index || carries(links, above)) {
            links.descendants[other / 128u][other / 32u % 4u] |= bitset_mask(other);
        }
    }

    // Walk to the root and note the points at distances that are powers of two. No walk is
    // longer than the number of points.
    if links.valid && has_point {
        var next = ctx.index;
        for (var bones = 0u; bones < count && next != 0u; bones++) {
            next = scratch[first_word(tree, next)];
            links.depth++;
            if is_power_of_two_u32(links.depth) {
                let slot = firstTrailingBit(links.depth);
                links.ancestors[slot / 4u] |= next << (slot % 4u * 8u);
            }
        }
    }
    workgroupBarrier();

    // Place the tree at rest, and share the masses in place of the rotations.
    _ = rigged_tree_pose(tree, links, point, vec3f(0.0), no_pose, ctx);
    let usable = holds_point(tree, links, ctx);
    if usable {
        scratch[first_word(tree, ctx.index)] = bitcast<u32>(point.mass);
    }
    workgroupBarrier();
    if usable {
        let joint = load_position(tree, links.parent);
        for (var other = ctx.index; other < count; other++) {
            if other == ctx.index || carries(links, other) {
                let mass = bitcast<f32>(scratch[first_word(tree, other)]);
                links.inertia += mass * length_squared_vec3f(load_position(tree, other) - joint);
            }
        }
    }
    workgroupBarrier();
    return links;
}

/// Returns whether the tree fits in memory and passed the parent checks in
/// `rigged_tree_connect`. All invocations get the same answer. If false, poses have
/// no rotation or translation and spring states stay unchanged.
///
/// Do not use the answer to skip collective calls or barriers. Compilers cannot tell that it
/// is the same everywhere.
@must_use
public fn rigged_tree_ok(tree: RiggedTree, links: RiggedTreeLinks) -> bool {
    return point_count(tree) > 0u && links.valid;
}

/// Computes all point positions and returns the pose of this invocation's point. This
/// is a workgroup collective.
///
/// - `point` describes this invocation's point.
/// - `bend` is the `position` of its spring state. The root ignores it.
/// - `root` is the pose of the whole tree. Its scale must be 1.
///
/// The translation is the position of the point. The rotation is that of its bone, from rest.
/// Without a point, the result has no rotation or translation.
@must_use
public fn rigged_tree_pose(
    tree: RiggedTree,
    links: RiggedTreeLinks,
    point: RiggedTreePoint,
    bend: vec3f,
    root: Similarity,
    ctx: WorkgroupContext,
) -> Similarity {
    let count = point_count(tree);
    let has_point = holds_point(tree, links, ctx);

    // Start with the pose relative to the parent. Add the root translation last so
    // large scene coordinates do not round away short bones.
    var pose = Similarity(quat_identity, vec3f(0.0), 1.0);
    if has_point {
        if ctx.index == 0u {
            pose.rotation = root.rotation;
        } else {
            let turn = quat_from_rotation_vector(bend);
            pose = Similarity(turn, quat_rotate(turn, point.offset), 1.0);
        }
    }
    workgroupBarrier();
    if has_point {
        store_pose(tree, ctx.index, pose);
    }
    workgroupBarrier();

    // Each round combines the current pose with an ancestor's pose, doubling the
    // number of bones covered until the path reaches the root.
    for (var reach = 1u; reach < count; reach *= 2u) {
        let extend = has_point && links.depth >= reach;
        if extend {
            pose = similarity_compose(load_pose(tree, ancestor(links, reach)), pose);
            pose.rotation = quat_normalize(pose.rotation);
        }
        workgroupBarrier();
        if extend {
            store_pose(tree, ctx.index, pose);
        }
        workgroupBarrier();
    }
    if has_point {
        pose.translation += root.translation;
    }
    return pose;
}

/// Returns the spring state of this invocation's bone after `dt` seconds. Collective. Call
/// `rigged_tree_pose` first, with the same states.
///
/// - `point` describes this invocation's point, and `state` is its spring state.
/// - Apply `force` in scene coordinates. For wind, multiply the wind velocity at the
///   point by its mass and a drag rate. Sampling locally lets branches sway
///   independently. Leave out gravity because the modelled shape already accounts for
///   it.
/// - `dt` is in seconds and must be nonnegative and the same in every invocation. With zero,
///   only `max_angle` is applied.
///
/// The force stays constant throughout the step. The motion stays stable for any `dt`, also
/// when it varies between frames. The states of the root and of invocations without a point do
/// not change.
@must_use
public fn rigged_tree_step(
    tree: RiggedTree,
    links: RiggedTreeLinks,
    point: RiggedTreePoint,
    state: SpringState_vec3f,
    force: vec3f,
    dt: f32,
    ctx: WorkgroupContext,
) -> SpringState_vec3f {
    let has_point = holds_point(tree, links, ctx);
    var own = Similarity(quat_identity, vec3f(0.0), 1.0);
    var base = own;
    workgroupBarrier();
    if has_point {
        own = load_pose(tree, ctx.index);
        base = load_pose(tree, links.parent);
    }
    workgroupBarrier();

    // Temporarily store the force in the rotation's scratch words.
    if has_point {
        store_vec4(tree, ctx.index, vec4f(force, 0.0));
    }
    workgroupBarrier();

    // Sum the torque from forces on this point and its descendants. Also sum the
    // maximum torque each force could exert at its current distance from the joint.
    let has_bone = has_point && ctx.index > 0u;
    var torque = vec3f(0.0);
    var most_torque = 0.0;
    if has_bone {
        for (var other = ctx.index; other < point_count(tree); other++) {
            if other == ctx.index || carries(links, other) {
                let lever = load_position(tree, other) - base.translation;
                let push = load_vec4(tree, other).xyz;
                torque += cross(lever, push);
                most_torque += length(lever) * length(push);
            }
        }
    }
    workgroupBarrier();
    if has_bone {
        scratch[first_word(tree, ctx.index) + 3u] = bitcast<u32>(most_torque);
    }
    workgroupBarrier();

    var next = state;
    if has_bone {
        // As connected bones turn, `hold` bounds the change in torque per radian for
        // the current lever lengths. A second spring centred on the current bend
        // resists overshoot without shifting the equilibrium of the original spring
        // and applied forces.
        var hold = f32(links.depth) * most_torque;
        for (var other = ctx.index + 1u; other < point_count(tree); other++) {
            if carries(links, other) {
                hold += bitcast<f32>(scratch[first_word(tree, other) + 3u]);
            }
        }

        // Turn the bone as a damped spring, relative to its parent.
        let stiffness = bone_stiffness(point);
        let combined = stiffness + hold;
        let spring = SpringParams(sqrt(combined / links.inertia), point.damping_ratio * sqrt(stiffness / combined));
        let pull = torque_along_bend(state.position, quat_rotate(quat_conjugate(base.rotation), torque));

        // Measure from the current bend, where the second spring is at rest.
        let start = SpringState_vec3f(vec3f(0.0), state.velocity);
        let acceleration = (pull - stiffness * state.position) / links.inertia;
        next = anchored_spring_step_vec3f(start, acceleration, spring, dt);
        next.position += state.position;
        next = limit_bone(point, next);
    }
    workgroupBarrier();

    // Restore the pose.
    if has_point {
        store_vec4(tree, ctx.index, own.rotation);
    }
    workgroupBarrier();
    return next;
}

/// Returns this bone's spring state after correcting surface overlaps across the
/// tree. Before this collective, call `rigged_tree_pose` with the same states.
///
/// - `point` describes this invocation's point, and `state` is its spring state.
/// - `radius` is half the thickness of the branch at the point, a nonnegative length.
/// - `surface` is the surface sampled at the point, in scene coordinates.
/// - `max_turn` is the most that this bone may turn in one call, in radians. It must be from
///   0 to 1.5. Try 0.2.
///
/// A point overlaps when `surface.distance` is less than `radius`. The bones between
/// that point and the root turn to clear the overlap. Softer bones turn more.
///
/// One call clears a small overlap at a single point. Deep overlaps or several
/// contacts can take a few calls, so a fast object can sink in briefly. Wind or stiff
/// branches can keep points slightly inside a surface. Repeat `rigged_tree_pose` and
/// `rigged_tree_push` together to reduce the overlap.
///
/// The bend limit `max_angle` takes priority. If a soft bone reaches it, stiffer
/// bones do not make up the missing turn and the tree stays inside the surface. Allow
/// a generous `max_angle` for bones that need to respond to contact.
///
/// While a surface holds the tree, how the bend is shared between the bones is only
/// approximate.
///
/// Each bone also loses the velocity that would turn it back, except that a bone which reaches
/// `max_angle` may keep some of it. The tree does not take on the surface's velocity, bounce
/// or rub against it. Only points are tested, so place them closer together than the objects
/// that should move the tree.
///
/// A zero normal has no effect. A push along the bones, within about 0.06 degrees, cannot turn
/// them. The states of the root and of invocations without a point do not change.
@must_use
public fn rigged_tree_push(
    tree: RiggedTree,
    links: RiggedTreeLinks,
    point: RiggedTreePoint,
    state: SpringState_vec3f,
    radius: f32,
    surface: SurfaceSample_3d,
    max_turn: f32,
    ctx: WorkgroupContext,
) -> SpringState_vec3f {
    let has_point = holds_point(tree, links, ctx);
    let has_bone = has_point && ctx.index > 0u;
    var own = Similarity(quat_identity, vec3f(0.0), 1.0);
    var base = own;
    var stiffness = 1.0;
    if has_bone {
        stiffness = bone_stiffness(point);
    }
    workgroupBarrier();
    if has_point {
        own = load_pose(tree, ctx.index);
        base = load_pose(tree, links.parent);
    }
    workgroupBarrier();

    // Temporarily store stiffness and the parent index in the rotation's scratch
    // words.
    if has_point {
        let first = first_word(tree, ctx.index);
        scratch[first] = bitcast<u32>(stiffness);
        scratch[first + 1u] = links.parent;
    }
    workgroupBarrier();

    // Find the force that moves this point out of the surface. Turning all bones down to the
    // root by their share moves it by `give * force + curve * force^2 / 2` along the normal.
    // The second part matters when the push points nearly along a bone.
    var force = 0.0;
    let depth = radius - surface.distance;
    if has_bone && depth > 0.0 {
        var give = 0.0;
        var curve = 0.0;
        var path = vec3f(0.0);
        var bone = ctx.index;
        for (var bones = 0u; bones < links.depth; bones++) {
            let first = first_word(tree, bone);
            let resistance = bitcast<f32>(scratch[first]);
            bone = scratch[first + 1u];
            let lever = own.translation - load_position(tree, bone);
            let turn = leverage(lever, surface.normal) / resistance;
            let arc = cross(turn, lever);
            give += dot(arc, surface.normal);
            curve += dot(cross(turn, arc + 2.0 * path), surface.normal);
            path += arc;
        }
        if give > 0.0 {
            // Below -1, the bones cannot lift the point that far. Lift it as far as they can.
            let bowing = 2.0 * (curve / give) * (depth / give);
            let lift = depth / max(-bowing, 1.0);
            force = 2.0 * (lift / give) / (1.0 + sqrt(max(1.0 + bowing, 0.0)));
        }
    }
    workgroupBarrier();
    if has_point {
        store_vec4(tree, ctx.index, vec4f(surface.normal, force));
    }
    workgroupBarrier();

    var next = state;
    if has_bone {
        // Average the requested turns, weighting each by its angle. This keeps
        // several contacts with one object from multiplying the turn.
        var weighted = vec3f(0.0);
        var total = 0.0;
        for (var other = ctx.index; other < point_count(tree); other++) {
            if other == ctx.index || carries(links, other) {
                let lever = load_position(tree, other) - base.translation;
                let push = load_vec4(tree, other);
                let turn = leverage(lever, push.xyz) * (push.w / stiffness);
                let angle = length(turn);
                weighted += turn * angle;
                total += angle;
            }
        }
        if total > 0.0 {
            next = turn_bone(state, quat_rotate(quat_conjugate(base.rotation), weighted / total), max_turn);
        }
        next = limit_bone(point, next);
    }
    workgroupBarrier();

    // Restore the pose.
    if has_point {
        store_vec4(tree, ctx.index, own.rotation);
    }
    workgroupBarrier();
    return next;
}

/// Releases the tree's scratch memory. Collective. Call it once for every
/// `rigged_tree_begin`, also when `rigged_tree_ok` is false.
///
/// First release everything acquired from the stack end of `workgroup::scratch` after
/// this tree, including newer trees. Otherwise the tree's memory stays reserved.
public fn rigged_tree_end(tree: RiggedTree, ctx: WorkgroupContext) {
    // Releasing a failed allocation has no effect.
    _ = scratch_release(tree.allocation, ctx);
}

// Returns the point count, or zero if allocation failed. Chrome recognises the count
// as uniform across the workgroup because the allocation is uniform.
fn point_count(tree: RiggedTree) -> u32 {
    return tree.allocation.length / words_per_point;
}

// Returns whether this invocation has a point in a usable tree.
fn holds_point(tree: RiggedTree, links: RiggedTreeLinks, ctx: WorkgroupContext) -> bool {
    return rigged_tree_ok(tree, links) && ctx.index < point_count(tree);
}

// Returns whether `other` is a descendant of this point. Its index must be below 256.
fn carries(links: RiggedTreeLinks, other: u32) -> bool {
    return bitset_test(links.descendants[other / 128u][other / 32u % 4u], other);
}

// Returns the ancestor `reach` bones towards the root. Use a power of two no greater
// than the point's depth.
fn ancestor(links: RiggedTreeLinks, reach: u32) -> u32 {
    let slot = firstTrailingBit(reach);
    return (links.ancestors[slot / 4u] >> (slot % 4u * 8u)) & 255u;
}

// Returns the torque needed to turn a bone by one radian.
fn bone_stiffness(point: RiggedTreePoint) -> f32 {
    return length_squared_vec3f(point.offset) / point.compliance;
}

// Returns the torque of a force of 1 along the unit vector `direction` at the end of `lever`,
// or zero if the two are almost in line. A zero direction gives zero.
fn leverage(lever: vec3f, direction: vec3f) -> vec3f {
    let torque = cross(lever, direction);
    let enough = length_squared_vec3f(torque) > min_leverage_squared * length_squared_vec3f(lever);
    return select(vec3f(0.0), torque, enough);
}

// Converts torque into the force on each component of `bend`. Once the bone bends,
// the rotation axes for those components also change. The transpose of the rotation
// vector's left Jacobian accounts for that change.
fn torque_along_bend(bend: vec3f, torque: vec3f) -> vec3f {
    let angle = length(bend);
    if angle < 1e-4 {
        return torque - 0.5 * cross(bend, torque);
    }
    let axis = bend / angle;

    // Get the sine from the half angle in the quaternion, which is more accurate for small
    // angles than `sin` has to be.
    let half_turn = quat_from_rotation_vector(bend);
    let half_sine = length(half_turn.xyz);
    let along = 2.0 * half_sine * half_turn.w / angle;
    let across = 2.0 * half_sine * half_sine / angle;
    return along * torque + (1.0 - along) * dot(axis, torque) * axis - across * cross(axis, torque);
}

// Clamp bends beyond the maximum angle and remove velocity in both directions along
// the bend. Removing even the return motion prevents trembling when step length
// varies.
fn limit_bone(point: RiggedTreePoint, state: SpringState_vec3f) -> SpringState_vec3f {
    let angle = length(state.position);
    if angle <= point.max_angle {
        return state;
    }
    let outward = state.position / angle;
    return SpringState_vec3f(outward * point.max_angle, state.velocity - outward * dot(state.velocity, outward));
}

// Apply `turn` relative to the parent, limiting the angle to `max_turn`. Remove the
// velocity component that would undo the turn.
fn turn_bone(state: SpringState_vec3f, turn: vec3f, max_turn: f32) -> SpringState_vec3f {
    let angle = length(turn);
    if angle == 0.0 || max_turn == 0.0 {
        return state;
    }
    let axis = turn / angle;
    let applied = quat_from_rotation_vector(axis * min(angle, max_turn));
    let bend = quat_to_rotation_vector(quat_mul(applied, quat_from_rotation_vector(state.position)));

    // The direction in which the rotation vector turns the bone fastest about the axis.
    let along = normalize_or_zero_vec3f(torque_along_bend(bend, axis));
    return SpringState_vec3f(bend, state.velocity - along * min(dot(state.velocity, along), 0.0));
}

// Returns the index of a point's first word in scratch memory.
fn first_word(tree: RiggedTree, point: u32) -> u32 {
    return tree.allocation.first + point * words_per_point;
}

// Returns words 0 to 3 of an existing point.
fn load_vec4(tree: RiggedTree, point: u32) -> vec4f {
    let first = first_word(tree, point);
    return bitcast<vec4f>(vec4u(scratch[first], scratch[first + 1u], scratch[first + 2u], scratch[first + 3u]));
}

// Replaces words 0 to 3 of an existing point.
fn store_vec4(tree: RiggedTree, point: u32, value: vec4f) {
    let first = first_word(tree, point);
    let words = bitcast<vec4u>(value);
    scratch[first] = words.x;
    scratch[first + 1u] = words.y;
    scratch[first + 2u] = words.z;
    scratch[first + 3u] = words.w;
}

fn load_position(tree: RiggedTree, point: u32) -> vec3f {
    let first = first_word(tree, point) + 4u;
    return bitcast<vec3f>(vec3u(scratch[first], scratch[first + 1u], scratch[first + 2u]));
}

fn load_pose(tree: RiggedTree, point: u32) -> Similarity {
    return Similarity(load_vec4(tree, point), load_position(tree, point), 1.0);
}

fn store_pose(tree: RiggedTree, point: u32, pose: Similarity) {
    store_vec4(tree, point, pose.rotation);
    let first = first_word(tree, point) + 4u;
    let words = bitcast<vec3u>(pose.translation);
    scratch[first] = words.x;
    scratch[first + 1u] = words.y;
    scratch[first + 2u] = words.z;
}
