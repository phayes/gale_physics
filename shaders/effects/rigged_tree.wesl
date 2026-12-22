//! Bend trees and large plants whose branches have several joints, with one workgroup
//! working on one tree.
//!
//! The tree is a set of points joined by straight bones. Each bone runs from a point to its
//! parent and turns at the parent's end, where a damped spring pulls it back to its rest
//! direction. Turning a bone carries along everything that grows from it. A push on a twig
//! also bends the branches below it, down to the trunk. For plants whose stems bend
//! independently, `gale_physics::effects::plant` is cheaper.
//!
//! Each invocation looks after one point. Store a `SpringState_vec3f` for each point and
//! start it at zero. Its `position` is the bone's turn from rest relative to the parent's
//! bone: a vector along the axis of the turn, whose length is the angle in radians. Its
//! `velocity` is how fast that vector changes, in radians per second.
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
//! Number the points so that every parent comes before its children. Point 0 is the root,
//! which never bends. Place the others where branches fork, along branches that should
//! curve, and at the tips. The most is 256 points, and the workgroup needs at least as many
//! invocations as the tree has points. A point can have any number of children.
//!
//! A branch that grows from the middle of a bone needs a point at its base. Make the bone's
//! far end the parent of that point, and give it a tiny `compliance`, such as a thousandth of
//! the others. The branch then moves with the bone. In this way 32 points are enough for
//! about 10 branches, and 64 for about 20.
//!
//! To save points, leave out the smallest twigs and attach their vertices to the bone that
//! carries them. They then move with the branch, but do not sway on their own. Animate them
//! with `gale_physics::effects::plant` if they should.
//!
//! ### Choose stiffness and mass
//!
//! `compliance` is the distance that the bone's end gives per unit of force across it. For a
//! round branch, use `length^3 / (stiffness * thickness^4)`, with the same stiffness for the
//! whole tree, so that twigs give far more than the trunk. A branch made of one bone gives up
//! to three times as much as the same branch made of many.
//!
//! Give each point the mass of about half of every bone that meets there. For the same force,
//! mass only sets how fast the tree sways.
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
//! - A moving twig does not jolt the branch that carries it. Only the forces that you pass
//!   in are handed down.
//! - A bone resists twisting about its own length as much as bending.
//! - Bending does not change how fast a tree sways.
//! - For each bone, three values must stay between 2^-60 and 2^60: its squared length divided
//!   by its compliance, the sum of mass times squared distance over all points that it carries,
//!   and the same sum of force times distance. Forces may also be zero.
//! - Call these three values stiffness, inertia and push, and let `load` be the largest push of
//!   any bone times the number of points. For each bone, `(stiffness + load) / inertia` must be
//!   at most 2^60, and `dt` times its square root at most 65536.
//! - If `load` is more than ten thousand times a bone's stiffness, rounding can keep that bone
//!   from settling at the right angle for as long as the push lasts.
//! - Where surfaces push on the tree, bone lengths must be between 2^-7 and 2^10, and
//!   stiffnesses between 2^-30 and 2^40.
//! - No bone may be shorter than a millionth of the length of all bones from the root to its
//!   end, added up.
//!
//! ### Memory
//!
//! A tree needs 7 words of `workgroup::scratch` per point, more than the default of 4 per
//! invocation. Raise the scratch size to at least 7 words per point. If the tree does not
//! fit, `rigged_tree_ok` is false and `workgroup::scratch::scratch_report_exhaustion` reports
//! how many words are missing.
//!
//! These functions need the WGSL language feature `unrestricted_pointer_parameters`.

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

// Between calls, each point keeps its rotation in words 0 to 3, and in words 4 to 6 its
// position relative to the root.
const words_per_point = 7u;
const max_points = 256u;

const no_pose = Similarity(vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0), 1.0);

// Ignore a push that is this close to pointing along the bones, as a squared sine.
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

/// What one invocation knows about the place of its point in the tree. Create it with
/// `rigged_tree_connect`. It differs between invocations.
public struct RiggedTreeLinks {
    /// One bit for each point that this point carries, directly or indirectly.
    descendants: array<vec4u, 2>,
    /// The points 1, 2, 4, up to 128 bones closer to the root, with 8 bits each.
    ancestors: vec2u,
    /// Number of the parent. The root is its own parent.
    parent: u32,
    /// Number of bones between the point and the root.
    depth: u32,
    /// How hard the point's bone is to turn at rest, with everything it carries: the sum of
    /// mass times squared distance from the joint.
    inertia: f32,
    /// Whether the tree is usable. The same in every invocation.
    valid: bool,
}

/// Reserves scratch memory for a tree of `count` points. Collective.
///
/// `count` must be from 1 to `WORKGROUP_SIZE`, at most 256, and the same in every
/// invocation. Any other count fails without being reported as missing memory. Call
/// `rigged_tree_end` when finished, also if this fails.
@must_use
public fn rigged_tree_begin(count: u32, ctx: WorkgroupContext) -> RiggedTree {
    // A request for zero words fails without counting as a shortage.
    let words = select(0u, count * words_per_point, count <= min(WORKGROUP_SIZE, max_points));
    return RiggedTree(scratch_acquire(words, ctx));
}

/// Works out how the points are connected and how the weight is spread. Collective. Call it
/// once after `rigged_tree_begin`, and again only when a parent, offset or mass changes. It
/// discards the poses, so call `rigged_tree_pose` next.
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

    // Publish the parents. Mark one that does not come first.
    workgroupBarrier();
    if has_point {
        let ordered = is_root || links.parent < ctx.index;
        scratch[first_word(tree, ctx.index)] = select(max_points, links.parent, ordered);
    }
    workgroupBarrier();

    // Check all parents, and collect the points that this one carries. A parent comes first,
    // so its bit is already known.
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

/// Returns whether the tree fits in memory and `rigged_tree_connect` accepted it. All
/// invocations receive the same answer. If it is false, poses have no rotation or
/// translation, and states stay as they are.
///
/// Do not use the answer to skip collective calls or barriers. Compilers cannot tell that it
/// is the same everywhere.
@must_use
public fn rigged_tree_ok(tree: RiggedTree, links: RiggedTreeLinks) -> bool {
    return point_count(tree) > 0u && links.valid;
}

/// Works out where every point is, and returns the pose of this invocation's point.
/// Collective.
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

    // Start with the pose relative to the parent. Leave out where the root is until the end,
    // because small bones would get lost next to large coordinates.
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

    // In each round, a pose that covers some bones takes on the pose of the point below them,
    // which covers as many again. All poses reach the root after a few rounds.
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
/// - `force` pushes the point, in scene directions. For wind, multiply its velocity by the
///   mass and a drag rate. Sample it where the point is, so that branches do not all sway in
///   step. Leave out gravity, because the modelled shape already includes it.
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

    // Lend the words of the rotation to the force.
    if has_point {
        store_vec4(tree, ctx.index, vec4f(force, 0.0));
    }
    workgroupBarrier();

    // Add up the turning effect on everything that this bone carries, and the largest effect
    // that the same forces could have at any angle.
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
        // The torque changes while this bone and its relatives turn. `hold` bounds that change
        // per radian, for levers as long as they are now. Adding it as a second spring, which
        // pulls towards the current turn, keeps the bones from overshooting and does not move
        // the balance point.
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

/// Returns the spring state of this invocation's bone after pushing the tree out of
/// surfaces. Collective. Call `rigged_tree_pose` first, with the same states.
///
/// - `point` describes this invocation's point, and `state` is its spring state.
/// - `radius` is half the thickness of the branch at the point, a nonnegative length.
/// - `surface` is the surface sampled at the point, in scene coordinates.
/// - `max_turn` is the most that this bone may turn in one call, in radians. It must be from
///   0 to 1.5. Try 0.2.
///
/// A point overlaps the surface when `surface.distance` is less than `radius`. The bones
/// from there to the root then turn to clear the overlap. Soft bones turn the most. Small
/// overlaps of one point are cleared in one call. Several overlapping points or a deep
/// overlap can take a few calls, so a fast object can sink in briefly. If the wind or a stiff
/// tree presses points against a surface, they can stay a little inside it. Repeat
/// `rigged_tree_pose` and this call to bring them closer.
///
/// `max_angle` wins over the surface. If a soft bone reaches it, the stiffer bones do not take
/// over its share, and the tree stays inside the surface. Give bones that surfaces push on a
/// generous `max_angle`.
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

    // Lend the words of the rotation to the stiffness and the parent.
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
        // Each push asks for its own turn. Average them, counting large turns more, so that
        // several points on one object do not push the bone several times as far.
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
/// Release everything acquired from the stack end of `workgroup::scratch` after this tree
/// first, including newer trees. Otherwise the tree's memory stays reserved.
public fn rigged_tree_end(tree: RiggedTree, ctx: WorkgroupContext) {
    // Releasing a failed allocation has no effect.
    _ = scratch_release(tree.allocation, ctx);
}

// Returns the number of points, or zero if the tree could not be created. Chrome accepts the
// result as the same in every invocation because the allocation is.
fn point_count(tree: RiggedTree) -> u32 {
    return tree.allocation.length / words_per_point;
}

// Returns whether this invocation has a point in a usable tree.
fn holds_point(tree: RiggedTree, links: RiggedTreeLinks, ctx: WorkgroupContext) -> bool {
    return rigged_tree_ok(tree, links) && ctx.index < point_count(tree);
}

// Returns whether `other`, which must be below 256, grows from this invocation's point.
fn carries(links: RiggedTreeLinks, other: u32) -> bool {
    return bitset_test(links.descendants[other / 128u][other / 32u % 4u], other);
}

// Returns the point that is `reach` bones closer to the root. `reach` must be a power of two
// and at most the depth.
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

// Returns how strongly `torque` pushes on each component of the rotation vector `bend`. While a
// bone is bent, changing one component turns it about a slightly different axis. This applies
// the transposed left Jacobian of the rotation vector.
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

// Applies the largest angle of a bone. A bone beyond it stops there: also dropping velocity
// that points back keeps it from trembling when the time step varies.
fn limit_bone(point: RiggedTreePoint, state: SpringState_vec3f) -> SpringState_vec3f {
    let angle = length(state.position);
    if angle <= point.max_angle {
        return state;
    }
    let outward = state.position / angle;
    return SpringState_vec3f(outward * point.max_angle, state.velocity - outward * dot(state.velocity, outward));
}

// Turns a bone by the rotation vector `turn`, given relative to its parent and shortened to
// `max_turn`. Removes the velocity that would undo the turn.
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
