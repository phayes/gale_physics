//! Bend small trees in the wind and around the capsule, with several joints per branch.
//!
//! Each workgroup simulates one tree of 32 points. Allocate 64 bytes per point and start the
//! buffer at zero for trees at rest.
//!
//! When you create the pipeline, set `WORKGROUP_SIZE` to at least the number of points per
//! tree, and `SCRATCH_SIZE` to 7 words per point. The browser or other WebGPU implementation
//! must support the WGSL language feature `unrestricted_pointer_parameters`.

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
import gale_physics::fields::wind::wind_velocity;
import nibe_gpu::animation::spring::SpringState_vec3f;
import nibe_gpu::transforms::affine::Similarity;
import nibe_gpu::transforms::quaternion::quat_identity;
import package::scene::{Scene, capsule_surface, random};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

/// State of one tree point and the segment (bone) connecting it to its parent. Each
/// point takes 64 bytes.
public struct TreePoint {
    /// Bend of the segment and its rate of change.
    state: SpringState_vec3f,
    /// World position in metres and rotation used to draw the segment.
    pose: Similarity,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> tree_points: array<TreePoint>;

/// Number of points in each tree. Match this value in `demo/main.js` and
/// `examples/link_demo.rs`.
public const points_per_tree = 32u;

// Points 0 to 4 form the trunk. The rest form nine branches of three points.
const trunk_points = 5u;
const wind_drag_rate = 1.5;

// Newtons per square metre. Real wood is about twenty times as stiff.
const wood_stiffness = 5e8;
const wood_density = 700.0;

/// Returns the parent index. The root is its own parent. All other parents have smaller
/// indices than their children.
@must_use
public fn tree_parent(point: u32) -> u32 {
    if point < trunk_points || (point - trunk_points) % 3u != 0u {
        return max(point, 1u) - 1u;
    }
    return 2u + (point - trunk_points) / 3u % 3u;
}

/// Returns the radius of the wood at a point, in metres.
@must_use
public fn tree_radius(point: u32) -> f32 {
    if point < trunk_points {
        return 0.055 - 0.009 * f32(point);
    }
    return 0.016 - 0.005 * f32((point - trunk_points) % 3u);
}

// Returns the root of a tree. The trees stand in a row behind the grass.
fn tree_root(tree: u32) -> vec3f {
    let shift = random(tree, 0u, 14u);
    return vec3f(2.4 * f32(tree) - 6.0 + 0.8 * shift.x, 0.0, -4.5 - 1.5 * shift.y);
}

// Returns the position of a point at rest, measured from its parent.
fn tree_offset(tree: u32, point: u32) -> vec3f {
    let form = random(point, tree, 15u);
    if point < trunk_points {
        return vec3f(0.12 * (form.x - 0.5), 0.55, 0.12 * (form.z - 0.5));
    }

    // Turn each branch by the golden angle, and let it rise more steeply towards its tip.
    let branch = (point - trunk_points) / 3u;
    let along = f32((point - trunk_points) % 3u);
    let angle = 2.4 * f32(branch) + 0.5 * form.x;
    let rise = 0.45 + 0.25 * along;
    return vec3f(cos(angle), rise, sin(angle)) * mix(0.26, 0.36, form.y);
}

// Returns the point's attachment, mass and bending properties for the simulation.
fn describe_point(tree: u32, point: u32) -> RiggedTreePoint {
    let offset = tree_offset(tree, point);
    let bone_length = length(offset);
    let radius = tree_radius(point);

    // Model each segment as a round rod fixed at one end. Its tip deflects by length^3
    // / (3 * stiffness * pi / 4 * radius^4) per unit of sideways force. Add 0.02 kg to
    // each segment to account for leaves near the tips.
    let compliance = bone_length * bone_length * bone_length / (2.36 * wood_stiffness * pow(radius, 4.0));
    let mass = wood_density * 3.14 * radius * radius * bone_length + 0.02;
    return RiggedTreePoint(offset, tree_parent(point), mass, compliance, 0.12, 0.7);
}

// Update one tree per workgroup, with one point per invocation.
@compute @workgroup_size(WORKGROUP_SIZE)
fn step_trees(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let slot = group.x * points_per_tree + ctx.index;
    let has_point = ctx.index < points_per_tree && slot < arrayLength(&tree_points);
    let point = describe_point(group.x, ctx.index);
    let root = Similarity(quat_identity, tree_root(group.x), 1.0);
    var state = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    if has_point {
        state = tree_points[slot].state;
    }

    // Sample the wind at each point. Use `sail` in kilograms in place of the segment's
    // mass for wind drag so leafy branches catch more wind than the heavier trunk.
    let tree = rigged_tree_begin(points_per_tree, ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    let start = rigged_tree_pose(tree, links, point, state.position, root, ctx);
    let sail = select(0.05, 0.25, ctx.index >= trunk_points);
    let force = sail * wind_drag_rate * wind_velocity(start.translation, scene.wind);
    state = rigged_tree_step(tree, links, point, state, force, scene.dt, ctx);

    // Push the branches around the capsule, then work out where to draw them.
    let moved = rigged_tree_pose(tree, links, point, state.position, root, ctx);
    let surface: SurfaceSample_3d = capsule_surface(scene, moved.translation);
    state = rigged_tree_push(tree, links, point, state, tree_radius(ctx.index), surface, 0.2, ctx);
    let drawn = rigged_tree_pose(tree, links, point, state.position, root, ctx);
    if rigged_tree_ok(tree, links) && has_point {
        tree_points[slot] = TreePoint(state, drawn);
    }
    rigged_tree_end(tree, ctx);
}
