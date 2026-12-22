// Simulate one tree per workgroup for one frame. Apply wind, correct ground
// collisions and store each point's position.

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
import nibe_gpu::transforms::affine::Similarity;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_report_exhaustion;

@group(0) @binding(0) var<storage> points: array<RiggedTreePoint>;
@group(0) @binding(1) var<storage> roots: array<Similarity>;
@group(0) @binding(2) var<storage, read_write> states: array<SpringState_vec3f>;
@group(0) @binding(3) var<storage, read_write> poses: array<Similarity>;
@group(0) @binding(4) var<storage, read_write> missing: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let slot = group.x * WORKGROUP_SIZE + ctx.index;
    let point = points[slot];
    let root = roots[group.x];
    var state = states[slot];

    let tree = rigged_tree_begin(WORKGROUP_SIZE, ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    _ = rigged_tree_pose(tree, links, point, state.position, root, ctx);
    state = rigged_tree_step(tree, links, point, state, vec3f(3.0, 0.0, 1.0) * point.mass, 0.016, ctx);
    let moved = rigged_tree_pose(tree, links, point, state.position, root, ctx);
    let ground = SurfaceSample_3d(moved.translation.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    state = rigged_tree_push(tree, links, point, state, 0.02, ground, 0.2, ctx);
    let drawn = rigged_tree_pose(tree, links, point, state.position, root, ctx);
    if rigged_tree_ok(tree, links) {
        states[slot] = state;
        poses[slot] = drawn;
    }
    rigged_tree_end(tree, ctx);
    scratch_report_exhaustion(&missing, ctx);
}
