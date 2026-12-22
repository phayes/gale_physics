//! Bend a tree in the wind and let a rope swing pull on one of its lower limbs.
//!
//! Dispatch one workgroup per tree before updating the swing. Allocate 64 bytes per point
//! and zero the buffer to start at rest. Each tree reads the same two rope points at
//! binding 2 to find the direction of the pull.
//!
//! Set `WORKGROUP_SIZE` to at least `points_per_tree`. For `SCRATCH_SIZE`, reserve seven
//! 32-bit words of shared memory per point. The shader requires the WGSL language feature
//! `unrestricted_pointer_parameters`.

import gale_physics::dynamics::particle::ParticleState_3d;
import gale_physics::effects::rigged_tree::{
    RiggedTreePoint,
    rigged_tree_begin,
    rigged_tree_connect,
    rigged_tree_end,
    rigged_tree_ok,
    rigged_tree_pose,
    rigged_tree_step
};
import gale_physics::fields::wind::wind_velocity;
import nibe_gpu::animation::spring::SpringState_vec3f;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::transforms::affine::Similarity;
import nibe_gpu::transforms::quaternion::quat_identity;
import package::scene::{Scene, random};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

/// One point on the tree and the segment joining it to its parent. Each point uses 64 bytes.
public struct TreePoint {
    /// Rotation of the segment relative to its resting angle and how fast it is changing.
    state: SpringState_vec3f,
    /// World position in metres and rotation used to draw the segment.
    pose: Similarity,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> tree_points: array<TreePoint>;
// Read the top of the rope from the previous swing update.
@group(0) @binding(2) var<storage> swing_points: array<ParticleState_3d>;

/// Number of points in each tree. Match this value in `demo/main.js`, `demo/benchmark.js` and
/// `examples/link_demo.rs`.
public const points_per_tree = 64u;
/// Index of the point where the rope is tied. Match this value in `demo/benchmark.js`.
public const swing_limb_point = 8u;

/// First point that carries leaves. The trunk and the inner part of the limb are bare.
public const first_leafy_point = 9u;

// Points 0 to 5 form the trunk and 6 to 9 form the limb that holds the swing.
// The next 24 points form eight branches. Each of the last 30 points adds a twig.
const first_limb_point = 6u;
const first_branch_point = 10u;
const first_twig = 34u;

const wind_drag_rate = 1.5;

// Force in newtons along the first link of the rope when it has a direction.
const swing_pull = 300.0;

// Lower stiffness, in newtons per square metre, lets the branches bend farther.
const wood_stiffness = 5e8;
const wood_density = 700.0;

// At 0, branches keep swaying after a gust. At 1, they return to rest without
// swaying. The rope still tugs on its branch as long as it swings.
const damping_ratio = 0.12;

// World position of the base of the trunk, in metres.
const tree_root = vec3f(5.6, 0.0, -3.9);

/// Returns the index of the next point towards the root. Point 0 is the root and returns
/// itself. Every other point has a parent with a smaller index.
@must_use
public fn tree_parent(point: u32) -> u32 {
    // The last two twigs grow from the end of the limb and the others from the branches.
    if point >= first_twig + 28u {
        return first_branch_point - 1u;
    }
    if point >= first_twig {
        return first_branch_point + (point - first_twig) * 5u % 24u;
    }

    // The limb and the branches start on the upper half of the trunk.
    if point == first_limb_point {
        return 3u;
    }
    if point >= first_branch_point && (point - first_branch_point) % 3u == 0u {
        return 3u + (point - first_branch_point) / 3u % 3u;
    }
    return max(point, 1u) - 1u;
}

/// Returns the radius of the wood at a point, in metres.
@must_use
public fn tree_radius(point: u32) -> f32 {
    if point < first_limb_point {
        return 0.23 - 0.03 * f32(point);
    }
    if point < first_branch_point {
        return 0.09 - 0.014 * f32(point - first_limb_point);
    }
    if point < first_twig {
        return 0.055 - 0.014 * f32((point - first_branch_point) % 3u);
    }
    return 0.013;
}

// Returns the offset in metres from the parent to this point when the tree is at rest.
fn tree_offset(point: u32) -> vec3f {
    let form = random(point, 0u, 15u);
    if point < first_limb_point {
        return vec3f(0.16 * (form.x - 0.5), 0.75, 0.16 * (form.z - 0.5));
    }

    // Let the limb reach towards the camera and the middle of the field, clear of the trunk.
    if point < first_branch_point {
        let reach = array<f32, 4>(0.9, 0.7, 0.6, 0.6)[point - first_limb_point];
        return vec3f(-0.75 * reach, 0.06 + 0.02 * f32(point % 3u), 0.66 * reach);
    }

    // Space the branches and twigs about 137 degrees apart, with some random variation.
    // Each branch slopes upwards more steeply near its tip.
    let angle = 2.4 * f32(select(point, (point - first_branch_point) / 3u, point < first_twig)) + 0.6 * form.x;
    if point < first_twig {
        let along = f32((point - first_branch_point) % 3u);
        return vec3f(cos(angle), 0.35 + 0.2 * along, sin(angle)) * mix(0.55, 0.8, form.y);
    }
    return vec3f(cos(angle), 0.2 + 0.7 * form.z, sin(angle)) * mix(0.45, 0.65, form.y);
}

// Returns the point's attachment, mass and bending properties for the simulation.
fn describe_point(point: u32) -> RiggedTreePoint {
    let offset = tree_offset(point);
    let bone_length = length(offset);
    let radius = tree_radius(point);

    // Treat the segment as a round rod fixed at its base. Compliance measures how far the
    // tip bends per newton of sideways force. Longer, thinner segments bend farther.
    // Add 0.05 kg per segment to allow for foliage.
    let compliance = bone_length * bone_length * bone_length / (2.36 * wood_stiffness * pow(radius, 4.0));
    let mass = wood_density * 3.14 * radius * radius * bone_length + 0.05;
    return RiggedTreePoint(offset, tree_parent(point), mass, compliance, damping_ratio, 0.7);
}

// Update one tree per workgroup, with one point per invocation.
@compute @workgroup_size(WORKGROUP_SIZE)
fn step_tree(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let slot = group.x * points_per_tree + ctx.index;
    let has_point = ctx.index < points_per_tree && slot < arrayLength(&tree_points);
    let point = describe_point(ctx.index);
    let root = Similarity(quat_identity, tree_root, 1.0);
    var state = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    if has_point {
        state = tree_points[slot].state;
    }

    // Sample the wind at each point. A larger `sail` gives leafy segments five times
    // the wind force of bare wood at the same wind speed.
    let tree = rigged_tree_begin(points_per_tree, ctx);
    let links = rigged_tree_connect(tree, point, ctx);
    let start = rigged_tree_pose(tree, links, point, state.position, root, ctx);
    let sail = select(0.05, 0.25, ctx.index >= first_leafy_point);
    var force = sail * wind_drag_rate * wind_velocity(start.translation, scene.wind);

    // The swing pulls the limb along the top of its rope.
    if ctx.index == swing_limb_point {
        force += swing_pull * normalize_or_zero_vec3f(swing_points[1].position - swing_points[0].position);
    }
    state = rigged_tree_step(tree, links, point, state, force, scene.dt, ctx);

    // Use the updated bends to position the branches and the swing attachment for drawing.
    let drawn = rigged_tree_pose(tree, links, point, state.position, root, ctx);
    if rigged_tree_ok(tree, links) && has_point {
        tree_points[slot] = TreePoint(state, drawn);
    }
    rigged_tree_end(tree, ctx);
}
