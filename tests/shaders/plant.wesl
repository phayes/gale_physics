// Sway the joints of a plant in the wind beside a wall. Each invocation finds the pose of its
// joint's parent by walking up to the root.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::spring::SpringParams;
import gale_physics::effects::plant::{
    PlantContactLimits,
    PlantStem,
    plant_contact,
    plant_limit,
    plant_step
};
import nibe_gpu::animation::spring::SpringState_vec3f;
import nibe_gpu::transforms::affine::{Similarity, similarity_compose, similarity_point};
import nibe_gpu::transforms::quaternion::quat_from_rotation_vector;

struct PlantJoint {
    stem: PlantStem,
    spring: SpringParams,
    // Where the joint is relative to its parent at rest.
    base: vec3f,
    // Parent index. The fixed root (joint 0) points to itself. Every other
    // joint has a parent with a smaller index.
    parent: u32,
}

@group(0) @binding(0) var<storage> joints: array<PlantJoint>;
@group(0) @binding(1) var<storage> old_bends: array<SpringState_vec3f>;
@group(0) @binding(2) var<storage, read_write> new_bends: array<SpringState_vec3f>;

fn joint_turn(joint: u32) -> Similarity {
    return Similarity(quat_from_rotation_vector(old_bends[joint].position), joints[joint].base, 1.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x == 0u || id.x >= arrayLength(&joints) {
        return;
    }
    let joint = joints[id.x];

    // Follow the parents to the root, combining their rotations and offsets.
    var parent = Similarity(vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0), 1.0);
    for (var next = joint.parent; next != 0u; next = joints[next].parent) {
        parent = similarity_compose(joint_turn(next), parent);
    }

    // Apply wind, then test the tip against the wall at x = 0.
    var state = plant_limit(joint.stem, old_bends[id.x]);
    state = plant_step(joint.stem, state, parent.rotation, vec3f(4.0, 0.0, 1.0), joint.spring, 0.016);
    let pose = similarity_compose(parent, Similarity(quat_from_rotation_vector(state.position), joint.base, 1.0));
    let tip = similarity_point(pose, joint.stem.direction * joint.stem.length);
    let wall = SurfaceSample_3d(tip.x, vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    new_bends[id.x] = plant_contact(joint.stem, state, parent.rotation, 1.0, 0.01, wall, PlantContactLimits(0.2, 10.0));
}
