// Straighten separate groups of three points and record how bent each one still is.

import gale_physics::constraints::bend::{
    PointTriple_3d,
    bend_energy_3d,
    bend_error_3d,
    bend_xpbd_3d
};

struct Joint {
    points: PointTriple_3d,
    inverse_masses: vec3f,
    energy: f32,
    error: vec3f,
}

@group(0) @binding(0) var<storage, read_write> joints: array<Joint>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&joints) {
        return;
    }
    var joint = joints[id.x];
    joint.points = bend_xpbd_3d(joint.points, joint.inverse_masses, 0.001, 1.0 / 600.0);
    joint.energy = bend_energy_3d(joint.points, 0.001);
    joint.error = bend_error_3d(joint.points);
    joints[id.x] = joint;
}
