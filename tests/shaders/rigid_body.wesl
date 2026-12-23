// Simulate signs swinging in the wind. Each hangs from a fixed beam by its upper edge.
// A rope limits the swing, and a spring turns the sign back towards the beam's orientation.

import gale_physics::constraints::distance::{PointPair_3d, distance_error_3d};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_correct_3d,
    rigid_force_at_3d,
    rigid_inverse_inertia_3d,
    rigid_inverse_mass_at_3d,
    rigid_inverse_mass_matrix_3d,
    rigid_load_add_3d,
    rigid_point_position_3d,
    rigid_push_3d,
    rigid_step_3d,
    rigid_turn_3d
};
import gale_physics::solvers::xpbd::xpbd_multiplier_change_f32;
import nibe_gpu::linalg::matrix::positive_definite_solve_3x3;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_mul, quat_rotate, quat_to_rotation_vector};

struct Street {
    wind: vec3f,
    dt: f32,
}

@group(0) @binding(0) var<uniform> street: Street;
@group(0) @binding(1) var<storage, read_write> signs: array<RigidState_3d>;
@group(0) @binding(2) var<storage, read> beams: array<RigidPose_3d>;

const board = RigidBody_3d(1.0 / vec3f(0.1, 0.4, 0.5), 1.0 / 6.0);
const beam = RigidBody_3d(vec3f(0.0), 0.0);
const edge = vec3f(0.0, 0.3, 0.0);

@compute @workgroup_size(64)
fn step_signs(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&signs) || id.x >= arrayLength(&beams) {
        return;
    }
    let state = signs[id.x];
    let support = beams[id.x];

    // The wind pushes harder on one half, so it can turn the sign as well as move it.
    let side = quat_rotate(state.pose.orientation, vec3f(0.25, 0.0, 0.0));
    let load = rigid_load_add_3d(rigid_force_at_3d(side, street.wind), rigid_force_at_3d(-side, 0.8 * street.wind));
    let moved = rigid_step_3d(state, board, load, vec3f(0.0, -9.81, 0.0), street.dt);

    // Bring the middle of the upper edge back towards the hook at the end of the beam.
    let hook = rigid_point_position_3d(support, vec3f(0.0, 0.0, 1.0));
    let offset = quat_rotate(moved.pose.orientation, edge);
    let matrix = rigid_inverse_mass_matrix_3d(moved.pose, board, offset)
        + rigid_inverse_mass_matrix_3d(support, beam, hook - support.position);
    let push = positive_definite_solve_3x3(matrix, hook - moved.pose.position - offset);
    var pose = rigid_push_3d(moved.pose, board, offset, push);

    // Pull the lower edge towards the beam only when the 0.8 m rope stretches.
    let lower = quat_rotate(pose.orientation, -edge);
    let rope = distance_error_3d(PointPair_3d(support.position, pose.position + lower), 0.8);
    if rope.value > 0.0 {
        let weight = rigid_inverse_mass_at_3d(pose, board, lower, rope.direction);
        let pull = xpbd_multiplier_change_f32(rope.value, weight, 1e-6, 0.0, street.dt);
        pose = rigid_push_3d(pose, board, lower, pull * rope.direction);
    }

    // A soft spring reduces the angle between the sign and the beam.
    let turned = quat_to_rotation_vector(quat_mul(pose.orientation, quat_conjugate(support.orientation)));
    let axis = normalize_or_zero_vec3f(turned);
    let twist_weight = rigid_inverse_inertia_3d(pose, board, axis) + rigid_inverse_inertia_3d(support, beam, axis);
    let twist = xpbd_multiplier_change_f32(length(turned), twist_weight, 1.0, 0.0, street.dt);
    pose = rigid_turn_3d(pose, board, twist * axis);

    signs[id.x] = rigid_correct_3d(moved, pose, street.dt);
}
