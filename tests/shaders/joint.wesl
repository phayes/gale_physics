// Simulate swinging doors on movable posts and report each door's opening angle.

import gale_physics::constraints::joint::{
    JointEnd_3d,
    JointSettings_3d,
    joint_angles_3d,
    joint_push_3d,
    joint_twist_3d
};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_shift_3d,
    rigid_step_3d
};
import nibe_gpu::transforms::quaternion::quat_rotate;

struct Doorway {
    post: RigidState_3d,
    door: RigidState_3d,
}

@group(0) @binding(0) var<uniform> dt: f32;
@group(0) @binding(1) var<storage, read_write> doorways: array<Doorway>;
@group(0) @binding(2) var<storage, read> hinges: array<JointSettings_3d>;
@group(0) @binding(3) var<storage, read_write> openings: array<f32>;

const post_body = RigidBody_3d(1.0 / vec3f(40.0, 1.0, 40.0), 1.0 / 60.0);
const door_body = RigidBody_3d(1.0 / vec3f(7.0, 9.0, 2.0), 1.0 / 25.0);
const post_point = vec3f(0.1, 0.0, 0.0);
const door_point = vec3f(-0.5, 0.0, 0.0);

@compute @workgroup_size(64)
fn step_doors(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&doorways) || id.x >= arrayLength(&hinges) || id.x >= arrayLength(&openings) {
        return;
    }
    let hinge = hinges[id.x];
    let draught = RigidLoad_3d(vec3f(0.0, 0.0, 4.0), vec3f(0.0));
    var post = rigid_step_3d(doorways[id.x].post, post_body, RigidLoad_3d(), vec3f(0.0), dt);
    var door = rigid_step_3d(doorways[id.x].door, door_body, draught, vec3f(0.0), dt);

    // Turn both the door and post to align the hinge and enforce its limits.
    let twist = joint_twist_3d(
        JointEnd_3d(post.pose, post_body, post_point),
        JointEnd_3d(door.pose, door_body, door_point),
        hinge,
        dt,
    );
    post = rigid_shift_3d(post, post_body, RigidLoad_3d(vec3f(0.0), twist), dt);
    door = rigid_shift_3d(door, door_body, RigidLoad_3d(vec3f(0.0), -twist), dt);

    // Bring the two hinge attachment points together.
    let push = joint_push_3d(
        JointEnd_3d(post.pose, post_body, post_point),
        JointEnd_3d(door.pose, door_body, door_point),
        hinge.compliance,
        dt,
    );
    let post_arm = quat_rotate(post.pose.orientation, post_point);
    let door_arm = quat_rotate(door.pose.orientation, door_point);
    post = rigid_shift_3d(post, post_body, rigid_force_at_3d(post_arm, push), dt);
    door = rigid_shift_3d(door, door_body, rigid_force_at_3d(door_arm, -push), dt);

    doorways[id.x] = Doorway(post, door);
    openings[id.x] = joint_angles_3d(post.pose.orientation, door.pose.orientation, hinge).twist;
}
