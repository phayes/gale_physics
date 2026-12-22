// Advance each barrel by one step on a slow swell. Apply the wind at the top of the barrel.

import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_load_add_3d,
    rigid_point_position_3d,
    rigid_step_3d
};
import gale_physics::effects::floating::{FloatingPart, FloatingWater, floating_part_load};
import nibe_gpu::transforms::quaternion::quat_rotate;

struct Swell {
    height: f32,
    time: f32,
    dt: f32,
}

@group(0) @binding(0) var<uniform> swell: Swell;
@group(0) @binding(1) var<storage, read_write> barrels: array<RigidState_3d>;

const barrel = RigidBody_3d(1.0 / vec3f(8.0, 5.0, 8.0), 1.0 / 80.0);

fn water_at(place: vec2f) -> FloatingWater {
    let phase = 0.4 * place.x - 2.0 * swell.time;
    return FloatingWater(swell.height * sin(phase), vec3f(0.0, -2.0 * swell.height * cos(phase), 0.0));
}

@compute @workgroup_size(64)
fn step_barrels(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&barrels) {
        return;
    }
    let state = barrels[id.x];
    let to_top = quat_rotate(state.pose.orientation, vec3f(0.0, 0.4, 0.0));
    var load = rigid_force_at_3d(to_top, vec3f(5.0, 0.0, 0.0));
    for (var i = 0u; i < 3u; i++) {
        let part = FloatingPart(vec3f(0.0, 0.3 * f32(i) - 0.3, 0.0), vec3f(0.5, 0.3, 0.5), vec3f(1.0), vec3f(1.0));
        let water = water_at(rigid_point_position_3d(state.pose, part.centre).xz);
        load = rigid_load_add_3d(load, floating_part_load(state, part, water, 1000.0, 9.81));
    }
    barrels[id.x] = rigid_step_3d(state, barrel, load, vec3f(0.0, -9.81, 0.0), swell.dt);
}
