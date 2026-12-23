// Lift each crate with a rope running from a winch over a fixed pulley, through two rings on the
// crate and up to the ceiling.

import gale_physics::constraints::tether::{TetherPath_3d, tether_max_points, tether_pull_3d, tether_tension_xpbd};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_inverse_mass_along_3d,
    rigid_load_add_3d,
    rigid_shift_3d,
    rigid_step_3d
};
import nibe_gpu::transforms::quaternion::quat_rotate;

struct Winch {
    rope_length: f32,
    dt: f32,
}

@group(0) @binding(0) var<uniform> winch: Winch;
@group(0) @binding(1) var<storage, read_write> hoisted: array<RigidState_3d>;
@group(0) @binding(2) var<storage, read_write> tensions: array<f32>;

const cargo = RigidBody_3d(1.0 / vec3f(8.0, 10.0, 6.0), 1.0 / 50.0);
const rings = array<vec3f, 2>(vec3f(-0.4, 0.5, 0.0), vec3f(0.4, 0.5, 0.0));

@compute @workgroup_size(64)
fn step_cranes(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&hoisted) || id.x >= arrayLength(&tensions) {
        return;
    }
    var state = rigid_step_3d(hoisted[id.x], cargo, RigidLoad_3d(), vec3f(0.0, -9.81, 0.0), winch.dt);

    var path = TetherPath_3d();
    path.count = tether_max_points;
    path.points[0] = vec3f(-3.0, 0.0, 0.0);
    path.points[1] = vec3f(-0.5, 4.0, 0.0);
    path.points[4] = vec3f(0.5, 4.0, 0.0);
    for (var i = 0u; i < 2u; i++) {
        path.points[2u + i] = state.pose.position + quat_rotate(state.pose.orientation, rings[i]);
    }

    // Combine both ring pulls before calculating the crate's effective inverse mass.
    let pull = tether_pull_3d(path, winch.rope_length);
    var load = RigidLoad_3d();
    for (var i = 0u; i < 2u; i++) {
        let arm = quat_rotate(state.pose.orientation, rings[i]);
        load = rigid_load_add_3d(load, rigid_force_at_3d(arm, pull.directions[2u + i]));
    }
    let weight = rigid_inverse_mass_along_3d(state.pose, cargo, load);
    let tension = tether_tension_xpbd(pull.stretch, weight, 1e-6, winch.dt);
    state = rigid_shift_3d(state, cargo, RigidLoad_3d(tension * load.force, tension * load.torque), winch.dt);

    hoisted[id.x] = state;
    tensions[id.x] = tension / (winch.dt * winch.dt);
}
