//! Move the ocean demo's boat and barrels.

import gale_physics::dynamics::rigid_body::{
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_load_add_3d,
    rigid_point_position_3d,
    rigid_step_3d
};
import gale_physics::effects::floating::{FloatingWater, floating_part_load};
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_from_rotation_vector, quat_rotate};
import package::ocean_hull::{
    barrel_body,
    barrel_part,
    barrel_parts,
    barrel_radius,
    barrels,
    boat_body,
    boat_part,
    boat_parts,
    engine_force,
    hull_distance,
    propeller
};
import package::ocean_sample::displacement_at;
import package::ocean_scene::OceanScene;

@group(0) @binding(0) var<uniform> scene: OceanScene;

// The boat comes first, then the barrels.
@group(0) @binding(1) var<storage, read_write> objects: array<RigidState_3d>;

// Compare the previous and current displacements to estimate water velocity.
@group(0) @binding(2) var old_displacement: texture_2d_array<f32>;
@group(0) @binding(3) var new_displacement: texture_2d_array<f32>;

const gravity = 9.81;
const density = 1000.0;
const longest_step = 1.0 / 120.0;

// Estimate water height and velocity at a fixed position. `share` runs from 0 in the previous
// frame to 1 in the current frame. Smooth ripples shorter than about twice `spacing` metres.
fn water_at(place: vec2f, spacing: f32, share: f32) -> FloatingWater {
    // Work backwards from the target position to find where the water started.
    var rest = place;
    var before = vec3f(0.0);
    var now = vec3f(0.0);
    for (var i = 0u; i < 5u; i++) {
        now = displacement_at(new_displacement, rest, spacing);
        before = select(displacement_at(old_displacement, rest, spacing), now, scene.frame == 0u);
        rest = place - mix(before, now, share).xz;
    }
    return FloatingWater(mix(before.y, now.y, share), (now - before) / scene.dt);
}

fn steps_per_frame() -> u32 {
    return clamp(u32(ceil(scene.dt / longest_step)), 1u, 4u);
}

// Returns the load of the wind on a surface of `area` square metres, seen from the side.
fn wind_load(state: RigidState_3d, offset: vec3f, area: f32) -> RigidLoad_3d {
    let through = vec3f(scene.wind.x, 0.0, scene.wind.y) - state.velocity;
    return rigid_force_at_3d(quat_rotate(state.pose.orientation, offset), 0.6 * area * length(through) * through);
}

@compute @workgroup_size(1)
fn step_boat() {
    var boat = objects[0];
    if scene.frame == 0u {
        let height = water_at(vec2f(0.0), 1.0, 1.0).height;
        boat = RigidState_3d(RigidPose_3d(vec3f(0.0, height, 0.0), vec4f(0.0, 0.0, 0.0, 1.0)), vec3f(0.0), vec3f(0.0));
    }

    let steps = steps_per_frame();
    for (var i = 0u; i < steps; i++) {
        let share = (f32(i) + 0.5) / f32(steps);
        var load = wind_load(boat, vec3f(0.0, 0.5, 0.0), 4.0);
        for (var j = 0u; j < boat_parts; j++) {
            let part = boat_part(j);
            let water = water_at(rigid_point_position_3d(boat.pose, part.centre).xz, 0.5, share);
            load = rigid_load_add_3d(load, floating_part_load(boat, part, water, density, gravity));
        }

        // The propeller only pushes under water. Turning it steers the boat.
        let offset = quat_rotate(boat.pose.orientation, propeller);
        let at = boat.pose.position + offset;
        let grip = saturate((water_at(at.xz, 0.5, share).height - at.y) / 0.3);
        let push = engine_force * scene.throttle * grip * vec3f(-sin(scene.rudder), 0.0, -cos(scene.rudder));
        load = rigid_load_add_3d(load, rigid_force_at_3d(offset, quat_rotate(boat.pose.orientation, push)));

        boat = rigid_step_3d(boat, boat_body, load, vec3f(0.0, -gravity, 0.0), scene.dt / f32(steps));
    }
    objects[0] = boat;
}

// Place a stationary barrel in a group centred `distance` metres ahead of the boat.
fn new_barrel(index: u32, distance: f32) -> RigidState_3d {
    let boat = objects[0].pose;
    let angle = 2.4 * f32(index) + 0.37 * scene.time;
    let ahead = quat_rotate(boat.orientation, vec3f(0.0, 0.0, -1.0)).xz;
    let place = boat.position.xz + distance * normalize(ahead + 0.001) + 24.0 * vec2f(cos(angle), sin(angle)) * sqrt((f32(index) + 0.5) / f32(barrels));
    let lying = quat_from_rotation_vector(vec3f(1.4 * f32(index % 2u), 0.0, 0.3));
    let position = vec3f(place.x, water_at(place, 0.5, 1.0).height, place.y);
    return RigidState_3d(RigidPose_3d(position, lying), vec3f(0.0), vec3f(0.0));
}

// Return the force the hull exerts on a barrel during a collision.
fn bump(barrel: RigidState_3d) -> RigidLoad_3d {
    let boat = objects[0];
    let place = quat_rotate(quat_conjugate(boat.pose.orientation), barrel.pose.position - boat.pose.position);
    let gap = hull_distance(place) - barrel_radius;
    if gap >= 0.0 || abs(place.y) > 1.2 {
        return RigidLoad_3d();
    }

    // Push away from the hull, and slow the barrel as it closes in.
    let reach = 0.05;
    let slope = vec3f(
        hull_distance(place + vec3f(reach, 0.0, 0.0)) - hull_distance(place - vec3f(reach, 0.0, 0.0)),
        0.0,
        hull_distance(place + vec3f(0.0, 0.0, reach)) - hull_distance(place - vec3f(0.0, 0.0, reach)),
    );
    let outward = quat_rotate(boat.pose.orientation, normalize(slope + vec3f(1e-6, 0.0, 0.0)));
    let closing = min(dot(barrel.velocity - boat.velocity, outward), 0.0);
    return RigidLoad_3d((20000.0 * min(-gap, 0.3) - 1200.0 * closing) * outward, vec3f(0.0));
}

// Dispatch one workgroup after `step_boat`.
@compute @workgroup_size(8)
fn step_barrels(@builtin(local_invocation_index) i: u32) {
    if i >= barrels {
        return;
    }
    var barrel = objects[i + 1u];

    // Move barrels more than 130 m away back into the group ahead of the boat.
    if scene.frame == 0u {
        barrel = new_barrel(i, 28.0);
    } else if distance(barrel.pose.position.xz, objects[0].pose.position.xz) > 130.0 {
        barrel = new_barrel(i, 100.0);
    }

    let steps = steps_per_frame();
    for (var k = 0u; k < steps; k++) {
        let share = (f32(k) + 0.5) / f32(steps);
        var load = rigid_load_add_3d(bump(barrel), wind_load(barrel, vec3f(0.0), 0.3));
        for (var j = 0u; j < barrel_parts; j++) {
            let part = barrel_part(j);
            let water = water_at(rigid_point_position_3d(barrel.pose, part.centre).xz, 0.2, share);
            load = rigid_load_add_3d(load, floating_part_load(barrel, part, water, density, gravity));
        }
        barrel = rigid_step_3d(barrel, barrel_body, load, vec3f(0.0, -gravity, 0.0), scene.dt / f32(steps));
    }
    objects[i + 1u] = barrel;
}
