//! Draw the sky and the sea around the boat.

import gale_physics::dynamics::rigid_body::RigidState_3d;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::ocean_hull::{hull_distance, inside_hull};
import package::ocean_surface::{HullEffect, SkyPoint, WaterPoint, sky_colour, sky_corner, water_colour, water_corner};

@group(0) @binding(7) var<storage, read> objects: array<RigidState_3d>;

@vertex
fn sky_vertex(@builtin(vertex_index) i: u32) -> SkyPoint {
    return sky_corner(i);
}

@fragment
fn paint_sky(point: SkyPoint) -> @location(0) vec4f {
    return sky_colour(point);
}

@vertex
fn water_vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> WaterPoint {
    return water_corner(vertex, instance);
}

@fragment
fn paint_water(point: WaterPoint) -> @location(0) vec4f {
    // Hide the water inside the boat. Beside it, the hull blocks part of the reflected sky.
    let boat = objects[0];
    let beside = quat_rotate(quat_conjugate(boat.pose.orientation), point.position - boat.pose.position);
    let from_hull = length(vec2f(max(hull_distance(beside), 0.0), max(abs(beside.y) - 1.0, 0.0)));
    let churned = 0.75 * exp(-from_hull / 0.25) * saturate(length(boat.velocity.xz) / 5.0);
    let colour = water_colour(point, HullEffect(0.6 * exp(-from_hull / 0.7), churned, vec2f(0.0)));
    if inside_hull(beside) {
        discard;
    }
    return colour;
}
