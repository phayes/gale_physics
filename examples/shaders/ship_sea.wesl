//! Draw the sky and the sea around the ship.

import gale_physics::dynamics::rigid_body::RigidState_3d;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::ocean_surface::{HullEffect, SkyPoint, WaterPoint, sky_colour, sky_corner, water_colour, water_corner};
import package::ship_hull::{hull_gap, is_inside_hull};

@group(0) @binding(7) var<storage, read> hulls: array<RigidState_3d>;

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
    // Hide the water inside the ship. Beside her, the hull hides part of the reflected sky.
    let hull = hulls[0];
    let beside = quat_rotate(quat_conjugate(hull.pose.orientation), point.position - hull.pose.position);
    let gap = max(hull_gap(beside), 0.0);
    let churned = 0.8 * exp(-gap / 0.5) * saturate(length(hull.velocity.xz) / 5.0);
    let colour = water_colour(point, HullEffect(0.7 * exp(-gap / 4.0), churned));
    if is_inside_hull(beside) {
        discard;
    }
    return colour;
}
