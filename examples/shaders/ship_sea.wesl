//! Draw the sky and the sea around the ship.

import gale_physics::dynamics::rigid_body::RigidState_3d;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::ocean_surface::{
    HullEffect,
    SkyPoint,
    WaterPoint,
    sky_colour,
    sky_corner,
    view,
    water_colour,
    water_corner
};
import package::ship_hull::{hull_gap, is_inside_hull, wake_height};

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
    var point = water_corner(vertex, instance);
    if point.clip.w == 1.0 && point.clip.z == 2.0 {
        return point;
    }
    let beside = level_with_ship(point.position.xz);
    point.position.y += wake_height(beside.x, beside.y, speed_ahead());
    point.clip = view.clip * vec4f(point.position, 1.0);
    return point;
}

fn heading() -> vec2f {
    return normalize(quat_rotate(hulls[0].pose.orientation, vec3f(0.0, 0.0, 1.0)).xz);
}

fn speed_ahead() -> f32 {
    return dot(hulls[0].velocity.xz, heading());
}

// Returns the distances to port and ahead of the ship's centre.
fn level_with_ship(place: vec2f) -> vec2f {
    let bow = heading();
    let offset = place - hulls[0].pose.position.xz;
    return vec2f(offset.x * bow.y - offset.y * bow.x, dot(offset, bow));
}

@fragment
fn paint_water(point: WaterPoint) -> @location(0) vec4f {
    // Hide the water inside the ship. Beside her, the hull hides part of the reflected sky.
    let hull = hulls[0];
    let beside = quat_rotate(quat_conjugate(hull.pose.orientation), point.position - hull.pose.position);
    let gap = max(hull_gap(beside), 0.0);
    let speed = speed_ahead();
    let churned = 0.9 * exp(-gap / 0.6) * saturate(speed / 4.0);

    // Turn the slopes of her waves from the ship's directions to the scene's.
    let level = level_with_ship(point.position.xz);
    let step = 0.15;
    let to_port = wake_height(level.x + step, level.y, speed) - wake_height(level.x - step, level.y, speed);
    let ahead = wake_height(level.x, level.y + step, speed) - wake_height(level.x, level.y - step, speed);
    let bow = heading();
    let slopes = (to_port * vec2f(bow.y, -bow.x) + ahead * bow) / (2.0 * step);
    let colour = water_colour(point, HullEffect(0.7 * exp(-gap / 4.0), churned, slopes));
    if is_inside_hull(beside) {
        discard;
    }
    return colour;
}
