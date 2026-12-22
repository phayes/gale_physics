//! Let solid objects cast soft shadows in the light of the campfire.

import nibe_gpu::filtering::dither::bayer_threshold;
import nibe_gpu::geom::box::{Box_3d_f32, box_ray_interval_3d};
import nibe_gpu::light::soft_shadow::{
    soft_shadow_begin,
    soft_shadow_done,
    soft_shadow_jitter,
    soft_shadow_point,
    soft_shadow_step,
    soft_shadow_visibility
};
import nibe_gpu::sdf::operators::sdf_shell;
import nibe_gpu::sdf::primitives::{sdf_box_2d, sdf_capsule_3d};
import package::campfire::campfire;
import package::lighting::firelight_range;
import package::pond::{pond_low, pond_size, pond_spacing, pond_wall, pond_wall_thickness};
import package::rock::{rock_centre, rock_low, rock_surface};
import package::scene::Scene;

// Most steps along one ray, and the shortest step in metres. Few rays need more than 10.
const shadow_steps = 32u;
const shadow_step = 0.05;

/// Returns how much of the firelight reaches `point`, from 0 in full shadow to 1 in full light. By
/// day it is always 1, because the fire is too faint to cast a visible shadow.
///
/// Pass the position of the pixel as `pixel`. Neighbouring pixels sample different places, which turns
/// bands in the soft edges into fine noise.
@must_use
public fn fire_visibility(scene: Scene, point: vec3f, pixel: vec2u) -> f32 {
    let light_distance = distance(point, campfire.light_centre);
    if scene.has_fire == 0u || scene.night == 0.0 || light_distance >= firelight_range {
        return 1.0;
    }

    // Most rays pass far from every object. Find those that enter the box around one, with room for
    // the width of the light, and where the first box begins.
    let direction = (campfire.light_centre - point) / max(light_distance, 1e-6);
    let blockers = find_blockers(scene, point, direction, light_distance);
    if !blockers.capsule && !blockers.rock && !blockers.pond {
        return 1.0;
    }

    // Step towards the fire and watch how closely the ray passes the objects.
    var ray = soft_shadow_begin(
        point,
        campfire.light_centre,
        campfire.light_radius,
        max(blockers.start, shadow_step),
        shadow_step,
        light_distance,
    );
    ray = soft_shadow_jitter(ray, bayer_threshold(pixel, 4u));
    for (var i = 0u; i < shadow_steps && !soft_shadow_done(ray); i++) {
        ray = soft_shadow_step(ray, blocker_distance(scene, blockers, soft_shadow_point(ray)));
    }
    return soft_shadow_visibility(ray);
}

// The objects that a ray may touch, and the distance along it at which the first one can begin.
struct Blockers {
    capsule: bool,
    rock: bool,
    pond: bool,
    start: f32,
}

// Returns the objects that could shade a ray. The wood and stones of the fire are left out, because they
// would block the light at its source.
fn find_blockers(scene: Scene, point: vec3f, direction: vec3f, light_distance: f32) -> Blockers {
    const pond_high = pond_low + pond_spacing * vec2f(pond_size) + pond_wall_thickness;
    let pond_box = Box_3d_f32(
        vec3f(pond_low.x - pond_wall_thickness, 0.0, pond_low.y - pond_wall_thickness),
        vec3f(pond_high.x, pond_wall_top(), pond_high.y),
    );
    let capsule = box_entry(
        Box_3d_f32(scene.capsule_a - scene.capsule_radius, scene.capsule_b + scene.capsule_radius),
        point,
        direction,
        light_distance,
    );
    let rock = box_entry(
        Box_3d_f32(rock_low, 2.0 * rock_centre - rock_low),
        point,
        direction,
        select(-1.0, light_distance, scene.has_rock != 0u),
    );
    let pond = box_entry(pond_box, point, direction, select(-1.0, light_distance, scene.has_pond != 0u));
    let start = min(min(capsule, rock), pond);
    return Blockers(capsule < miss, rock < miss, pond < miss, start);
}

// The entry of a ray that misses a box.
const miss = 1e9;

// Returns the distance at which a ray enters `box`, extended by the radius of the light, or `miss`.
fn box_entry(box: Box_3d_f32, point: vec3f, direction: vec3f, longest: f32) -> f32 {
    let room = campfire.light_radius;
    let span = box_ray_interval_3d(Box_3d_f32(box.low - room, box.high + room), point, direction, 0.0, longest);
    return select(miss, span.x, span.x <= span.y);
}

// Returns the distance from `point` to the nearest of the given objects, negative inside.
fn blocker_distance(scene: Scene, blockers: Blockers, point: vec3f) -> f32 {
    var nearest = miss;
    if blockers.capsule {
        nearest = sdf_capsule_3d(point, scene.capsule_a, scene.capsule_b, scene.capsule_radius);
    }
    if blockers.rock {
        nearest = min(nearest, rock_surface(point).distance);
    }
    if blockers.pond {
        nearest = min(nearest, pond_walls_distance(point));
    }
    return nearest;
}

// Returns the distance from `point` to the four walls of the pond, negative inside them. They count as
// reaching down below the ground.
fn pond_walls_distance(point: vec3f) -> f32 {
    // Measure sideways to a frame around the water, then up to the top of the walls.
    const half_extent = 0.5 * pond_spacing * vec2f(pond_size);
    let middle = sdf_box_2d(point.xz - pond_low - half_extent, half_extent + 0.5 * pond_wall_thickness);
    let sideways = sdf_shell(middle, 0.5 * pond_wall_thickness);
    let above = point.y - pond_wall_top();
    return length(max(vec2f(sideways, above), vec2f(0.0))) + min(max(sideways, above), 0.0);
}

// Returns the height of the walls in metres.
fn pond_wall_top() -> f32 {
    return 2.0 * pond_wall(0u).half_size.y;
}
