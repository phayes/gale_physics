//! Let solid objects cast soft shadows in the light of the campfire.

import nibe_gpu::geom::box::{Box_3d_f32, box_pad_3d, box_ray_interval_prepared_3d, prepare_box_ray_3d};
import nibe_gpu::light::soft_shadow::{
    soft_shadow_begin,
    soft_shadow_done,
    soft_shadow_point,
    soft_shadow_step,
    soft_shadow_visibility
};
import nibe_gpu::sdf::primitives::{sdf_box_2d, sdf_capsule_3d};
import package::campfire::campfire;
import package::lighting::firelight_range;
import package::pond::{pond_low, pond_size, pond_spacing, pond_wall, pond_wall_thickness};
import package::rock::{rock_centre, rock_low, rock_surface};
import package::scene::Scene;

// Most steps along one ray, and the shortest step in metres.
const shadow_steps = 64u;
const shadow_step = 0.05;

/// Returns how much of the firelight reaches `point`, from 0 in full shadow to 1 in full light. By
/// day it is always 1, because the fire is too faint to cast a visible shadow.
@must_use
public fn fire_visibility(scene: Scene, point: vec3f) -> f32 {
    let light_distance = distance(point, campfire.light_centre);
    if scene.has_fire == 0u || scene.night == 0.0 || light_distance >= firelight_range {
        return 1.0;
    }

    // Most rays pass far from every object, so first find those that come close to one.
    let blockers = find_blockers(scene, point, light_distance);
    if !blockers.capsule && !blockers.rock && !blockers.pond {
        return 1.0;
    }

    // Step past the objects and watch how closely the ray passes them. Make the shortest step long
    // enough to get past all of them, because a ray that runs out of steps would count as lit.
    let start = max(blockers.start, shadow_step);
    var ray = soft_shadow_begin(
        point,
        campfire.light_centre,
        campfire.light_radius,
        start,
        max(shadow_step, (blockers.end - start) / f32(shadow_steps - 1u)),
        light_distance,
    );
    for (var i = 0u; i < shadow_steps && !soft_shadow_done(ray); i++) {
        ray = soft_shadow_step(ray, blocker_distance(scene, blockers, soft_shadow_point(ray)));
    }
    return soft_shadow_visibility(ray);
}

// The objects that a ray may touch, and the part of the ray that can come close to them.
struct Blockers {
    capsule: bool,
    rock: bool,
    pond: bool,
    // Distances along the ray in metres.
    start: f32,
    end: f32,
}

// Returns the objects that could shade a ray from `point` to the fire. The wood and stones of the fire
// are left out, because they would block the light at its source.
fn find_blockers(scene: Scene, point: vec3f, light_distance: f32) -> Blockers {
    const pond_edge = vec3f(pond_wall_thickness, 0.0, pond_wall_thickness);
    const pond_extent = pond_spacing * vec2f(pond_size);
    let pond_box = Box_3d_f32(
        vec3f(pond_low.x, 0.0, pond_low.y) - pond_edge,
        vec3f(pond_low.x + pond_extent.x, pond_wall_top(), pond_low.y + pond_extent.y) + pond_edge,
    );
    let capsule_box = Box_3d_f32(scene.capsule_a - scene.capsule_radius, scene.capsule_b + scene.capsule_radius);
    const rock_box = Box_3d_f32(rock_low, 2.0 * rock_centre - rock_low);

    // Extend the boxes by the radius of the light, which is the greatest width of the light's cone.
    let room = vec3f(campfire.light_radius);
    let direction = (campfire.light_centre - point) / max(light_distance, 1e-6);
    let ray = prepare_box_ray_3d(point, direction);
    let capsule = box_ray_interval_prepared_3d(box_pad_3d(capsule_box, room), ray, 0.0, light_distance);
    let rock = box_ray_interval_prepared_3d(box_pad_3d(rock_box, room), ray, 0.0, light_distance);
    let pond = box_ray_interval_prepared_3d(box_pad_3d(pond_box, room), ray, 0.0, light_distance);

    // Combine the parts of the ray inside the boxes it hits.
    var blockers = Blockers(
        campfire.shadow_radius > -campfire.light_radius && capsule.x <= capsule.y,
        scene.has_rock != 0u && rock.x <= rock.y,
        scene.has_pond != 0u && pond.x <= pond.y,
        light_distance,
        0.0,
    );
    if blockers.capsule {
        blockers.start = min(blockers.start, capsule.x);
        blockers.end = max(blockers.end, capsule.y);
    }
    if blockers.rock {
        blockers.start = min(blockers.start, rock.x);
        blockers.end = max(blockers.end, rock.y);
    }
    if blockers.pond {
        blockers.start = min(blockers.start, pond.x);
        blockers.end = max(blockers.end, pond.y);
    }
    return blockers;
}

// Returns the distance from `point` to the nearest of the given objects, negative inside.
fn blocker_distance(scene: Scene, blockers: Blockers, point: vec3f) -> f32 {
    var nearest = 1e9;
    if blockers.capsule {
        nearest = sdf_capsule_3d(point, scene.capsule_a, scene.capsule_b, 0.0) - campfire.shadow_radius;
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
    let place = point.xz - pond_low - half_extent;
    let sideways = max(sdf_box_2d(place, half_extent + pond_wall_thickness), -sdf_box_2d(place, half_extent));
    let above = point.y - pond_wall_top();
    return length(max(vec2f(sideways, above), vec2f(0.0))) + min(max(sideways, above), 0.0);
}

// Returns the height of the walls in metres.
fn pond_wall_top() -> f32 {
    return 2.0 * pond_wall(0u).half_size.y;
}
