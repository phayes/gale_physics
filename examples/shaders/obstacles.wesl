//! Find the nearest solid surface in the scene, so leaves, sparks and rain land on everything.

import gale_physics::collision::surface::{
    SurfaceSample_3d,
    surface_from_grad_3d,
    surface_from_height_3d,
    surface_nearest_3d
};
import gale_physics::effects::soft_ground::{GroundCell, ground_open};
import nibe_gpu::math::interpolation::bilinear_f32;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::sdf::gradient::{sdf_rounded_box_grad_2d, sdf_rounded_box_grad_3d};
import package::pond::{pond_covers, pond_wall, pond_wall_thickness};
import package::rock::rock_surface;
import package::scene::{Scene, past_scene_surface};
import package::snow::{
    snow_first,
    snow_is_stored,
    snow_level,
    snow_nearest_cell,
    snow_size,
    snow_slot,
    snow_spacing
};

/// The latest snow, one cell for each slot in the stored window.
@group(0) @binding(11) var<storage> snow_cells: array<GroundCell>;

/// Returns the height of the snow's surface above the ground at `cell`, in metres. Beyond the
/// snow's edge this is the height of the nearest cell. Outside the stored window the snow is
/// untouched.
@must_use
public fn snow_height(scene: Scene, cell: vec2i) -> f32 {
    let inside = snow_nearest_cell(cell);
    if snow_is_stored(scene.snow_window, inside) {
        return snow_level + snow_cells[snow_slot(inside)].height;
    }
    return snow_level;
}

/// Returns the height to draw at `cell`, in metres. A cell under the capsule is drawn as high as
/// the highest open snow next to it, so the surface runs into the capsule. Drawing its real
/// height would show a jagged drop from cell to cell along the capsule's edge.
@must_use
public fn snow_drawn_height(scene: Scene, cell: vec2i) -> f32 {
    let inside = snow_nearest_cell(cell);
    if !snow_is_open(scene, inside) {
        // The rim is highest next to the capsule, so take the highest open neighbour.
        var highest = snow_height(scene, inside);
        for (var i = 0; i < 9; i++) {
            let other = snow_nearest_cell(inside + vec2i(i % 3, i / 3) - 1);
            if snow_is_open(scene, other) {
                highest = max(highest, snow_height(scene, other));
            }
        }
        return highest;
    }
    return snow_height(scene, inside);
}

// Return whether nothing is above a cell inside the snow's edge.
fn snow_is_open(scene: Scene, cell: vec2i) -> bool {
    return !snow_is_stored(scene.snow_window, cell) || snow_cells[snow_slot(cell)].ceiling >= ground_open;
}

// Blend four snow heights and estimate the slope there. Treat the snow as stationary for
// contact.
fn snow_surface(scene: Scene, point: vec3f) -> SurfaceSample_3d {
    let place = point.xz / snow_spacing - 0.5;
    let low = vec2i(floor(place));
    let t = place - floor(place);
    let c00 = snow_height(scene, low);
    let c10 = snow_height(scene, low + vec2i(1, 0));
    let c01 = snow_height(scene, low + vec2i(0, 1));
    let c11 = snow_height(scene, low + vec2i(1, 1));
    let slope = vec2f(mix(c10 - c00, c11 - c01, t.y), mix(c01 - c00, c11 - c10, t.x)) / snow_spacing;
    let top = surface_from_height_3d(point.y - bilinear_f32(c00, c10, c01, c11, t), slope, vec3f(0.0));

    // The patch has upright sides. Leave through a side where that is the shorter way out.
    let half_size = 0.5 * snow_spacing * vec2f(snow_size);
    let from_centre = point.xz - snow_spacing * vec2f(snow_first) - half_size;
    let side = sdf_rounded_box_grad_2d(from_centre, half_size, 0.0);
    let side_normal = vec3f(side.y, 0.0, side.z);

    // Above the snow and beside it, the nearest point is on the edge between them.
    if side.x > 0.0 && top.distance > 0.0 {
        let from_edge = side.x * side_normal + top.distance * top.normal;
        return SurfaceSample_3d(length(from_edge), normalize_or_zero_vec3f(from_edge), vec3f(0.0));
    }
    if side.x > top.distance {
        return SurfaceSample_3d(side.x, side_normal, vec3f(0.0));
    }
    return top;
}

/// Returns the sample with the smallest signed distance among the ground, the capsule and any
/// enabled rock, snow and pond walls. The capsule is where it was `seconds_ago` seconds before
/// the frame ends.
///
/// The pond walls only count above the pool and up to 10 cm beyond its walls.
@must_use
public fn obstacle_surface(scene: Scene, point: vec3f, seconds_ago: f32) -> SurfaceSample_3d {
    var surface = past_scene_surface(scene, point, seconds_ago);
    if scene.has_rock != 0u {
        surface = surface_nearest_3d(surface, rock_surface(point));
    }
    if scene.has_snow != 0u {
        surface = surface_nearest_3d(surface, snow_surface(scene, point));
    }
    if pond_covers(scene, point.xz, pond_wall_thickness + 0.1) {
        for (var side = 0u; side < 4u; side++) {
            let wall = pond_wall(side);
            let grad = sdf_rounded_box_grad_3d(point - wall.centre, wall.half_size, 0.0);
            surface = surface_nearest_3d(surface, surface_from_grad_3d(grad, vec3f(0.0)));
        }
    }
    return surface;
}
