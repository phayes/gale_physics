//! Find solid surfaces for collisions with leaves, embers, raindrops and smoke puffs.

import gale_physics::collision::surface::{
    SurfaceSample_3d,
    surface_from_grad_3d,
    surface_from_height_3d,
    surface_nearest_3d
};
import gale_physics::effects::soft_ground::{GroundCell, ground_open};
import nibe_gpu::math::interpolation::bilinear_f32;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::memory::moving_grid::{moving_grid_contains_2d, moving_grid_slot_2d};
import nibe_gpu::sdf::gradient::{sdf_rounded_box_grad_2d, sdf_rounded_box_grad_3d};
import package::pond::{pond_covers, pond_wall, pond_wall_thickness};
import package::rock::rock_surface;
import package::scene::{Scene, past_scene_surface};
import package::snow::{
    snow_first,
    snow_level,
    snow_nearest_cell,
    snow_size,
    snow_spacing,
    snow_window_size
};

/// Snow cells stored around the capsule. Check that the cell lies in the current window
/// before calling `moving_grid_slot_2d` with `snow_window_size` to find its buffer index.
@group(0) @binding(11) var<storage> snow_cells: array<GroundCell>;

/// Returns the snow height above the ground at `cell`, in metres. Beyond the patch, use
/// the nearest cell on its edge. Cells outside the stored window have height `snow_level`.
@must_use
public fn snow_height(scene: Scene, cell: vec2i) -> f32 {
    let inside = snow_nearest_cell(cell);
    if moving_grid_contains_2d(inside, scene.snow_window, snow_window_size) {
        return snow_level + snow_cells[moving_grid_slot_2d(inside, snow_window_size)].height;
    }
    return snow_level;
}

/// Returns the snow height to draw at `cell`, in metres above the ground. To hide jagged
/// steps around the capsule, draw covered cells at least as high as their highest open
/// neighbour. Collisions still use `snow_height`.
@must_use
public fn snow_drawn_height(scene: Scene, cell: vec2i) -> f32 {
    let inside = snow_nearest_cell(cell);
    if !snow_is_open(scene, inside) {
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

// A cell is open if it has no recorded height limit. Only cells in the window store limits.
fn snow_is_open(scene: Scene, cell: vec2i) -> bool {
    return !moving_grid_contains_2d(cell, scene.snow_window, snow_window_size)
        || snow_cells[moving_grid_slot_2d(cell, snow_window_size)].ceiling >= ground_open;
}

// Use the four surrounding heights to estimate the surface and its slope at `point`.
// Treat the snow as stationary when a particle hits it.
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

    // Check the vertical sides too, so a particle near the edge can slide out sideways.
    let half_size = 0.5 * snow_spacing * vec2f(snow_size);
    let from_centre = point.xz - snow_spacing * vec2f(snow_first) - half_size;
    let side = sdf_rounded_box_grad_2d(from_centre, half_size, 0.0);
    let side_normal = vec3f(side.y, 0.0, side.z);

    // Above and outside the patch, combine the distances to the top and side at the edge.
    if side.x > 0.0 && top.distance > 0.0 {
        let from_edge = side.x * side_normal + top.distance * top.normal;
        return SurfaceSample_3d(length(from_edge), normalize_or_zero_vec3f(from_edge), vec3f(0.0));
    }
    if side.x > top.distance {
        return SurfaceSample_3d(side.x, side_normal, vec3f(0.0));
    }
    return top;
}

/// Returns the surface sample with the smallest signed distance to `point`. Give the point
/// in world coordinates, in metres. Inside overlapping solids, this selects the deepest
/// overlap. The capsule position is sampled `seconds_ago` seconds before the frame ends.
///
/// Always check the ground and capsule. Include the rock, snow and pond walls when enabled.
/// Check the walls only within the pool rectangle extended 10 cm past each outer wall.
/// Check the water separately for effects that float.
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
