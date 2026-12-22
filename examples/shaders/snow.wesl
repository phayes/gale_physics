//! A layer of snow that keeps the capsule's tracks.
//!
//! The snow stays in place and is larger than the grid that stores its marks. The grid is a
//! window that follows the capsule along the snow, and marks outside it are forgotten. Each cell
//! of the snow always uses the same slot, so the window moves without copying anything. A
//! slot that comes into the window still holds a mark from somewhere else. For this reason,
//! every read first checks that the cell was in the window when the buffer was written.
//!
//! Start with zeroed buffers for untouched snow.

import gale_physics::effects::soft_ground::{
    GroundCell,
    GroundMaterial,
    ground_open,
    ground_press,
    ground_refill,
    ground_slump,
    ground_spread
};
import nibe_gpu::geom::box::{Box_2d_i32, box_contains_point_2d_i32};
import nibe_gpu::geom::sphere::sphere_ray_interval;
import nibe_gpu::memory::index::flatten_2d;
import nibe_gpu::memory::stride::wrap_index_2d;
import package::scene::{GridStep, Scene};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<uniform> step: GridStep;
@group(0) @binding(2) var<storage> old_cells: array<GroundCell>;
@group(0) @binding(3) var<storage, read_write> new_cells: array<GroundCell>;

/// Number of stored cells along x and z.
public const snow_window_size = vec2u(160u, 160u);
/// Distance between the centres of neighbouring cells, in metres.
public const snow_spacing = 0.04;
/// First cell of the snow along x and z. Cell (0, 0) starts at the centre of the field.
public const snow_first = vec2i(30, -40);
/// Number of cells that the snow covers along x and z.
public const snow_size = vec2i(200, 160);
/// Height of the untouched snow above the ground, in metres.
public const snow_level = 0.25;

// Leave a thin layer at the bottom of the tracks. Let the snow slide quickly, so it doesn't
// pile up in a steep crest around the moving capsule.
const snow = GroundMaterial(0.23, 0.8, 1.0, 40.0);

/// Returns whether the snow is switched on and covers a place, given as x and z in metres.
@must_use
public fn snow_covers(scene: Scene, place: vec2f) -> bool {
    let low = vec2f(snow_first) * snow_spacing;
    return scene.has_snow != 0u && all(place >= low) && all(place < low + vec2f(snow_size) * snow_spacing);
}

/// Returns the nearest cell that the snow covers.
@must_use
public fn snow_nearest_cell(cell: vec2i) -> vec2i {
    return clamp(cell, snow_first, snow_first + snow_size - 1);
}

/// Returns whether `cell` is stored while the window starts at the cell `window`. All other
/// cells hold untouched snow.
@must_use
public fn snow_is_stored(window: vec2i, cell: vec2i) -> bool {
    return box_contains_point_2d_i32(Box_2d_i32(window, window + vec2i(snow_window_size) - 1), cell);
}

/// Returns where a stored cell lies in the buffer.
@must_use
public fn snow_slot(cell: vec2i) -> u32 {
    return flatten_2d(wrap_index_2d(cell, snow_window_size), snow_window_size);
}

const untouched = GroundCell(0.0, 0.0, ground_open, 0.0, 0.0);

// Read a cell from a buffer that was written while the window started at `window`.
fn read(window: vec2i, cell: vec2i) -> GroundCell {
    if snow_is_stored(window, cell) {
        return old_cells[snow_slot(cell)];
    }
    return untouched;
}

// Read a neighbour for the pass that spreads loose snow. Past the edge there is always room,
// so snow that the capsule pushes over the edge falls off and is gone.
fn neighbour_or_drop(window: vec2i, cell: vec2i, offset: vec2i) -> GroundCell {
    let other = cell + offset;
    if any(other != snow_nearest_cell(other)) {
        return untouched;
    }
    return read(window, other);
}

// Read a neighbour for sliding. At the edge of the snow, the cell itself takes its place, so
// the edge stays upright.
fn neighbour(window: vec2i, cell: vec2i, offset: vec2i) -> GroundCell {
    let other = cell + offset;
    return read(window, select(cell, other, all(other == snow_nearest_cell(other))));
}

// Return the height of the capsule's lower end above a cell, measured from the untouched
// snow. Its rounded end is part of a sphere.
fn underside(cell: vec2i) -> f32 {
    let centre = scene.capsule_a - scene.capsule_velocity * step.seconds_ago;
    let place = (vec2f(cell) + 0.5) * snow_spacing;
    let bottom = vec3f(place.x, snow_level - snow.depth, place.y);
    let hit = sphere_ray_interval(centre, scene.capsule_radius, bottom, vec3f(0.0, 1.0, 0.0), 0.0, 0.5);
    return select(ground_open, bottom.y + hit.x - snow_level, hit.x <= hit.y);
}

// Let the snow slide and recover, then press the capsule into it. This pass reads the buffer
// of the step before, when the window could still be in another place.
@compute @workgroup_size(8, 8)
fn press_snow(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= snow_window_size) {
        return;
    }
    let p = scene.snow_window + vec2i(id.xy);
    let old = step.old_snow_window;
    let a = neighbour(old, p, vec2i(-1, 0));
    let b = neighbour(old, p, vec2i(1, 0));
    let c = neighbour(old, p, vec2i(0, -1));
    let d = neighbour(old, p, vec2i(0, 1));
    let e = neighbour(old, p, vec2i(-1, -1));
    let f = neighbour(old, p, vec2i(1, -1));
    let g = neighbour(old, p, vec2i(-1, 1));
    let h = neighbour(old, p, vec2i(1, 1));
    var cell = ground_slump(
        read(old, p),
        vec4f(a.height, b.height, c.height, d.height),
        vec4f(a.ceiling, b.ceiling, c.ceiling, d.ceiling),
        vec4f(e.height, f.height, g.height, h.height),
        vec4f(e.ceiling, f.ceiling, g.ceiling, h.ceiling),
        snow_spacing,
        snow,
        step.dt,
    );

    // Two thirds of a track fill in within about a minute and a half.
    cell = ground_refill(cell, 0.012, step.dt);
    new_cells[snow_slot(p)] = ground_press(cell, underside(p), snow);
}

// Move the displaced snow outwards by one cell.
@compute @workgroup_size(8, 8)
fn spread_snow(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= snow_window_size) {
        return;
    }
    let window = scene.snow_window;
    let p = window + vec2i(id.xy);
    new_cells[snow_slot(p)] = ground_spread(
        read(window, p),
        neighbour_or_drop(window, p, vec2i(-1, 0)),
        neighbour_or_drop(window, p, vec2i(1, 0)),
        neighbour_or_drop(window, p, vec2i(0, -1)),
        neighbour_or_drop(window, p, vec2i(0, 1)),
    );
}
