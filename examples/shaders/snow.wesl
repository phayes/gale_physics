//! Leave tracks in the snow as the capsule moves across the field.
//!
//! The snow covers more ground than the buffer can store. Keep a window of cells around the
//! capsule and forget tracks outside it.
//!
//! Each cell maps to a fixed buffer slot, so the window can move without copying tracks.
//! Distant cells share slots. Check the window used to write the buffer before reading a slot,
//! or an old track may reappear in a new place.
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
/// First snow cell along x and z. Cell (0, 0) starts at the field centre.
public const snow_first = vec2i(30, -40);
/// Number of cells that the snow covers along x and z.
public const snow_size = vec2i(200, 160);
/// Height of the untouched snow above the ground, in metres.
public const snow_level = 0.25;

// Leave a thin layer under the deepest tracks. Let steep rims slide down quickly as the capsule
// moves.
const snow = GroundMaterial(0.23, 0.8, 1.0, 40.0);

/// Returns whether snow is enabled and covers the position (x, z) in metres.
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

/// Returns whether `cell` lies in the window whose first cell is `window`. Treat snow outside
/// that window as untouched.
@must_use
public fn snow_is_stored(window: vec2i, cell: vec2i) -> bool {
    return box_contains_point_2d_i32(Box_2d_i32(window, window + vec2i(snow_window_size) - 1), cell);
}

/// Returns the buffer index for a cell. Check `snow_is_stored` before reading it.
@must_use
public fn snow_slot(cell: vec2i) -> u32 {
    return flatten_2d(wrap_index_2d(cell, snow_window_size), snow_window_size);
}

const untouched = GroundCell(0.0, 0.0, ground_open, 0.0, 0.0);

// Read tracks only where the old window included this cell. Newly visible snow starts
// untouched.
fn read(window: vec2i, cell: vec2i) -> GroundCell {
    if snow_is_stored(window, cell) {
        return old_cells[snow_slot(cell)];
    }
    return untouched;
}

// Leave room beyond the snow's edge so loose snow can fall off during spreading.
fn neighbour_or_drop(window: vec2i, cell: vec2i, offset: vec2i) -> GroundCell {
    let other = cell + offset;
    if any(other != snow_nearest_cell(other)) {
        return untouched;
    }
    return read(window, other);
}

// For sliding, repeat the current cell at a missing neighbour to keep the edge vertical.
fn neighbour(window: vec2i, cell: vec2i, offset: vec2i) -> GroundCell {
    let other = cell + offset;
    return read(window, select(cell, other, all(other == snow_nearest_cell(other))));
}

// Look upwards for the capsule's rounded base. Return its height relative to untouched snow or
// `ground_open` if the ray misses.
fn underside(cell: vec2i) -> f32 {
    let centre = scene.capsule_a - scene.capsule_velocity * step.seconds_ago;
    let place = (vec2f(cell) + 0.5) * snow_spacing;
    let bottom = vec3f(place.x, snow_level - snow.depth, place.y);
    let hit = sphere_ray_interval(centre, scene.capsule_radius, bottom, vec3f(0.0, 1.0, 0.0), 0.0, 0.5);
    return select(ground_open, bottom.y + hit.x - snow_level, hit.x <= hit.y);
}

// Read the previous step's window, which may have moved. Let slopes slide and tracks fill in,
// then press the capsule into the new window.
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

    // An uncovered track recovers about two thirds of its depth in a minute and a half.
    cell = ground_refill(cell, 0.012, step.dt);
    new_cells[snow_slot(p)] = ground_press(cell, underside(p), snow);
}

// Let some loose snow settle where there is room. The rest can move one cell per pass.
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
