//! Ripples and wakes on ponds, pools and puddles.
//!
//! The water surface is a grid of square cells. Each cell moves up and down and passes its
//! motion on to its neighbours, so a disturbance spreads as a ring. Moving objects push the
//! water up in front of them and leave a dip behind, which makes a wake.
//!
//! The water only moves up and down. It never flows, spills or splashes, and waves of every
//! length travel at about the same speed.
//!
//! Store a `WaterCell` (12 bytes) for each cell, in two buffers. Every step reads all cells
//! from one buffer and writes all of them to the other, then the buffers swap roles. Start
//! with zeros for still water.
//!
//! ```wesl
//! import gale_physics::effects::water::{WaterCell, WaterMaterial, water_step};
//! import nibe_gpu::memory::index::flatten_2d;
//!
//! const size = vec2u(128u, 128u);
//! const spacing = 0.05;
//!
//! @group(0) @binding(0) var<storage> old_cells: array<WaterCell>;
//! @group(0) @binding(1) var<storage, read_write> new_cells: array<WaterCell>;
//!
//! // Clamping the coordinate makes the edge of the grid a wall that reflects waves.
//! fn height(cell: vec2i) -> f32 {
//!     return old_cells[flatten_2d(vec2u(clamp(cell, vec2i(0), vec2i(size) - 1)), size)].height;
//! }
//!
//! @compute @workgroup_size(8, 8)
//! fn step_water(@builtin(global_invocation_id) id: vec3u) {
//!     let i = flatten_2d(id.xy, size);
//!     let p = vec2i(id.xy);
//!     let x = vec2f(height(p - vec2i(1, 0)), height(p + vec2i(1, 0)));
//!     let z = vec2f(height(p - vec2i(0, 1)), height(p + vec2i(0, 1)));
//!     let material = WaterMaterial(1.5, 0.3);
//!     new_cells[i] = water_step(old_cells[i], x, z, 0.0, spacing, material, 1.0 / 60.0);
//! }
//! ```
//!
//! ### Choose the step
//!
//! In one step, waves cannot travel further than 0.7 of a cell. If `speed * dt / spacing`
//! exceeds 0.7, the waves move more slowly than you asked for. To keep the full speed, split
//! the frame into at least `speed * dt / (0.7 * spacing)` steps, rounded up. Each step needs
//! its own dispatch, because every cell must finish before the next step reads it.
//!
//! Use the same `dt` for every step. Switching between long and short steps can make waves
//! grow. If your frame rate varies, run a fixed number of steps per second instead of a
//! fixed number per frame.
//!
//! ### Add objects
//!
//! Tell each cell how much of its water column is inside an object, as a length. Sample your
//! signed distance at evenly spaced depths below the resting surface and add up
//! `water_filled`. Combine overlapping objects into one distance first.
//!
//! ```wesl
//! import gale_physics::effects::water::water_filled;
//! import nibe_gpu::sdf::primitives::sdf_sphere;
//!
//! // Measure how much of a column 0.4 deep a ball of radius 0.2 fills, with 8 samples.
//! // `top` is the point on the resting surface above the centre of the cell.
//! fn filled_column(top: vec3f, ball: vec3f, spacing: f32) -> f32 {
//!     const part = 0.4 / 8.0;
//!     var filled = 0.0;
//!     for (var i = 0u; i < 8u; i++) {
//!         let point = top - vec3f(0.0, (f32(i) + 0.5) * part, 0.0);
//!         filled += water_filled(sdf_sphere(point - ball, 0.2), part, spacing);
//!     }
//!     return filled;
//! }
//! ```
//!
//! An object that suddenly appears in the water makes a large splash of waves. To place one
//! quietly, also store its filled length in the cells' `filled` when you create them.
//!
//! An object should move less than its own width in one step. Otherwise it leaves separate
//! rings instead of a wake.
//!
//! ### Drops, slopes and edges
//!
//! For a raindrop, lower `height` in one cell by a small amount before the step. For drawing,
//! get the slope of the surface from neighbouring heights with
//! `nibe_gpu::diff::stencil::central_gradient_2d`.
//!
//! Use `water_edge_damping` where the grid ends but the water should seem to continue.

import nibe_gpu::diff::stencil::central_laplacian_2d;

/// The state of one column of water.
public struct WaterCell {
    /// Height of the surface above its resting level, in length units. Negative in a dip.
    height: f32,
    /// Vertical speed of the surface in length units per second. Positive when it rises.
    velocity: f32,
    /// Length of the column that was inside objects in the last step.
    filled: f32,
}

/// How waves travel and fade.
public struct WaterMaterial {
    /// How fast waves travel, in length units per second. Must be nonnegative. In shallow
    /// water this is `sqrt(gravity * depth)`, so about 1.4 m/s where it is 20 cm deep.
    speed: f32,
    /// How fast waves fade, per second. Must be nonnegative. After `1 / damping` seconds
    /// about a third of their height is left. At 0 they never fade. Any lasting change in
    /// the water level fades too.
    damping: f32,
}

// Longest distance a wave may travel in one step, in cells. Waves grow without limit from
// 1 / sqrt(2), about 0.707.
const max_travel = 0.7;

/// Returns the cell after one step of `dt` seconds. `dt` must be positive.
///
/// Pass the heights of the four neighbouring cells before the step, in the order (lower
/// coordinate, higher coordinate) along each axis. For a wall, pass this cell's own height
/// as the missing neighbour. The wave then bounces back.
///
/// `filled` is how much of the column is inside objects now, in length units. The water
/// rises by its change since the last step. Use 0 without objects.
///
/// `spacing` is the positive distance between the centres of neighbouring cells. Waves
/// travel at most 0.7 of it per step, so a long step slows them down but never makes them
/// grow without limit, provided that `dt` stays the same from step to step.
@must_use
public fn water_step(
    cell: WaterCell,
    neighbours_x: vec2f,
    neighbours_z: vec2f,
    filled: f32,
    spacing: f32,
    material: WaterMaterial,
    dt: f32,
) -> WaterCell {
    // The surface accelerates towards the average height of its neighbours.
    let speed = min(material.speed, max_travel * spacing / dt);
    let curvature = central_laplacian_2d(
        cell.height,
        neighbours_x.x,
        neighbours_x.y,
        neighbours_z.x,
        neighbours_z.y,
        vec2f(spacing),
    );
    let velocity = cell.velocity + dt * speed * speed * curvature;

    // Moving the surface with the new velocity keeps undamped waves from growing.
    let height = cell.height + dt * velocity + (filled - cell.filled);

    let kept = exp(-material.damping * dt);
    return WaterCell(height * kept, velocity * kept, filled);
}

/// Returns how much of one part of a water column is inside an object, from 0 to `part`.
///
/// Divide the column into parts of equal length and sample the object's signed `distance`
/// at the middle of each. Add up the results and pass the sum to `water_step`.
///
/// `softness` is the positive width over which the result fades from full to empty at the
/// object's surface. Use the grid spacing, or more for thin parts of an object. Smaller
/// values make moving objects shake the water as they cross from cell to cell.
@must_use
public fn water_filled(distance: f32, part: f32, softness: f32) -> f32 {
    return part * clamp(0.5 - distance / softness, 0.0, 1.0);
}

/// Returns extra damping, per second, that absorbs waves near the edge of the grid. Add it
/// to `WaterMaterial.damping`, so the water seems to continue past the edge.
///
/// `edge_distance` is how far the cell is from the nearest open edge and `width` is the
/// positive width of the absorbing band, both in length units. The result is 0 outside the
/// band. `speed` is the wave speed.
///
/// Make the band at least as wide as the longest wave you want to absorb. Then about 1% of
/// the height of a wave that meets the edge head-on comes back, and about 10% at an angle
/// of 45 degrees. Longer waves reflect more.
@must_use
public fn water_edge_damping(edge_distance: f32, width: f32, speed: f32) -> f32 {
    // A gradual start avoids reflections from the band itself. The strength makes a wave
    // fade to about 1% on its way through the band and back.
    let depth = clamp(1.0 - edge_distance / width, 0.0, 1.0);
    return 7.0 * speed / width * depth * depth;
}
