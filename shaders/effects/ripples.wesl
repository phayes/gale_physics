//! Simulate water ripples and wakes on ponds and puddles with the damped 2D wave equation.
//!
//! Divide the surface into square cells. A disturbance in one cell spreads to its neighbours as
//! a ring of waves. A moving object can leave a wake as the water rises ahead of it and dips
//! behind it.
//!
//! Water moves up and down. It can't flow sideways, spill or splash. The model gives short
//! and long waves the same speed. In deep water, long waves would travel faster.
//!
//! Short ripples lag behind on a coarse grid. For the shortest ripples you want to see,
//! allow at least eight cells per wavelength (the distance from one crest to the next).
//!
//! Allocate two buffers, each with one `RippleCell` (12 bytes) per grid cell. Start with zeros
//! for still water. Read from one buffer and write to the other, then swap them after every
//! step.
//!
//! ```wesl
//! import gale_physics::effects::ripples::{RippleCell, RippleMaterial, ripple_step};
//! import nibe_gpu::memory::index::flatten_2d;
//!
//! const size = vec2u(128u, 128u);
//! const spacing = 0.05;
//!
//! @group(0) @binding(0) var<storage> old_cells: array<RippleCell>;
//! @group(0) @binding(1) var<storage, read_write> new_cells: array<RippleCell>;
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
//!     let material = RippleMaterial(1.5, 0.3);
//!     new_cells[i] = ripple_step(old_cells[i], x, z, 0.0, spacing, material, 1.0 / 60.0);
//! }
//! ```
//!
//! ### Choose the step
//!
//! Waves travel at most 0.7 cells per step. To keep the requested speed, choose a step of at
//! most `0.7 * spacing / speed` seconds for positive speeds. For a frame lasting `dt` seconds,
//! that takes at least `speed * dt / (0.7 * spacing)` steps, rounded up. Dispatch each step
//! separately so every cell finishes before the next step reads it.
//!
//! Keep the step length fixed, even when the frame rate changes. Run as many whole steps as the
//! elapsed time allows and carry the remainder over to the next frame. Keep each cell's
//! material fixed too. Even small variations in step length or repeated changes in damping can
//! make waves grow without bound.
//!
//! Give the water some damping if objects keep moving in it. Without damping, a movement
//! that repeats in time with the waves builds them up higher and higher.
//!
//! ### Add objects
//!
//! For each cell, measure how much of the water column below the resting surface lies inside
//! objects. At evenly spaced depths, find the distance to each object's surface. Use negative
//! distances inside objects. Pass the smallest signed distance at each depth to `ripple_filled`
//! and add up the returned lengths. This counts overlapping objects only once.
//!
//! ```wesl
//! import gale_physics::effects::ripples::ripple_filled;
//! import nibe_gpu::sdf::primitives::sdf_sphere;
//!
//! // Measure how much of a column 0.4 deep a ball of radius 0.2 fills, with 8 samples.
//! // `top` is the point on the resting surface above the centre of the cell.
//! fn filled_column(top: vec3f, ball: vec3f, spacing: f32) -> f32 {
//!     const part = 0.4 / 8.0;
//!     var filled = 0.0;
//!     for (var i = 0u; i < 8u; i++) {
//!         let point = top - vec3f(0.0, (f32(i) + 0.5) * part, 0.0);
//!         filled += ripple_filled(sdf_sphere(point - ball, 0.2), part, spacing);
//!     }
//!     return filled;
//! }
//! ```
//!
//! An object that appears suddenly displaces water all at once. To avoid a large wave at
//! startup, initialise each cell's `filled` to the length the object already occupies.
//!
//! An object should move less than its own width in one step. Otherwise it leaves separate
//! rings instead of a wake.
//!
//! The grid has no bottom. An object moving near wave speed can keep pushing the same crest
//! higher and leave a dip deeper than the pond. To bound the motion, clamp the returned
//! `height` and set `velocity` to 0 wherever you clamp it.
//!
//! ### Drops, slopes and edges
//!
//! To make a raindrop, lower `height` slightly in the cell returned by `ripple_step`. If you
//! lower only that call's input, neighbours still read the old height and the water level can
//! drift upwards. Each drop applied after the step lowers the average level a little. Use
//! damping during prolonged rain to draw the level back towards rest.
//!
//! For drawing, get the slope of the surface from neighbouring heights with
//! `nibe_gpu::diff::stencil::central_gradient_2d`. To let leaves land on the water, pass the
//! height and slope to `gale_physics::collision::surface::surface_from_height_3d`.
//!
//! Use `ripple_edge_damping` where the grid ends but the water should seem to continue.

import nibe_gpu::diff::stencil::central_laplacian_2d;

/// The state of one column of water.
public struct RippleCell {
    /// Height of the surface above its resting level, in length units. Negative in a dip.
    height: f32,
    /// Vertical wave velocity in length units per second, positive upwards. Damping reduces
    /// this velocity. Displacement and damping also change the height directly. To include
    /// those changes, divide the difference between the new and old `height` by `dt`.
    velocity: f32,
    /// Length of the column that was inside objects in the last step.
    filled: f32,
}

/// How fast waves travel across the surface and how quickly they fade.
public struct RippleMaterial {
    /// How fast waves travel, in length units per second. Must be nonnegative. In shallow
    /// water this is `sqrt(gravity * depth)`, so about 1.4 m/s where it is 20 cm deep.
    speed: f32,
    /// Rate at which waves fade, per second. Must be nonnegative. A positive rate leaves about
    /// a third of the wave height after `1 / damping` seconds. It also draws the water level
    /// back towards rest. Use 0 for undamped waves.
    damping: f32,
}

// Keep travel below the stability limit of 1 / sqrt(2) cells per step (about 0.707).
const max_travel = 0.7;

/// Returns the wave speed used by `ripple_step`, in length units per second. It caps the
/// requested nonnegative `speed` at 0.7 cells per step.
///
/// Use the same positive cell width `spacing` and step length `dt` in seconds as in
/// `ripple_step`.
@must_use
public fn ripple_wave_speed(speed: f32, spacing: f32, dt: f32) -> f32 {
    return min(speed, max_travel * spacing / dt);
}

/// Returns the cell after one step of `dt` seconds. `dt` must be positive.
///
/// Read all four heights from the old grid. In `neighbours_x`, put the height at x − 1
/// first and the height at x + 1 second. Use the same order along z for `neighbours_z`.
/// To reflect waves at a wall, use this cell's own height for each missing neighbour.
///
/// Pass the length of column occupied by objects now as `filled`, or 0 for an empty column. An
/// increase raises the surface by the same amount before damping. A decrease lowers it.
///
/// Use the same positive centre-to-centre distance `spacing` and the same `dt` throughout the
/// grid. Keep both and each cell's `material` fixed between steps. The speed limit of 0.7 cells
/// per step slows waves on long steps to keep them stable.
///
/// If you set velocities yourself, the whole surface can keep rising or falling without
/// damping. On a closed grid with uniform wave speed and no damping, choose velocities that sum
/// to zero to avoid this drift.
@must_use
public fn ripple_step(
    cell: RippleCell,
    neighbours_x: vec2f,
    neighbours_z: vec2f,
    filled: f32,
    spacing: f32,
    material: RippleMaterial,
    dt: f32,
) -> RippleCell {
    // Measure horizontal distances in cells. Each cell accelerates towards the average height
    // of its four neighbours.
    let cells_per_second = min(material.speed / spacing, max_travel / dt);
    let curvature = central_laplacian_2d(
        cell.height,
        neighbours_x.x,
        neighbours_x.y,
        neighbours_z.x,
        neighbours_z.y,
        vec2f(1.0),
    );
    let velocity = cell.velocity + (cells_per_second * dt) * (cells_per_second * curvature);

    // Use the updated velocity here to keep undamped waves stable.
    let height = cell.height + dt * velocity + (filled - cell.filled);

    let kept = exp(-material.damping * dt);
    return RippleCell(height * kept, velocity * kept, filled);
}

/// Returns the length of a column segment inside an object, from 0 to `part`.
///
/// Divide the column into equal segments of length `part`. At each midpoint, pass the signed
/// `distance` to the surface, negative inside. A midpoint on the surface counts as half a
/// segment. Add the results and pass the sum to `ripple_step` as `filled`.
///
/// `softness` is the positive width over which the result fades from full to empty at the
/// object's surface. Use the grid spacing or `part`, whichever is larger. Smaller values make
/// moving objects shake the water as they cross from cell to cell or from part to part.
@must_use
public fn ripple_filled(distance: f32, part: f32, softness: f32) -> f32 {
    return part * clamp(0.5 - distance / softness, 0.0, 1.0);
}

/// Returns extra damping, per second, that absorbs waves near the edge of the grid. Add it
/// to `RippleMaterial.damping`, so the water seems to continue past the edge.
///
/// Measure `edge_distance` from the cell to the nearest open edge. Use the same length units
/// for the positive band width `width`. Damping is strongest at the edge and drops to 0 at and
/// beyond `width`. Pass the speed from `ripple_wave_speed` in length units per second.
///
/// Make the band at least as wide as the longest wavelength you want to absorb. For a band one
/// wavelength wide, a wave arriving head-on reflects with about 1% of its original height.
/// Expect about 10% at 45 degrees from head-on and a third at 60 degrees. Doubling the width
/// removes most of the reflection at those angles. Longer waves and waves travelling nearly
/// parallel to the edge reflect more.
///
/// Even with damping, pass the edge cell's own height to `ripple_step` for a missing neighbour.
@must_use
public fn ripple_edge_damping(edge_distance: f32, width: f32, speed: f32) -> f32 {
    // Increase damping gradually to avoid a sharp reflection where the band starts. The factor
    // 7 targets about 1% of the original height after a head-on round trip.
    let depth = clamp(1.0 - edge_distance / width, 0.0, 1.0);
    return 7.0 * speed / width * depth * depth;
}
