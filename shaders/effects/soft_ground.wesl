//! Leave footprints, wheel tracks and other marks in snow, sand or mud.
//!
//! Divide the ground into square cells. When an object presses down, some material packs
//! down and the rest comes loose. Loose material only adds to the surface height once it
//! settles. It can spread out from under the object and form a raised rim around the mark.
//! Steep slopes slide down, and you can let old marks fill in over time.
//!
//! The y axis points up. The ground has no effect on the object's motion.
//!
//! Allocate two buffers, each with one `GroundCell` (20 bytes) per cell. Start with zeros for
//! untouched ground. Read from one buffer and write to the other. Swap them after every pass,
//! including each spread pass.
//!
//! ### Run a step
//!
//! Run these passes in order for each step.
//!
//! 1. In one dispatch, call `ground_slump` to let steep slopes slide, then `ground_refill` to
//!    soften old marks and finally `ground_press` to make new ones.
//! 2. Run one or more dispatches of `ground_spread` to move loose material outwards.
//!
//! ```wesl
//! import gale_physics::effects::soft_ground::{
//!     GroundCell,
//!     GroundMaterial,
//!     ground_open,
//!     ground_press,
//!     ground_refill,
//!     ground_slump,
//!     ground_spread
//! };
//! import nibe_gpu::geom::sphere::sphere_ray_interval;
//! import nibe_gpu::memory::index::flatten_2d;
//!
//! const size = vec2u(128u, 128u);
//! const spacing = 0.025;
//! const dt = 1.0 / 120.0;
//! const sand = GroundMaterial(0.2, 0.3, 0.65, 10.0);
//!
//! // Centre and radius of a ball that rolls over the sand.
//! @group(0) @binding(0) var<uniform> ball: vec4f;
//! @group(0) @binding(1) var<storage> old_cells: array<GroundCell>;
//! @group(0) @binding(2) var<storage, read_write> new_cells: array<GroundCell>;
//!
//! // At the edge of the grid, the cell itself takes the place of a missing neighbour. The
//! // edge then acts like a wall that no material passes.
//! fn neighbour(cell: vec2i, offset: vec2i) -> GroundCell {
//!     let other = cell + offset;
//!     let inside = all(other >= vec2i(0)) && all(other < vec2i(size));
//!     return old_cells[flatten_2d(vec2u(select(cell, other, inside)), size)];
//! }
//!
//! // Look straight up from the lowest depth of the sand to 0.5 above the untouched surface.
//! fn underside(cell: vec2i) -> f32 {
//!     let bottom = vec3f((f32(cell.x) + 0.5) * spacing, -sand.depth, (f32(cell.y) + 0.5) * spacing);
//!     let hit = sphere_ray_interval(ball.xyz, ball.w, bottom, vec3f(0.0, 1.0, 0.0), 0.0, sand.depth + 0.5);
//!     return select(ground_open, bottom.y + hit.x, hit.x <= hit.y);
//! }
//!
//! @compute @workgroup_size(8, 8)
//! fn press_objects(@builtin(global_invocation_id) id: vec3u) {
//!     let p = vec2i(id.xy);
//!     let a = neighbour(p, vec2i(-1, 0));
//!     let b = neighbour(p, vec2i(1, 0));
//!     let c = neighbour(p, vec2i(0, -1));
//!     let d = neighbour(p, vec2i(0, 1));
//!     let e = neighbour(p, vec2i(-1, -1));
//!     let f = neighbour(p, vec2i(1, -1));
//!     let g = neighbour(p, vec2i(-1, 1));
//!     let h = neighbour(p, vec2i(1, 1));
//!     var cell = ground_slump(
//!         old_cells[flatten_2d(id.xy, size)],
//!         vec4f(a.height, b.height, c.height, d.height),
//!         vec4f(a.ceiling, b.ceiling, c.ceiling, d.ceiling),
//!         vec4f(e.height, f.height, g.height, h.height),
//!         vec4f(e.ceiling, f.ceiling, g.ceiling, h.ceiling),
//!         spacing,
//!         sand,
//!         dt,
//!     );
//!     cell = ground_refill(cell, 0.01, dt);
//!     new_cells[flatten_2d(id.xy, size)] = ground_press(cell, underside(p), sand);
//! }
//!
//! @compute @workgroup_size(8, 8)
//! fn spread_material(@builtin(global_invocation_id) id: vec3u) {
//!     let p = vec2i(id.xy);
//!     new_cells[flatten_2d(id.xy, size)] = ground_spread(
//!         old_cells[flatten_2d(id.xy, size)],
//!         neighbour(p, vec2i(-1, 0)),
//!         neighbour(p, vec2i(1, 0)),
//!         neighbour(p, vec2i(0, -1)),
//!         neighbour(p, vec2i(0, 1)),
//!     );
//! }
//! ```
//!
//! ### Find the underside of an object
//!
//! Find the lowest point where a vertical line through the cell meets any object. Pass its
//! height relative to untouched ground to `ground_press`. For a ball, use
//! `nibe_gpu::geom::sphere::sphere_ray_interval` as above. A line that just grazes the ball can
//! count as a hit or a miss. For shapes with a signed distance function, start at the bottom
//! and advance by the distance to the shape at each sample.
//!
//! ```wesl
//! import gale_physics::effects::soft_ground::ground_open;
//! import nibe_gpu::sdf::primitives::sdf_capsule_3d;
//!
//! // Look for a capsule between the lowest depth of the ground and 0.5 above its untouched
//! // surface. `column` is any point on the vertical line through the centre of the cell.
//! fn capsule_underside(column: vec3f, a: vec3f, b: vec3f, radius: f32, depth: f32) -> f32 {
//!     var y = -depth;
//!     for (var i = 0u; i < 32u && y < 0.5; i++) {
//!         let distance = sdf_capsule_3d(vec3f(column.x, y, column.z), a, b, radius);
//!         if distance < 0.001 {
//!             return y;
//!         }
//!         y += distance;
//!     }
//!     return ground_open;
//! }
//! ```
//!
//! The capsule example counts a sample within 0.001 of the surface as a hit. Near a steep side
//! the steps can be so short that the search ends after 32 samples without reaching the object.
//! The cell then stays open.
//!
//! Search above the surface as well, so that rims don't grow into the object.
//!
//! ### Choose the material
//!
//! These values are a starting point, with lengths in metres:
//!
//! | | `depth` | `packing` | `slope` | `slump_rate` |
//! |---|---|---|---|---|
//! | Dry sand | 0.2 | 0.3 | 0.65 | 10 |
//! | Mud | 0.1 | 0.4 | 2 | 2 |
//! | Fresh snow | 0.3 | 0.8 | 1 | 40 |
//!
//! To smooth a jagged rim, lower `slope` or raise `slump_rate`. Lowering `slope` lets
//! gentler slopes slide. Raising `slump_rate` makes steep slopes slide faster, up to a limit
//! of about 1.1 divided by the step length. At 120 steps per second that is about 130.
//!
//! Most loose material settles within about two cells of the object. With smaller cells,
//! the same amount of material forms a narrower, taller rim before it slides down.
//!
//! Use the same material, spacing and time step for every cell. Different settings can make
//! neighbours disagree about how much material moves between them. Give each material its own
//! grid.
//!
//! ### Choose the grid and the steps
//!
//! Make cells at most a quarter as wide as the smallest object that should leave a clear
//! mark. A foot 20 cm wide needs cells of 5 cm or less, and 2.5 cm gives a much rounder rim.
//!
//! Run a fixed number of steps per second, such as 120, whatever the frame rate. Move the
//! objects a little in each step. Otherwise the same walk leaves different marks at different
//! frame rates.
//!
//! Each spread pass moves loose material at most one cell. If the object lifts before the
//! material escapes, some of it settles back into the mark. Run more passes per step to
//! keep the mark deeper, especially for large or long objects or near the edge of the grid.
//!
//! With one pass per step at 120 steps per second, allow about a quarter of a second for
//! nearly all the loose material to escape from under a round object 8 cells wide. For a
//! width of 24 cells, allow a little over half a second. Both estimates assume open ground
//! on all sides. If the material stays in the open, about 90% settles in 15 more passes.
//!
//! Each cell estimates how far loose material has to travel to find room. After contact
//! changes, it takes a few passes to update those estimates. Material can briefly move the
//! wrong way and leave a lopsided rim, especially where a wide object just rested on one side.
//! If an object covers the whole grid, material has nowhere to go and may leave uneven ground
//! when the object lifts.

import nibe_gpu::math::float::stable::expm1_f32;

/// Pass `ground_open` to `ground_press` as `underside` when there is no object above the cell.
public const ground_open = 1e30;

/// The state of one column of ground.
public struct GroundCell {
    /// Height of the surface above the untouched ground, in length units. Negative in a mark.
    height: f32,
    /// Height the loose material would add if it all settled here, in length units. The surface
    /// `height` excludes it.
    loose: f32,
    /// Upper limit for the surface from the last press, in the same units as `height`. An
    /// object below the bottom sets this to `-material.depth`.
    ceiling: f32,
    /// Estimated distance, in cells, to the nearest place with room for loose material.
    exit_distance: f32,
    /// Height below which a new press can pack material, in length units. Starts at zero and
    /// stays nonpositive. Deeper presses lower it and `ground_refill` raises it.
    pressed: f32,
}

/// How far the ground gives way, how much packs down and how steep a rim it can hold.
public struct GroundMaterial {
    /// How far the ground can be pressed down, in length units. Must be positive. Objects can
    /// sink deeper, but the ground stops there.
    depth: f32,
    /// Fraction of newly pressed material that packs down, from 0 to 1. At 0 it all moves
    /// aside. At 1 none of that material joins the rim.
    packing: f32,
    /// Steepest slope that stays in place, as rise over run. Must be nonnegative.
    slope: f32,
    /// How fast steeper slopes slide down, per second. Must be nonnegative.
    slump_rate: f32,
}

// Give a newly covered cell a positive distance so it can send material to an open neighbour on
// the first pass.
const nearest_exit = 0.70710678;

/// Returns the cell after an object presses down on it. Measure `underside` from the untouched
/// surface to the lowest point of any object over the cell. Use negative values below the
/// surface and `ground_open` if there is no object.
///
/// Call this for every cell at every step, even without contact, to clear the height limit when
/// an object moves away.
///
/// Only the part pressed below `cell.pressed` packs down. Pressing a rim or material that slid
/// back into a mark simply pushes it aside.
///
/// `underside` may be above the surface. It then stops material from piling up into the
/// object.
@must_use
public fn ground_press(cell: GroundCell, underside: f32, material: GroundMaterial) -> GroundCell {
    let ceiling = max(underside, -material.depth);
    let height = min(cell.height, ceiling);

    // Only the part below every earlier press packs. Ground that slid down without contact
    // doesn't count as pressed.
    let packed = material.packing * max(min(cell.height, cell.pressed) - height, 0.0);
    let displaced = cell.height - height - packed;
    let pressed = select(cell.pressed, min(cell.pressed, height), ceiling < cell.height);
    return GroundCell(height, cell.loose + displaced, ceiling, cell.exit_distance, pressed);
}

// Fraction that settles per pass when there is room. Gradual settling spreads the rim
// over several cells.
const settling_share = 0.15;

// Fraction of the remaining loose material sent to each open neighbour from an open cell.
// Keep this at or below a quarter so the four neighbours together cannot take more than is left.
const drift_share = 0.1875;

// Let up to `settling_share` of the loose material settle without exceeding the ceiling.
// A cell is an exit only if it would still have room after all its loose material settled.
fn settle(cell: GroundCell) -> GroundCell {
    let height = min(cell.height + settling_share * cell.loose, max(cell.ceiling, cell.height));
    let loose = max(cell.loose - (height - cell.height), 0.0);
    let is_full = cell.height + cell.loose >= cell.ceiling;
    let exit_distance = select(0.0, max(cell.exit_distance, nearest_exit), is_full);
    return GroundCell(height, loose, cell.ceiling, exit_distance, cell.pressed);
}

/// Returns the cell after one spread pass. Up to 15% of its loose material settles, limited
/// by the space below the object. The rest can move one cell towards an opening or spread
/// between open cells. Material that arrives this pass stays loose until a later pass.
///
/// Read the four neighbours before the pass, first along x and then along z, lower coordinate
/// first. At a missing neighbour, pass the cell itself for a wall where material can pile up.
/// To let material fall off the grid, pass `GroundCell(0.0, 0.0, ground_open, 0.0, 0.0)`
/// instead.
///
/// Material only moves between cells. The sum of `height` and `loose` over the grid stays the
/// same, apart from rounding and what falls off the edge.
@must_use
public fn ground_spread(
    cell: GroundCell,
    x_minus: GroundCell,
    x_plus: GroundCell,
    z_minus: GroundCell,
    z_plus: GroundCell,
) -> GroundCell {
    // Settle both sides of each boundary first so they agree on how much material crosses it.
    let here = settle(cell);
    let a = settle(x_minus);
    let b = settle(x_plus);
    let c = settle(z_minus);
    let d = settle(z_plus);
    let exits = vec4f(a.exit_distance, b.exit_distance, c.exit_distance, d.exit_distance);
    let arriving = vec4f(a.loose, b.loose, c.loose, d.loose);

    // Send up to a quarter of what remains to each neighbour closer to an exit.
    // Two adjacent exits each send the other a share of their own loose material.
    let fall = here.exit_distance - exits;
    let drift = select(vec4f(0.0), vec4f(drift_share), exits + here.exit_distance == vec4f(0.0));
    let leaving = 0.25 * clamp(fall, vec4f(0.0), vec4f(1.0)) + drift;
    let entering = 0.25 * clamp(-fall, vec4f(0.0), vec4f(1.0)) + drift;
    let kept = max(1.0 - dot(leaving, vec4f(1.0)), 0.0);
    let received = dot(entering, arriving);

    // Estimate the distance to an opening from the closest neighbour on each axis. Blend
    // halfway towards the estimate so adjacent cells don't just exchange distances.
    var exit_distance = 0.0;
    if here.exit_distance > 0.0 {
        let nearest = min(exits.xz, exits.yw);
        let gap = nearest.x - nearest.y;
        let slanted = 0.5 * (nearest.x + nearest.y + sqrt(max(2.0 - gap * gap, 0.0)));
        let estimate = select(slanted, min(nearest.x, nearest.y) + 1.0, abs(gap) >= 1.0);
        exit_distance = min(0.5 * (here.exit_distance + estimate), max_exit);
    }
    return GroundCell(here.height, here.loose * kept + received, cell.ceiling, exit_distance, cell.pressed);
}

// Cap the distance estimate when the entire grid is covered and no exit exists.
const max_exit = 65536.0;

/// Returns the cell after `dt` seconds of sliding. Material moves from high cells to low
/// ones where the ground is steeper than `material.slope`.
///
/// Pass the `height` and `ceiling` of the eight neighbours before the pass. The four that
/// share a side go in `side_heights` and `side_ceilings`, and the four that share only a
/// corner in `corner_heights` and `corner_ceilings`. Any order works, as long as the heights
/// and ceilings match. At the edge of the grid, pass the cell's own values for a missing
/// neighbour.
///
/// Use the positive distance between the centres of cells that share a side as `spacing`. Use
/// nonnegative `dt`. Long steps limit how quickly material slides, even at high `slump_rate`.
///
/// Use the same `spacing`, `material` and `dt` for every cell so the amount lost by one cell
/// matches the gain of another. The sum of `height` stays constant apart from rounding. Sliding
/// cannot raise the ground into an object or lower it below `-material.depth`.
@must_use
public fn ground_slump(
    cell: GroundCell,
    side_heights: vec4f,
    side_ceilings: vec4f,
    corner_heights: vec4f,
    corner_ceilings: vec4f,
    spacing: f32,
    material: GroundMaterial,
    dt: f32,
) -> GroundCell {
    // Above two thirds, narrow ridges and dips would swap places instead of fading.
    let share = min(-expm1_f32(-material.slump_rate * dt), 0.6666667) / 8.0;

    let steepest = material.slope * spacing;
    let change = slide(cell, side_heights, side_ceilings, steepest, share)
        + slide(cell, corner_heights, corner_ceilings, 1.41421356 * steepest, share);

    // The flows already stop at the object. The limit only removes rounding errors.
    let height = min(cell.height + change, max(cell.ceiling, cell.height));
    return GroundCell(height, cell.loose, cell.ceiling, cell.exit_distance, cell.pressed);
}

// Return the net height change from four equally distant neighbours. Only the difference beyond
// `steepest` drives sliding. Each neighbour can fill at most an eighth of the available space
// under an object.
fn slide(cell: GroundCell, heights: vec4f, ceilings: vec4f, steepest: f32, share: f32) -> f32 {
    let fall = cell.height - heights;
    let lost = min(share * max(fall - steepest, vec4f(0.0)), 0.125 * max(ceilings - heights, vec4f(0.0)));
    let gained = min(share * max(-fall - steepest, vec4f(0.0)), vec4f(0.125 * max(cell.ceiling - cell.height, 0.0)));
    return dot(gained - lost, vec4f(1.0));
}

/// Returns the cell after `dt` seconds of recovery. Use this to fade both tracks and rims
/// towards the untouched surface, as wind or fresh snow would.
///
/// Use a nonnegative `rate` per second and nonnegative `dt`. A positive rate leaves about a
/// third of the height difference after `1 / rate` seconds. Use 0 to disable recovery. When
/// `rate * dt` is below about 1e-6, 32-bit rounding makes recovery unreliable. Apply it less
/// often with a longer interval.
///
/// Recovered material can pack down again. The packing threshold `pressed` recovers with the
/// surface unless an object is touching it.
///
/// The ground never rises into an object that still rests on it.
@must_use
public fn ground_refill(cell: GroundCell, rate: f32, dt: f32) -> GroundCell {
    // The fresh material can pack again, so the pressed height recovers in the same way.
    let before = vec2f(cell.height, cell.pressed);
    let after = min(before * exp(-rate * dt), max(vec2f(cell.ceiling), before));

    // An object that touches the ground keeps fresh material out.
    let pressed = select(after.y, cell.pressed, cell.height >= cell.ceiling);
    return GroundCell(after.x, cell.loose, cell.ceiling, cell.exit_distance, pressed);
}
