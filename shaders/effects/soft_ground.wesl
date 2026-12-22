//! Footprints, wheel tracks and other marks in snow, sand and mud.
//!
//! The ground is a grid of square cells, each with its own height. An object presses the
//! cells below it down. Some of the material packs together, and the rest is pushed out from
//! under the object and piles up in a rim around it. Slopes that are too steep slide down,
//! and marks can slowly fill in.
//!
//! Marks never push back on the object. The y axis points up.
//!
//! Store a `GroundCell` (20 bytes) for each cell, in two buffers. Every pass reads all cells
//! from one buffer and writes all of them to the other, then the buffers swap roles. Start
//! with zeros for untouched ground.
//!
//! ### Run a step
//!
//! A step is a series of dispatches:
//!
//! 1. One dispatch lets the ground slide and recover, then presses the objects into it. Call
//!    `ground_slump`, `ground_refill` and `ground_press`, in this order.
//! 2. One or more dispatches move the displaced material outwards. Call `ground_spread`.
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
//! `ground_press` needs the height of the lowest point of any object above the cell. For a
//! ball, `nibe_gpu::geom::sphere::sphere_ray_interval` calculates it directly, as above. A
//! column that only grazes the ball may count as a hit or a miss. For any other shape with a
//! signed distance, walk up the column from the bottom until you meet it:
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
//! This walk is less exact at the outline of the object. It counts columns that pass within
//! 0.001 as touching, and it can run out of steps where the side of the object is nearly
//! vertical. Such a column stays open.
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
//! Ground only slides where neighbouring cells differ in height by more than the slope times
//! the distance between their centres. If a rim looks jagged, lower the slope, raise the
//! slump rate or use smaller cells.
//!
//! Use one material, spacing and time step for the whole grid. Where two materials meet,
//! material would appear or vanish. Give each kind of ground its own grid instead.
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
//! Material moves at most one cell per spread dispatch. With one per step, at 120 steps per
//! second, nearly all of it leaves the space under a round object 8 cells wide within a
//! quarter of a second. Under one 24 cells wide it takes a bit over half a second. This is for
//! an object with open ground on all sides. Long shapes and objects at the edge of the grid
//! take longer. Add dispatches for larger objects. When an object leaves early, the material
//! still under it falls back into the mark.
//!
//! The way out from under an object is an estimate that takes a few passes to adjust when the
//! contact changes. Until then some material moves the wrong way. A rim can become visibly
//! lopsided if a wide object rested on one side just before. If an object covers the whole
//! grid, material has nowhere to go, and the ground can be uneven after it lifts.

import nibe_gpu::math::float::stable::expm1_f32;

/// Pass this to `ground_press` as `underside` where no object is above the cell.
public const ground_open = 1e30;

/// The state of one column of ground.
public struct GroundCell {
    /// Height of the surface above the untouched ground, in length units. Negative in a mark.
    height: f32,
    /// Displaced material on its way out from under an object, as a height in length units.
    /// It is not part of `height`.
    loose: f32,
    /// Height of the object above the cell at the last step, which the ground can't pass.
    ceiling: f32,
    /// Estimated distance, in cells, to the nearest place with room for loose material.
    exit_distance: f32,
    /// Lowest height that objects have pressed the ground to, in length units. Material only
    /// packs together below it. Zero or negative. `ground_refill` raises it again.
    pressed: f32,
}

/// How the ground gives way.
public struct GroundMaterial {
    /// How far the ground can be pressed down, in length units. Must be positive. Objects can
    /// sink deeper, but the ground stops there.
    depth: f32,
    /// Share of the pressed material that packs together and disappears, from 0 to 1. The
    /// rest forms the rim.
    packing: f32,
    /// Steepest slope that stays in place, as rise over run. Must be nonnegative.
    slope: f32,
    /// How fast steeper slopes slide down, per second. Must be nonnegative.
    slump_rate: f32,
}

// Smallest distance from a full cell to one with room, in cells. It gives a cell that has
// just been covered a way out before the estimate catches up.
const nearest_exit = 0.70710678;

/// Returns the cell after pressing an object into it. `underside` is the height of the
/// lowest point of the object above the cell, or `ground_open` without an object.
///
/// Call this in every step, also where nothing touches the ground, so that the cell notices
/// when an object has left.
///
/// Ground packs together the first time an object presses it to a new depth. Rims, and
/// material that has fallen back into a mark, are only pushed aside.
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

// Returns the cell after as much loose material as possible has settled on it. Full cells
// get an exit distance of at least `nearest_exit` and all others get zero.
fn settle(cell: GroundCell) -> GroundCell {
    let height = min(cell.height + cell.loose, max(cell.ceiling, cell.height));
    let loose = max(cell.loose - (height - cell.height), 0.0);
    let is_full = height >= cell.ceiling;
    let exit_distance = select(0.0, max(cell.exit_distance, nearest_exit), is_full);
    return GroundCell(height, loose, cell.ceiling, exit_distance, cell.pressed);
}

/// Returns the cell after loose material has moved up to one cell towards the edge of the
/// object. Material that finds room settles there.
///
/// Pass the four neighbouring cells before the pass: along x, then along z, with the lower
/// coordinate first. At the edge of the grid, pass the cell itself as the missing neighbour.
/// An object that pushes material against this wall piles it up high. To let the material
/// fall off instead, pass `GroundCell(0.0, 0.0, ground_open, 0.0, 0.0)`.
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
    // Work out how the neighbours settle too, so that both sides agree on what moves.
    let here = settle(cell);
    let a = settle(x_minus);
    let b = settle(x_plus);
    let c = settle(z_minus);
    let d = settle(z_plus);
    let exits = vec4f(a.exit_distance, b.exit_distance, c.exit_distance, d.exit_distance);
    let arriving = vec4f(a.loose, b.loose, c.loose, d.loose);

    // Each neighbour that is closer to an exit takes up to a quarter of the loose material.
    let fall = here.exit_distance - exits;
    let kept = max(1.0 - 0.25 * dot(clamp(fall, vec4f(0.0), vec4f(1.0)), vec4f(1.0)), 0.0);
    let received = 0.25 * dot(clamp(-fall, vec4f(0.0), vec4f(1.0)), arriving);

    // A full cell is one cell further from the exit than its closest neighbours, measured
    // in a straight line. Moving halfway there stops neighbours from swapping values.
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

// The estimate would grow for ever while an object covers the whole grid.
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
/// `spacing` is the positive distance between the centres of neighbouring cells, and `dt`
/// must be nonnegative. Long steps slide more slowly than `slump_rate` asks for.
///
/// Pass the same `spacing`, `material` and `dt` for every cell. Then material only moves
/// between cells: the sum of `height` over the grid stays the same, apart from rounding. The
/// ground never rises into an object or sinks below `-material.depth`.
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

// Returns the height gained from four neighbours at the same distance. `steepest` is the
// largest difference in height that stays in place. No neighbour can fill more than an
// eighth of the room below an object.
fn slide(cell: GroundCell, heights: vec4f, ceilings: vec4f, steepest: f32, share: f32) -> f32 {
    let fall = cell.height - heights;
    let lost = min(share * max(fall - steepest, vec4f(0.0)), 0.125 * max(ceilings - heights, vec4f(0.0)));
    let gained = min(share * max(-fall - steepest, vec4f(0.0)), vec4f(0.125 * max(cell.ceiling - cell.height, 0.0)));
    return dot(gained - lost, vec4f(1.0));
}

/// Returns the cell after `dt` seconds of recovery, such as fresh snow or wind filling old
/// tracks. Marks and rims both fade towards the untouched surface.
///
/// `rate` is how fast they fade, per second. Must be nonnegative. After `1 / rate` seconds
/// about a third is left. At 0 marks stay for ever. With 32-bit numbers, a rate times `dt`
/// below about 1e-6 is unreliable, so run slow recovery in fewer, longer steps.
///
/// The part of a mark that has recovered can pack together again when something presses it.
/// `pressed` keeps track of this. It doesn't recover while an object touches the ground.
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
