//! Simulate a flag, curtain, sail or other sheet of cloth with one workgroup per sheet.
//!
//! Model the sheet as a grid of points. Links between neighbours resist stretching.
//! Diagonal links resist shear, which would skew a rectangle into a parallelogram.
//! Links that skip a point resist bending. The sheet can be a rectangle, narrow towards one
//! end, or be a triangle.
//!
//! The workgroup keeps the points in scratch memory during the simulation. Each
//! invocation can handle several points, so the grid can have more points than the
//! workgroup has invocations.
//!
//! ```wesl
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//! import gale_physics::effects::cloth::{
//!     Cloth, ClothMaterial, cloth_advance, cloth_count, cloth_finish, cloth_load,
//!     cloth_pinned, cloth_predict, cloth_relax_xpbd, cloth_solved
//! };
//! import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
//!
//! // Take one step under gravity with a little air drag. Pinned points stay in place.
//! fn step_cloth(cloth: Cloth, material: ClothMaterial, dt: f32, ctx: WorkgroupContext) -> Cloth {
//!     for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
//!         let state = cloth_load(cloth, point);
//!         let moved = particle_step_3d(state, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.5, dt);
//!         let free = state.position + moved.velocity * dt;
//!         cloth_predict(cloth, point, select(free, state.position, cloth_pinned(cloth, point)));
//!     }
//!     cloth_relax_xpbd(cloth, material, dt, ctx);
//!     for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
//!         let solved = cloth_solved(cloth, point);
//!         let velocity = (solved - cloth_load(cloth, point).position) / dt;
//!         cloth_finish(cloth, point, ParticleState_3d(solved, velocity));
//!     }
//!     return cloth_advance(cloth);
//! }
//! ```
//!
//! ### Simulate a sheet
//!
//! 1. Call `cloth_begin` with the shape of the sheet, such as
//!    `cloth_rectangle(vec2f(1.5, 1.0))`. Read your buffers, and pass every point to
//!    `cloth_store`. Then call `cloth_share_pins`.
//! 2. Take one or more steps as in the example. For wind, call `cloth_normal` before
//!    solving to find which way each point faces. Pass that direction to
//!    `gale_physics::dynamics::particle::plate_step`. If the direction is zero, use
//!    `particle_step_3d` because `plate_step` would skip gravity too. Resolve any
//!    contact between `cloth_solved` and `cloth_finish`.
//! 3. Read the result with `cloth_load`, write your buffers and call `cloth_end`.
//!
//! Number points along each row using `column + row * columns`. Only one invocation
//! may store, predict or finish a given point. The example splits this work evenly.
//!
//! ### Cut the sheet to shape
//!
//! `ClothCut` describes the sheet laid flat, by its four corners and how far each edge
//! curves. Every link then rests at the distance between its two points on the flat sheet.
//! The mass of a point also follows the cut: a point where the grid is narrow stands for
//! less cloth, and is lighter.
//!
//! ```wesl
//! import gale_physics::effects::cloth::{ClothCut, cloth_cut};
//!
//! // A square sail, 14 m wide at the head and 18 m at the foot. The first row is the head.
//! // The middle of the foot curves up by 1.5 m.
//! fn topsail() -> ClothCut {
//!     var cut = cloth_cut(vec2f(-7.0, 0.0), vec2f(7.0, 0.0), vec2f(-9.0, -15.0), vec2f(9.0, -15.0));
//!     cut.last_row_bulge = vec2f(0.0, 1.5);
//!     return cut;
//! }
//!
//! // A triangle. The fourth corner of the grid lies halfway along the edge from `b` to `c`.
//! fn triangle(a: vec2f, b: vec2f, c: vec2f) -> ClothCut {
//!     return cloth_cut(a, b, c, 0.5 * (b + c));
//! }
//! ```
//!
//! Prefer this triangle over one that puts two corners in the same place, which leaves a
//! whole row or column without length. The cells get smaller towards the fourth corner, and
//! the last one is itself a triangle. To draw that cell, split it along the diagonal that
//! ends in the fourth corner. To curve the edge from `b` to `c` outwards by `h` at its middle,
//! move the fourth corner out by `h` and give both halves of the edge, the last row and the
//! last column, a bulge of `h / 4` in the same direction.
//!
//! The flat sheet must not fold over itself, which nothing checks. Point each bulge across
//! its edge, not along it. An edge that curves into the sheet squeezes the rows or columns
//! beside it. Keep such a bulge below a quarter of the distance to the opposite edge, or
//! below a fifth if a neighbouring edge curves in too. Any curved edge also needs room at its
//! corners: it leaves each corner in the direction of the straight edge plus four times the
//! bulge, and must not run past the edge it meets there, which may be curved as well. Check
//! this at sharp corners above all.
//!
//! Links can be too short to keep their length. The solver leaves every link a little too
//! long. Next to a point that alone holds the sheet, the extra length is roughly a fifth to a half of
//! `points * acceleration * dt * dt`, however short the link is. Here `points` counts the
//! points of the sheet, and `acceleration` is how fast wind and gravity would speed up a free
//! point. For 506 points, 1200 steps per second and an acceleration of 120, that is 8 to 21
//! mm. Links shorter than this, down to a length of zero, do not make the sheet unstable, but
//! can stretch to several times their length.
//!
//! ### Read points of other invocations
//!
//! When reading another invocation's point, make sure it cannot change during the
//! read. Follow these rules even if you only need a few neighbours.
//!
//! - After `cloth_share_pins` returns, you can call `cloth_pinned` for any point. You
//!   can also call `cloth_normal` for any point until `cloth_relax_xpbd`. Neither
//!   needs an extra barrier.
//! - Call `cloth_load` for other points only right after `cloth_share_pins` or
//!   `cloth_advance`. Then call `workgroupBarrier()` before any `cloth_predict`.
//! - Call `cloth_solved` for other points only right after `cloth_relax_xpbd`. Then call
//!   `workgroupBarrier()` before any `cloth_finish`.
//!
//! Every invocation must reach these barriers, including those that read nothing.
//!
//! ### Keep positions near the origin
//!
//! Store positions relative to a point near the sheet, such as a fixed corner. The distance
//! that a point moves in one short step is tiny, and is lost when its coordinates are
//! large. See `gale_physics::effects::rope` for how far is too far.
//!
//! ### Step length and stretch
//!
//! Each step solves every link once, so tension travels only partway across the
//! sheet. A hanging sheet stretches more than the material settings predict. This
//! extra stretch increases with the number of points between the pins and the far
//! edge. Halving the step reduces it to about a quarter.
//!
//! The table estimates the extra stretch for rigid stretch links, soft shear and bend
//! links, points 0.1 apart and gravity of 9.8. Stiffer shear and bend links reduce
//! it.
//!
//! | Points from top to bottom | 600 steps per second | 1200 steps per second |
//! |---|---|---|
//! | 16 | 0.2% | 0.05% |
//! | 32 | 0.4% | 0.1% |
//!
//! Strong wind pulls harder than gravity, and stretches the sheet further. Points further
//! apart stretch less, in proportion: at 1 apart, a tenth of the table.
//!
//! The next table is for sails of 23 by 22 points and 5 to 24 m wide, filled by a steady push
//! of 12 times gravity. The stretch links have a compliance of 1e-6 and the cloth weighs 0.8
//! per area. Half of the links between neighbours in a row or column stretch by less than 1%
//! at 600 steps per second. The table gives the stretch that 99% of them stay below, from the
//! largest sail to the smallest. The few links next to a corner that alone holds part of the
//! sheet stretch two to four times as much. Use the figures as a guide: a sail held tight and
//! flat, or one with softer diagonal links, stretches further.
//!
//! | Sail | 600 steps per second | 1200 steps per second |
//! |---|---|---|
//! | Square, held along the head and at both lower corners | 3% to 7% | 1.3% to 3% |
//! | Triangular, held along one edge and at the opposite corner | 6% to 15% | 2.5% to 6% |
//!
//! Diagonal links also resist stretching a little. For cloth that drapes freely, give them
//! a much larger compliance than the stretch links.
//!
//! ### Rules for calling
//!
//! `cloth_begin`, `cloth_share_pins`, `cloth_relax_xpbd`, `cloth_advance` and `cloth_end`
//! are collective. Every invocation in the workgroup must call them in the same order,
//! including invocations without a point. All arguments must be the same, apart from each
//! invocation's own `ctx`. Calls must not depend on a condition that differs between
//! invocations.
//!
//! If your shader returns early or skips collective calls when `cloth_ok` is false, take the
//! cut, columns and rows from constants, a uniform buffer or a read-only storage buffer. If
//! any of them comes from a `read_write` buffer, browsers cannot tell that `cloth_ok` is the same for every
//! invocation, and reject the shader.
//!
//! The other functions are ordinary calls. They ignore points past the end of the sheet.
//!
//! ### Memory
//!
//! A sheet needs 6 words of `workgroup::scratch` per point, plus one word for every 32
//! points or part of them. The cut takes no scratch memory. Set the scratch size when you
//! create the pipeline, because the default of 4 words per invocation is often too small.
//! WebGPU guarantees 16 KB of workgroup memory, which is enough for 677 points if nothing
//! else uses it. If the sheet does not fit, `cloth_ok` is false and `workgroup::scratch::scratch_report_exhaustion`
//! reports how many words are missing.
//!
//! These functions need the WGSL language feature `unrestricted_pointer_parameters`.

import gale_physics::constraints::distance::{PointPair_3d, distance_xpbd_3d};
import gale_physics::dynamics::particle::ParticleState_3d;
import nibe_gpu::collections::bitset::{bitset_mask, bitset_test, bitset_word_count, bitset_word_index};
import nibe_gpu::curve::bezier_patch::{
    BilinearPatch_vec2f,
    bilinear_patch_derivative_u_vec2f,
    bilinear_patch_derivative_v_vec2f,
    bilinear_patch_point_vec2f
};
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import workgroup::arena::Allocation;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{scratch, scratch_acquire, scratch_release};

// Limit each grid dimension so the scratch word count cannot overflow.
const max_side = 4096u;

// Smallest sine of the angle between a row and a column that gives a usable normal.
const min_normal_sine = 1e-5;

// Temporary value in a pinned point's velocity slot until `cloth_share_pins` records
// the pin.
const pin_mark = 0xffffffffu;

/// The shape of a sheet laid flat, before anything pulls on it. Create it with
/// `cloth_rectangle` or `cloth_cut`, then set the bulges of any curved edges.
///
/// Four corners and four edges describe the sheet, in any flat coordinates that use the
/// scene's length unit. Rows and columns divide the edges evenly.
///
/// A bulge says how far the middle of an edge lies from the straight line between its two
/// corners. The edge follows a parabola through the corners and that point. The curve fades
/// quickly into the sheet: halfway to the opposite edge, an eighth of it is left.
public struct ClothCut {
    /// Corner at the first column of the first row.
    first_row_start: vec2f,
    /// Corner at the last column of the first row.
    first_row_end: vec2f,
    /// Corner at the first column of the last row.
    last_row_start: vec2f,
    /// Corner at the last column of the last row.
    last_row_end: vec2f,
    /// Offset of the middle of the first row. Zero for a straight edge.
    first_row_bulge: vec2f,
    /// Offset of the middle of the last row. Zero for a straight edge.
    last_row_bulge: vec2f,
    /// Offset of the middle of the first column. Zero for a straight edge.
    first_column_bulge: vec2f,
    /// Offset of the middle of the last column. Zero for a straight edge.
    last_column_bulge: vec2f,
}

/// A sheet held in scratch memory. Create it with `cloth_begin`.
public struct Cloth {
    /// The scratch memory that holds the points. Its length is zero if the sheet could not
    /// be created.
    allocation: Allocation,
    /// Number of columns and rows, or zero if the sheet could not be created.
    size: vec2u,
    /// Half of scratch storage holding the positions (0 or 1). `cloth_advance` swaps
    /// the halves.
    front: u32,
    /// Shape of the sheet laid flat.
    cut: ClothCut,
}

/// How heavy the sheet is, and how it responds to stretching, shearing and bending. Higher
/// compliance lets a link change length more easily. Zero makes it rigid.
public struct ClothMaterial {
    /// Mass of a piece of cloth with an area of 1. Must be positive, and give every point a
    /// mass between 2^-60 and 2^60.
    mass_per_area: f32,
    /// Length that a link along a row or column gives per unit of force.
    stretch_compliance: f32,
    /// Length that a diagonal link gives per unit of force. Larger values let the cloth
    /// drape more easily.
    shear_compliance: f32,
    /// Change in length per unit of force for a link spanning two grid spacings.
    /// Larger values let the sheet fold more easily.
    bend_compliance: f32,
}

/// Returns the cut of a rectangular sheet. `size.x` is the distance from the first column to
/// the last, and `size.y` from the first row to the last. Both must be positive.
///
/// With points `spacing` apart, and at least two rows and columns, the size is
/// `vec2f(f32(columns - 1u), f32(rows - 1u)) * spacing`. For a strip with a single row or
/// column of points, pass the strip's own width as the other side. It decides the mass.
@must_use
public fn cloth_rectangle(size: vec2f) -> ClothCut {
    return cloth_cut(vec2f(0.0), vec2f(size.x, 0.0), vec2f(0.0, size.y), size);
}

/// Returns the cut of a sheet with straight edges between four corners. The first two are
/// the ends of the first row and the last two are the ends of the last row. Each pair
/// starts at the first column.
///
/// The corners must enclose an area, also for a sheet with a single row or column of points.
/// The sheet must not cross itself or fold back: going around it, every corner must turn the
/// same way or not at all. Avoid extremely slanted cells, with an area below about 1e-4 times
/// the product of two sides, because rounding can then erase the mass of a point. The module
/// introduction explains how to cut a triangle.
@must_use
public fn cloth_cut(
    first_row_start: vec2f,
    first_row_end: vec2f,
    last_row_start: vec2f,
    last_row_end: vec2f,
) -> ClothCut {
    let straight = vec2f(0.0);
    return ClothCut(
        first_row_start,
        first_row_end,
        last_row_start,
        last_row_end,
        straight,
        straight,
        straight,
        straight,
    );
}

/// Reserves scratch memory for a sheet of `columns` by `rows` points, cut to the shape
/// `cut`. Collective.
///
/// Every invocation must pass the same `columns`, `rows` and `cut`. `columns` and `rows`
/// must each be from 1 to 4096. Values outside this range fail without reporting a memory
/// shortage. Check `cloth_ok` before using results. Always call `cloth_end` when finished,
/// even if `cloth_ok` is false.
@must_use
public fn cloth_begin(columns: u32, rows: u32, cut: ClothCut, ctx: WorkgroupContext) -> Cloth {
    // A request for zero words fails without counting as a shortage.
    let valid = columns >= 1u && columns <= max_side && rows >= 1u && rows <= max_side;
    let count = select(0u, columns * rows, valid);
    let allocation = scratch_acquire(6u * count + bitset_word_count(count), ctx);
    return Cloth(allocation, select(vec2u(0u), vec2u(columns, rows), allocation.length > 0u), 0u, cut);
}

/// Returns whether the sheet was created. All invocations receive the same answer. If it is
/// false, the other functions do nothing, and those that return a point return zero.
@must_use
public fn cloth_ok(cloth: Cloth) -> bool {
    return cloth.allocation.length > 0u;
}

/// Returns the number of points, or zero if the sheet could not be created.
@must_use
public fn cloth_count(cloth: Cloth) -> u32 {
    return cloth.size.x * cloth.size.y;
}

/// Returns where a point lies on the flat sheet, in the coordinates of its `ClothCut`, or
/// zero for a point past the end of the sheet. Use it to lay out the sheet before the first
/// step, or to place a texture.
///
/// If the sheet has a single row, its points lie on the edge of the first row. If it has a
/// single column, they lie on the edge of the first column.
@must_use
public fn cloth_flat_position(cloth: Cloth, point: u32) -> vec2f {
    if point >= cloth_count(cloth) {
        return vec2f(0.0);
    }
    let cut = cloth.cut;
    let at = vec2f(vec2u(point % cloth.size.x, point / cloth.size.x)) * grid_step(cloth);
    return bilinear_patch_point_vec2f(straight_patch(cut), at) + bulge_at(cut, at);
}

/// Returns the mass that the solver gives a point, or zero for a point past the end of the
/// sheet. Divide a force on the point by it to get an acceleration.
///
/// The mass is `material.mass_per_area` times the average area of the grid cells that touch
/// the point. Near curved edges the area is an estimate. In a grid of 23 by 22 points it is
/// within about 0.5% for a bulge of a tenth of the sheet, and 2% for a quarter. A point at an edge counts as much as its neighbours inside, as if the
/// sheet had a hem. All points together therefore weigh more than the flat sheet, by a
/// factor of about `columns / (columns - 1) * rows / (rows - 1)`.
///
/// The result is meant for a sheet with both rows and columns. With a single row, each point
/// stands for the full height of the cut. With a single column, it stands for the full width.
@must_use
public fn cloth_mass(cloth: Cloth, material: ClothMaterial, point: u32) -> f32 {
    if point >= cloth_count(cloth) {
        return 0.0;
    }
    let place = vec2u(point % cloth.size.x, point / cloth.size.x);
    return material.mass_per_area * cell_area(cloth, place);
}

/// Sets the position and velocity of a point before the first step.
///
/// Set `pinned` to true to keep the point exactly where `cloth_predict` puts it
/// during the solve. A pinned point starts with zero velocity regardless of `state`.
/// Store every point before calling `cloth_share_pins`.
public fn cloth_store(cloth: Cloth, point: u32, state: ParticleState_3d, pinned: bool) {
    if point < cloth_count(cloth) {
        store_words(position_start(cloth, point), bitcast<vec3u>(state.position));
        store_words(other_start(cloth, point), select(bitcast<vec3u>(state.velocity), vec3u(pin_mark), pinned));
    }
}

/// Shares the pin settings across the workgroup. Call this collective once after
/// storing every point and before any other use of the sheet. It waits for all
/// invocations before and after sharing the settings.
public fn cloth_share_pins(cloth: Cloth, ctx: WorkgroupContext) {
    let count = cloth_count(cloth);
    workgroupBarrier();

    // Collect the marks of 32 points into the bits of one word.
    for (var word = ctx.index; word < bitset_word_count(count); word += WORKGROUP_SIZE) {
        var bits = 0u;
        for (var bit = 0u; bit < 32u && word * 32u + bit < count; bit++) {
            let marked = scratch[other_start(cloth, word * 32u + bit)] == pin_mark;
            bits |= select(0u, bitset_mask(bit), marked);
        }
        scratch[cloth.allocation.first + 6u * count + word] = bits;
    }
    workgroupBarrier();

    // Replace the marks with a velocity of zero.
    for (var point = ctx.index; point < count; point += WORKGROUP_SIZE) {
        if cloth_pinned(cloth, point) {
            store_words(other_start(cloth, point), vec3u(0u));
        }
    }
    workgroupBarrier();
}

/// Returns whether a point is pinned, or false for a point past the end of the sheet.
@must_use
public fn cloth_pinned(cloth: Cloth, point: u32) -> bool {
    let count = cloth_count(cloth);
    if point >= count {
        return false;
    }
    return bitset_test(scratch[bitset_word_index(cloth.allocation.first + 6u * count, point)], point);
}

/// Returns a point's position and velocity at the start of the current step, or zero for a
/// point past the end of the sheet.
///
/// Read the velocity before `cloth_predict` overwrites it. The position remains
/// available until `cloth_finish`. See the module introduction before reading another
/// invocation's point.
@must_use
public fn cloth_load(cloth: Cloth, point: u32) -> ParticleState_3d {
    if point >= cloth_count(cloth) {
        return ParticleState_3d(vec3f(0.0), vec3f(0.0));
    }
    return ParticleState_3d(load_vector(position_start(cloth, point)), load_vector(other_start(cloth, point)));
}

/// Returns a unit vector perpendicular to the sheet at the start of the step. Its
/// direction is the cross product of the direction of increasing column number with
/// the direction of increasing row number.
///
/// The result is zero where the sheet has collapsed so far that its row and column run
/// along the same line, within about 0.0006 degrees, or where neighbours are closer than
/// about 4.4e-16. It is also zero if the sheet has only one row or column, and for a point
/// past its end. Call it before `cloth_relax_xpbd`.
///
/// At the fourth corner of a triangular sheet, row and column run along the same edge. There
/// the result is zero or points in a wrong direction, and it is unreliable at the corner's two
/// neighbours along the edge. If that matters, use the normal of the point one row and one
/// column further in.
@must_use
public fn cloth_normal(cloth: Cloth, point: u32) -> vec3f {
    if point >= cloth_count(cloth) {
        return vec3f(0.0);
    }

    // Compare the neighbours on both sides. At an edge, use the point itself instead of
    // the missing neighbour.
    let place = vec2u(point % cloth.size.x, point / cloth.size.x);
    let low = max(place, vec2u(1u)) - 1u;
    let high = min(place + 1u, cloth.size - 1u);
    let along_row = position_at(cloth, vec2u(high.x, place.y)) - position_at(cloth, vec2u(low.x, place.y));
    let along_column = position_at(cloth, vec2u(place.x, high.y)) - position_at(cloth, vec2u(place.x, low.y));

    // Normalize both directions so grid spacing does not affect the result. The cross
    // product's length is then the sine of the angle. Below the threshold, rounding
    // dominates.
    let normal = cross(normalize_or_zero_vec3f(along_row), normalize_or_zero_vec3f(along_column));
    let sine = length(normal);
    if sine < min_normal_sine {
        return vec3f(0.0);
    }
    return normal / sine;
}

/// Stores a point's predicted position before the links pull it into place. This
/// overwrites the velocity returned by `cloth_load`.
///
/// Call it for every point before each `cloth_relax_xpbd`. For a pinned point, pass the
/// place where it should be: its current position, or a new one to drag the cloth along.
public fn cloth_predict(cloth: Cloth, point: u32, position: vec3f) {
    if point < cloth_count(cloth) {
        store_words(other_start(cloth, point), bitcast<vec3u>(position));
    }
}

/// Adjusts the predicted positions to bring links back towards their rest lengths.
/// Call this collective once per step after `cloth_predict`. Read the result with
/// `cloth_solved`.
///
/// `dt` is the length of the step in seconds and must be positive. The limits in
/// `gale_physics::solvers::xpbd` apply. Points of a link closer than about 4.4e-16 have no
/// direction to be pushed apart in, so that link does nothing.
///
/// Waits for all invocations before and after solving.
public fn cloth_relax_xpbd(cloth: Cloth, material: ClothMaterial, dt: f32, ctx: WorkgroupContext) {
    let density = material.mass_per_area;
    workgroupBarrier();
    relax_links(cloth, LinkSet(false, 1u, 0u, material.stretch_compliance), density, dt, ctx);
    relax_links(cloth, LinkSet(true, 1u, 0u, material.stretch_compliance), density, dt, ctx);
    relax_links(cloth, LinkSet(false, 1u, 1u, material.shear_compliance), density, dt, ctx);
    relax_links(cloth, LinkSet(false, 1u, 2u, material.shear_compliance), density, dt, ctx);
    relax_links(cloth, LinkSet(false, 2u, 0u, material.bend_compliance), density, dt, ctx);
    relax_links(cloth, LinkSet(true, 2u, 0u, material.bend_compliance), density, dt, ctx);
}

/// Returns where `cloth_relax_xpbd` moved a point, or zero for a point past the end of the
/// sheet. Call it before `cloth_finish`. The module introduction explains how to read
/// points of other invocations.
@must_use
public fn cloth_solved(cloth: Cloth, point: u32) -> vec3f {
    if point >= cloth_count(cloth) {
        return vec3f(0.0);
    }
    return load_vector(other_start(cloth, point));
}

/// Sets a point's position and velocity at the end of the step. Call it for every point
/// after `cloth_relax_xpbd`, then call `cloth_advance`.
///
/// After finishing a point, wait for `cloth_advance` before reading it again. Until
/// then, `cloth_load` and `cloth_solved` can read the wrong values.
public fn cloth_finish(cloth: Cloth, point: u32, state: ParticleState_3d) {
    // Write each value where the next step expects it, after the halves have swapped.
    if point < cloth_count(cloth) {
        store_words(other_start(cloth, point), bitcast<vec3u>(state.position));
        store_words(position_start(cloth, point), bitcast<vec3u>(state.velocity));
    }
}

/// Ends the step and returns the sheet for the next step. Call this collective after
/// `cloth_finish`. Use only the returned sheet from then on.
///
/// Waits for all invocations, so every point can be read afterwards.
@must_use
public fn cloth_advance(cloth: Cloth) -> Cloth {
    workgroupBarrier();
    return Cloth(cloth.allocation, cloth.size, 1u - cloth.front, cloth.cut);
}

/// Releases the sheet's scratch memory. Collective. Call it once for every `cloth_begin`,
/// also when `cloth_ok` is false.
///
/// First release everything you acquired from the stack end of `workgroup::scratch`
/// after creating this sheet. Otherwise the sheet's memory stays reserved.
public fn cloth_end(cloth: Cloth, ctx: WorkgroupContext) {
    // Releasing a failed allocation has no effect.
    _ = scratch_release(cloth.allocation, ctx);
}

// All links that join points the same number of columns and rows apart.
struct LinkSet {
    // Whether the links lead from row to row instead of from column to column.
    down: bool,
    // How many columns or rows each link spans, 1 or 2.
    reach: u32,
    // 0 for straight links. For diagonal ones, 1 if the row grows with the column and 2 if
    // it shrinks.
    slope: u32,
    compliance: f32,
}

// Solve the links in two passes with a barrier after each. Assign groups of `reach`
// consecutive starting points to alternate passes so no two links in a pass share a
// point.
fn relax_links(cloth: Cloth, links: LinkSet, density: f32, dt: f32, ctx: WorkgroupContext) {
    // Measure the sheet along the links and across them.
    let along = select(cloth.size.x, cloth.size.y, links.down);
    let across = select(cloth.size.y, cloth.size.x, links.down);
    let lines = max(across, 1u) - min(links.slope, 1u);
    let period = 2u * links.reach;

    // In an evenly spaced sheet all links of a set are alike, so measure them once.
    let even = evenly_spaced(cloth.cut);
    let near_end = vec2u(0u, select(0u, 1u, links.slope == 2u));
    let far_end = vec2u(links.reach, select(0u, 1u, links.slope == 1u));
    let even_length = flat_distance(cloth, select(near_end, near_end.yx, links.down), select(far_end, far_end.yx, links.down));
    let even_inverse_mass = 1.0 / (density * cell_area(cloth, vec2u(0u)));

    for (var half = 0u; half < 2u; half++) {
        // Count the links per line in this pass, then distribute them across
        // invocations.
        let first = half * links.reach;
        let room = max(along, first + links.reach) - first - links.reach;
        let per_line = room / period * links.reach + min(room % period, links.reach);
        for (var link = ctx.index; link < per_line * lines; link += WORKGROUP_SIZE) {
            let step = link % per_line;
            let line = link / per_line;
            let start = first + step / links.reach * period + step % links.reach;

            // Find the two points, swapping rows and columns for links that lead down.
            let near = vec2u(start, line) + near_end;
            let far = vec2u(start, line) + far_end;
            let a = select(near, near.yx, links.down);
            let b = select(far, far.yx, links.down);
            var rest_length = even_length;
            var inverse_masses = vec2f(even_inverse_mass);
            if !even {
                rest_length = flat_distance(cloth, a, b);
                inverse_masses = 1.0 / (density * vec2f(cell_area(cloth, a), cell_area(cloth, b)));
            }
            relax_link(cloth, a, b, rest_length, inverse_masses, links.compliance, dt);
        }
        workgroupBarrier();
    }
}

// Adjust the two endpoints of a link at grid coordinates `a` and `b`.
fn relax_link(
    cloth: Cloth,
    a: vec2u,
    b: vec2u,
    rest_length: f32,
    inverse_masses: vec2f,
    compliance: f32,
    dt: f32,
) {
    let first = a.x + a.y * cloth.size.x;
    let second = b.x + b.y * cloth.size.x;
    let pinned = vec2(cloth_pinned(cloth, first), cloth_pinned(cloth, second));
    let solved = distance_xpbd_3d(
        PointPair_3d(load_vector(other_start(cloth, first)), load_vector(other_start(cloth, second))),
        select(inverse_masses, vec2f(0.0), pinned),
        rest_length,
        compliance,
        dt,
    );
    store_words(other_start(cloth, first), bitcast<vec3u>(solved.a));
    store_words(other_start(cloth, second), bitcast<vec3u>(solved.b));
}

// The flat sheet blends its first and last row in proportion to the height `at.y`, and then
// adds `bulge_at`. Here `at` runs from 0 to 1 along both sides of the grid.

// Returns how much `at` changes from one column and one row to the next. A side with a
// single point keeps `at` at zero, whatever the step.
fn grid_step(cloth: Cloth) -> vec2f {
    return 1.0 / vec2f(max(cloth.size, vec2u(2u)) - 1u);
}

// Returns whether any edge of the sheet is curved.
fn curved(cut: ClothCut) -> bool {
    return any(vec4f(cut.first_row_bulge, cut.last_row_bulge) != vec4f(0.0))
        || any(vec4f(cut.first_column_bulge, cut.last_column_bulge) != vec4f(0.0));
}

// Returns whether all cells of the grid are the same, as in a rectangle. Compares both pairs
// of opposite edges, because rounding can make one pair look equal when the other is not.
fn evenly_spaced(cut: ClothCut) -> bool {
    return all(cut.first_row_end - cut.first_row_start == cut.last_row_end - cut.last_row_start)
        && all(cut.last_row_start - cut.first_row_start == cut.last_row_end - cut.first_row_end)
        && !curved(cut);
}

// Returns the sheet as it would be with straight edges.
fn straight_patch(cut: ClothCut) -> BilinearPatch_vec2f {
    return BilinearPatch_vec2f(cut.first_row_start, cut.first_row_end, cut.last_row_start, cut.last_row_end);
}

// Returns how far the curved edges shift a place on the sheet.
fn bulge_at(cut: ClothCut, at: vec2f) -> vec2f {
    let near = (1.0 - at) * (1.0 - at) * (1.0 - at);
    let far = at * at * at;
    let arch = 4.0 * at * (1.0 - at);
    return arch.x * (near.y * cut.first_row_bulge + far.y * cut.last_row_bulge)
        + arch.y * (near.x * cut.first_column_bulge + far.x * cut.last_column_bulge);
}

// Returns the distance between two grid points on the flat sheet.
fn flat_distance(cloth: Cloth, a: vec2u, b: vec2u) -> f32 {
    // Find the offset between the points directly instead of subtracting their positions,
    // which would lose accuracy. Between straight edges, the offset is exactly the slope
    // halfway between the points times the difference in `at`.
    let cut = cloth.cut;
    let step = grid_step(cloth);
    let halfway = 0.5 * vec2f(a + b) * step;
    let change = (vec2f(b) - vec2f(a)) * step;
    let slope_x = bilinear_patch_derivative_u_vec2f(straight_patch(cut), halfway);
    let slope_y = bilinear_patch_derivative_v_vec2f(straight_patch(cut), halfway);
    var offset = change.x * slope_x + change.y * slope_y;
    if curved(cut) {
        offset += bulge_at(cut, vec2f(b) * step) - bulge_at(cut, vec2f(a) * step);
    }
    return length(offset);
}

// Returns the average area of the grid cells that touch a point of the flat sheet.
fn cell_area(cloth: Cloth, place: vec2u) -> f32 {
    // Measure the slopes at the middle of the touching cells. Inside the sheet that is the
    // point itself, and at an edge half a cell further in.
    let cut = cloth.cut;
    let step = grid_step(cloth);
    let at = clamp(vec2f(place) * step, 0.5 * step, 1.0 - 0.5 * step);
    var slope_x = bilinear_patch_derivative_u_vec2f(straight_patch(cut), at);
    var slope_y = bilinear_patch_derivative_v_vec2f(straight_patch(cut), at);

    // Add the derivatives of `bulge_at`.
    if curved(cut) {
        let near = 1.0 - at;
        let fade_near = near * near * near;
        let fade_far = at * at * at;
        let arch = 4.0 * at * near;
        let tilt = 4.0 - 8.0 * at;
        slope_x += tilt.x * (fade_near.y * cut.first_row_bulge + fade_far.y * cut.last_row_bulge)
            + 3.0 * arch.y * (at.x * at.x * cut.last_column_bulge - near.x * near.x * cut.first_column_bulge);
        slope_y += tilt.y * (fade_near.x * cut.first_column_bulge + fade_far.x * cut.last_column_bulge)
            + 3.0 * arch.x * (at.y * at.y * cut.last_row_bulge - near.y * near.y * cut.first_row_bulge);
    }
    return abs(slope_x.x * slope_y.y - slope_x.y * slope_y.x) * step.x * step.y;
}

// Returns the first scratch word index for the point's position.
fn position_start(cloth: Cloth, point: u32) -> u32 {
    return cloth.allocation.first + 3u * (point + cloth.front * cloth_count(cloth));
}

// Returns the first scratch word index for the velocity, reused for the predicted
// position during a step.
fn other_start(cloth: Cloth, point: u32) -> u32 {
    return cloth.allocation.first + 3u * (point + (1u - cloth.front) * cloth_count(cloth));
}

// Returns the position of the point at a column and row.
fn position_at(cloth: Cloth, place: vec2u) -> vec3f {
    return load_vector(position_start(cloth, place.x + place.y * cloth.size.x));
}

// Reads three words of scratch memory as a vector.
fn load_vector(first: u32) -> vec3f {
    return bitcast<vec3f>(vec3u(scratch[first], scratch[first + 1u], scratch[first + 2u]));
}

// Writes three words of scratch memory.
fn store_words(first: u32, words: vec3u) {
    scratch[first] = words.x;
    scratch[first + 1u] = words.y;
    scratch[first + 2u] = words.z;
}
