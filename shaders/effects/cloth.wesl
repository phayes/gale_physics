//! Simulate a flag, curtain or sail with one workgroup per sheet. You can cut the cloth
//! into a rectangle, a tapered shape or a triangle, and curve any edge.
//!
//! The cloth is a grid of points joined by links. Links between neighbours along a row or
//! column resist stretching. Diagonal links resist shear, the sideways motion that turns a
//! rectangle into a parallelogram. Links that skip one point resist bending.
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
//! 1. Pass the column count, row count and flat shape to `cloth_begin`. For a sheet 1.5
//!    units wide and 1 unit high, use `cloth_rectangle(vec2f(1.5, 1.0))` for the shape.
//!    Read each point from your buffers and call `cloth_store` for it. Once all points are
//!    stored, call `cloth_share_pins`.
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
//! Use `ClothCut` to describe the cloth laid flat and unstretched. Set the four corners and
//! choose how much each edge curves. The distance between two linked points on this pattern
//! is the link's rest length. Where the sheet narrows, each point represents less cloth and
//! has less mass.
//!
//! ```wesl
//! import gale_physics::effects::cloth::{ClothCut, cloth_cut};
//!
//! // This square sail is 14 m wide at the top (the first row) and 18 m at the bottom.
//! // The bottom edge curves upwards by 1.5 m at its midpoint.
//! fn topsail() -> ClothCut {
//!     var cut = cloth_cut(vec2f(-7.0, 0.0), vec2f(7.0, 0.0), vec2f(-9.0, -15.0), vec2f(9.0, -15.0));
//!     cut.last_row_bulge = vec2f(0.0, 1.5);
//!     return cut;
//! }
//!
//! // Put the fourth grid corner halfway between `b` and `c` to make a triangle.
//! fn triangle(a: vec2f, b: vec2f, c: vec2f) -> ClothCut {
//!     return cloth_cut(a, b, c, 0.5 * (b + c));
//! }
//! ```
//!
//! For a triangle, use the midpoint shown above. Putting two corners in the same place
//! would shrink an entire row or column to zero length. The cells get smaller towards the
//! fourth corner. The last cell is triangular. When drawing it, split it along the diagonal
//! that ends at the fourth corner.
//!
//! To curve the edge from `b` to `c` outwards by `h` at its midpoint, move the fourth
//! corner out by `h`. Set the bulges of the last row and last column to `h / 4` in the same
//! direction. Each covers half of the curved edge.
//!
//! Check that the flat sheet never folds over itself. The shader does not check this for
//! you.
//!
//! - Point each bulge across its edge. A bulge along the edge shifts points along it.
//! - An inward curve crowds nearby rows or columns. Keep its bulge below a quarter of the
//!   distance to the opposite edge. If an adjacent edge also curves inwards, keep it below
//!   a fifth.
//! - Check where edges meet, especially at sharp corners. From each corner, a curved edge
//!   starts in the direction of the vector to its other end plus four times its bulge. It
//!   must stay on its own side of the adjoining edge, which may also curve.
//!
//! Allow for extra stretch near a single point supporting the sheet. A link there can gain
//! roughly a fifth to a half of `points * acceleration * dt * dt` in length, regardless of
//! its rest length. Here `points` is the total point count, `acceleration` is the
//! acceleration of a free point under wind and gravity, and `dt` is the step length in
//! seconds.
//!
//! For 506 points, 1200 steps per second and an acceleration of 120, the extra length is
//! about 8 to 21 mm. Shorter links can stretch to several times their rest length. Even a
//! link of zero length does not make the sheet unstable.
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
//! Strong wind can stretch a sheet further than gravity alone. Increasing the spacing
//! between points reduces the percentage of extra stretch in proportion. At a spacing of 1
//! instead of 0.1, expect a tenth of the values above.
//!
//! The sails below range from 5 to 24 m wide. Each has 23 by 22 points, a stretch
//! compliance of 1e-6 and a mass per unit area of 0.8. A steady push of 12 times gravity
//! fills each sail.
//!
//! At 600 steps per second, half the links between neighbours along rows and columns
//! stretch by less than 1%. For each sail, 99% of those links stretch by less than the value
//! shown below. Each range runs from the largest sail to the smallest.
//!
//! | Sail | 600 steps per second | 1200 steps per second |
//! |---|---|---|
//! | Square, held along the top and at both lower corners | 3% to 7% | 1.3% to 3% |
//! | Triangular, held along one edge and at the opposite corner | 6% to 15% | 2.5% to 6% |
//!
//! A few links near a corner that supports part of the sail on its own stretch two to four
//! times as much as the table shows. Expect more stretch if you hold the sail tight and
//! flat or make the diagonal links softer.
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
//! If you return early or skip collective calls when `cloth_ok` is false, supply the cut
//! and both grid dimensions from constants, a uniform buffer or a read-only storage buffer.
//! If any input comes from a `read_write` buffer, browsers reject the shader. They cannot
//! verify that every invocation takes the same branch.
//!
//! The other functions are ordinary calls. They ignore points past the end of the sheet.
//!
//! ### Memory
//!
//! Set `SCRATCH_SIZE` when you create the pipeline. The default of 4 words per invocation
//! is often too small. Reserve 6 words of `workgroup::scratch` per point and 1 more word
//! per group of 32 points, rounding up for a partial group. The cut needs no scratch
//! memory.
//!
//! WebGPU guarantees 16 KB of workgroup memory. That leaves room for 677 points if nothing
//! else uses it. If the sheet does not fit, `cloth_ok` returns false. Call
//! `workgroup::scratch::scratch_report_exhaustion` to report how many more words you need.
//!
//! These functions require support for the WGSL language feature
//! `unrestricted_pointer_parameters`.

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

/// The pattern of the cloth laid flat and unstretched. Start with `cloth_rectangle` or
/// `cloth_cut`, then set a bulge for each edge you want to curve.
///
/// Use any 2D coordinate system with the same length unit as your scene. The grid divides
/// each straight edge into equal intervals before applying the curves.
///
/// A bulge is a vector from the midpoint of the straight edge to the midpoint of the curved
/// edge. Zero keeps the edge straight. The curve is a parabola through the two corners and
/// the shifted midpoint. Its effect fades across the grid. Halfway to the opposite edge,
/// only an eighth of the shift remains.
public struct ClothCut {
    /// First point of the first row, where the first column begins.
    first_row_start: vec2f,
    /// Last point of the first row, where the last column begins.
    first_row_end: vec2f,
    /// First point of the last row, where the first column ends.
    last_row_start: vec2f,
    /// Last point of the last row, where the last column ends.
    last_row_end: vec2f,
    /// Offset to apply at the midpoint of the first row. Zero keeps it straight.
    first_row_bulge: vec2f,
    /// Offset to apply at the midpoint of the last row. Zero keeps it straight.
    last_row_bulge: vec2f,
    /// Offset to apply at the midpoint of the first column. Zero keeps it straight.
    first_column_bulge: vec2f,
    /// Offset to apply at the midpoint of the last column. Zero keeps it straight.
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
    /// Flat pattern that determines link rest lengths and the area each point represents.
    cut: ClothCut,
}

/// The cloth's mass per unit area and how easily it stretches, shears and bends. Higher
/// compliance lets a link change length more under the same force. Zero makes the link
/// rigid.
public struct ClothMaterial {
    /// Mass per square unit of cloth, for example kg/m² if lengths are in metres. Choose a
    /// positive value that gives every point a mass between 2^-60 and 2^60.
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

/// Returns a rectangle with its first point at the origin. Pass the width along a row in
/// `size.x` and the height along a column in `size.y`. Both must be positive.
///
/// For at least two rows and two columns with points `spacing` apart, use
/// `vec2f(f32(columns - 1u), f32(rows - 1u)) * spacing`. A strip still needs a width to
/// determine its mass. Pass the strip's width in `size.y` for a single row or `size.x` for
/// a single column.
@must_use
public fn cloth_rectangle(size: vec2f) -> ClothCut {
    return cloth_cut(vec2f(0.0), vec2f(size.x, 0.0), vec2f(0.0, size.y), size);
}

/// Returns a flat pattern with straight edges. Pass the two ends of the first row, then the
/// two ends of the last row. Give each pair in order from the first column to the last.
///
/// The corners must enclose a positive area, even for a single row or column. Trace the
/// outline to check that it never crosses itself. At each corner, keep turning the same way
/// or continue straight ahead. The module introduction shows how to make a triangle.
///
/// Avoid very narrow angles. If a cell's area falls below about 1e-4 times the product of
/// two adjacent side lengths, rounding can reduce a point's mass to zero.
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

/// Reserves scratch memory for a grid of `columns` by `rows` points with the flat pattern
/// `cut`. This is a collective call. Every invocation must pass the same dimensions and
/// cut.
///
/// Each dimension must be from 1 to 4096 inclusive. An invalid dimension makes `cloth_ok`
/// return false without reporting a memory shortage. Check `cloth_ok` before using the
/// results and always call `cloth_end`, even if creation failed.
@must_use
public fn cloth_begin(columns: u32, rows: u32, cut: ClothCut, ctx: WorkgroupContext) -> Cloth {
    // Request zero words for invalid dimensions so failure leaves the shortage count
    // unchanged.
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

/// Returns the point's 2D position on the unstretched sheet in the coordinates of its
/// `ClothCut`. Use it to set the initial positions or map a texture onto the cloth.
///
/// A single row follows the cut's first row edge. A single column follows its first column
/// edge. Points past the end of the sheet return zero.
@must_use
public fn cloth_flat_position(cloth: Cloth, point: u32) -> vec2f {
    if point >= cloth_count(cloth) {
        return vec2f(0.0);
    }
    let cut = cloth.cut;
    let at = vec2f(vec2u(point % cloth.size.x, point / cloth.size.x)) * grid_step(cloth);
    return bilinear_patch_point_vec2f(straight_patch(cut), at) + bulge_at(cut, at);
}

/// Returns the mass the solver uses for this point, or zero for a point past the end of the
/// sheet. Divide the force on a point by its mass to get its acceleration.
///
/// Multiply the average area of the flat grid cells touching the point by
/// `material.mass_per_area` to get its mass. Near curved edges the area is approximate. On
/// a grid of 23 by 22 points, the error is within about 0.5% for a bulge of a tenth of the
/// sheet and 2% for a bulge of a quarter.
///
/// Edge points get a full cell's share of mass, as if the cloth had a hem. With at least
/// two rows and two columns, the total mass exceeds that of the flat sheet by a factor of
/// about `columns / (columns - 1) * rows / (rows - 1)`.
///
/// For a single row, each point represents the full height of the cut. For a single column,
/// each represents the full width.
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
/// On a triangular sheet, the last row and last column meet along the same edge at the
/// fourth grid corner. The normal there can be zero or point the wrong way. Its two
/// neighbours along the edge also have unreliable normals. For a more reliable direction,
/// use the normal one row and one column in from that corner.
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

// Links with the same direction and span in the grid.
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

// Solve the links in two passes so that no two invocations update the same point at once.
// Alternate groups of `reach` consecutive starting points between passes. A barrier after
// each pass makes the updated positions available to the next pass.
fn relax_links(cloth: Cloth, links: LinkSet, density: f32, dt: f32, ctx: WorkgroupContext) {
    // Count points along each row or column. Diagonal links span two adjacent rows,
    // so there is one fewer line of starting points.
    let along = select(cloth.size.x, cloth.size.y, links.down);
    let across = select(cloth.size.y, cloth.size.x, links.down);
    let lines = max(across, 1u) - min(links.slope, 1u);
    let period = 2u * links.reach;

    // On a uniform grid, every link in this set has the same rest length and every point
    // has the same mass.
    let even = evenly_spaced(cloth.cut);
    let near_end = vec2u(0u, select(0u, 1u, links.slope == 2u));
    let far_end = vec2u(links.reach, select(0u, 1u, links.slope == 1u));
    let even_length = flat_distance(cloth, select(near_end, near_end.yx, links.down), select(far_end, far_end.yx, links.down));
    let even_inverse_mass = 1.0 / (density * cell_area(cloth, vec2u(0u)));

    for (var half = 0u; half < 2u; half++) {
        // Divide this pass's links among invocations, counting from the first link on each
        // line.
        let first = half * links.reach;
        let room = max(along, first + links.reach) - first - links.reach;
        let per_line = room / period * links.reach + min(room % period, links.reach);
        for (var link = ctx.index; link < per_line * lines; link += WORKGROUP_SIZE) {
            let step = link % per_line;
            let line = link / per_line;
            let start = first + step / links.reach * period + step % links.reach;

            // Swap the coordinates for vertical links so the same indexing works in both
            // directions.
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

// Move the points at `a` and `b` towards their rest separation. A pinned endpoint has zero
// inverse mass, so it stays in place.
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

// The coordinates in `at` run from 0 to 1 across and down the grid. At each `at.x`, blend
// the first and last rows according to `at.y`, then add the shift from the curved edges.

// Returns the change in `at` per column and per row. A dimension with one point uses a step
// of 1 for area calculations. Its only point has index 0, so its coordinate stays at 0.
fn grid_step(cloth: Cloth) -> vec2f {
    return 1.0 / vec2f(max(cloth.size, vec2u(2u)) - 1u);
}

// Returns true if any edge has a nonzero bulge.
fn curved(cut: ClothCut) -> bool {
    return any(vec4f(cut.first_row_bulge, cut.last_row_bulge) != vec4f(0.0))
        || any(vec4f(cut.first_column_bulge, cut.last_column_bulge) != vec4f(0.0));
}

// Checks whether all cells have the same shape and size. Compare both pairs of opposite
// edges because rounding can hide a difference in one pair.
fn evenly_spaced(cut: ClothCut) -> bool {
    return all(cut.first_row_end - cut.first_row_start == cut.last_row_end - cut.last_row_start)
        && all(cut.last_row_start - cut.first_row_start == cut.last_row_end - cut.first_row_end)
        && !curved(cut);
}

// Returns the patch formed by joining the four corners with straight edges.
fn straight_patch(cut: ClothCut) -> BilinearPatch_vec2f {
    return BilinearPatch_vec2f(cut.first_row_start, cut.first_row_end, cut.last_row_start, cut.last_row_end);
}

// Returns the combined shift at `at` from all four edges. Each bulge peaks at the edge's
// midpoint and fades with the cube of the remaining fraction of the grid.
fn bulge_at(cut: ClothCut, at: vec2f) -> vec2f {
    let near = (1.0 - at) * (1.0 - at) * (1.0 - at);
    let far = at * at * at;
    let arch = 4.0 * at * (1.0 - at);
    return arch.x * (near.y * cut.first_row_bulge + far.y * cut.last_row_bulge)
        + arch.y * (near.x * cut.first_column_bulge + far.x * cut.last_column_bulge);
}

// Returns the rest length of the link between grid points `a` and `b`.
fn flat_distance(cloth: Cloth, a: vec2u, b: vec2u) -> f32 {
    // Subtracting nearby positions can lose precision. For the straight patch, the slope
    // along the line from `a` to `b` varies linearly, so its midpoint value gives the exact
    // average slope. Add the difference in edge offsets separately.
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

// Returns the mean area of the flat cells touching `place`. For curved edges this is an
// estimate.
fn cell_area(cloth: Cloth, place: vec2u) -> f32 {
    // Sample both slopes at the centre of the surrounding cells. This is the point itself
    // in the interior. At a boundary, move half a cell inwards from each edge that meets
    // the point.
    let cut = cloth.cut;
    let step = grid_step(cloth);
    let at = clamp(vec2f(place) * step, 0.5 * step, 1.0 - 0.5 * step);
    var slope_x = bilinear_patch_derivative_u_vec2f(straight_patch(cut), at);
    var slope_y = bilinear_patch_derivative_v_vec2f(straight_patch(cut), at);

    // Include the change in each edge's offset along both grid directions.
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
