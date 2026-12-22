//! Simulate a flag, curtain or other sheet of cloth with one workgroup per sheet.
//!
//! Model the sheet as a grid of points. Links between neighbours resist stretching.
//! Diagonal links resist shear, which would skew a rectangle into a parallelogram.
//! Links that skip a point resist bending.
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
//! 1. Call `cloth_begin`. Read your buffers, and pass every point to `cloth_store`. Then
//!    call `cloth_share_pins`.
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
//! Strong wind pulls harder than gravity, and stretches the sheet further.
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
//! The other functions are ordinary calls. They ignore points past the end of the sheet.
//!
//! ### Memory
//!
//! A sheet needs 6 words of `workgroup::scratch` per point, plus one word for every 32
//! points or part of them. Set the scratch size when you create the pipeline, because the
//! default of 4 words per invocation is often too small. WebGPU guarantees 16 KB of
//! workgroup memory, which is enough for 677 points if nothing else uses it. If the sheet
//! does not fit, `cloth_ok` is false and `workgroup::scratch::scratch_report_exhaustion`
//! reports how many words are missing.
//!
//! These functions need the WGSL language feature `unrestricted_pointer_parameters`.

import gale_physics::constraints::distance::{PointPair_3d, distance_xpbd_3d};
import gale_physics::dynamics::particle::ParticleState_3d;
import nibe_gpu::collections::bitset::{bitset_mask, bitset_test, bitset_word_count, bitset_word_index};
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
}

/// How the sheet responds to stretching, shearing and bending. Higher compliance lets
/// a link change length more easily. Zero makes it rigid.
public struct ClothMaterial {
    /// Spacing at rest between columns (`x`) and between rows (`y`). Both must be
    /// positive.
    spacing: vec2f,
    /// One divided by the mass of each point. Must be positive. Pinned points ignore it.
    inverse_mass: f32,
    /// Length that a link along a row or column gives per unit of force.
    stretch_compliance: f32,
    /// Length that a diagonal link gives per unit of force. Larger values let the cloth
    /// drape more easily.
    shear_compliance: f32,
    /// Change in length per unit of force for a link spanning two grid spacings.
    /// Larger values let the sheet fold more easily.
    bend_compliance: f32,
}

/// Reserves scratch memory for a sheet of `columns` by `rows` points. Collective.
///
/// Every invocation must pass the same `columns` and `rows`, each from 1 to 4096.
/// Values outside this range fail without reporting a memory shortage. Check
/// `cloth_ok` before using results. Always call `cloth_end` when finished, even if
/// `cloth_ok` is false.
@must_use
public fn cloth_begin(columns: u32, rows: u32, ctx: WorkgroupContext) -> Cloth {
    // A request for zero words fails without counting as a shortage.
    let valid = columns >= 1u && columns <= max_side && rows >= 1u && rows <= max_side;
    let count = select(0u, columns * rows, valid);
    let allocation = scratch_acquire(6u * count + bitset_word_count(count), ctx);
    return Cloth(allocation, select(vec2u(0u), vec2u(columns, rows), allocation.length > 0u), 0u);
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
    let spacing = material.spacing;
    let diagonal = length(spacing);
    workgroupBarrier();
    relax_links(cloth, LinkSet(false, 1u, 0u, spacing.x, material.stretch_compliance), material.inverse_mass, dt, ctx);
    relax_links(cloth, LinkSet(true, 1u, 0u, spacing.y, material.stretch_compliance), material.inverse_mass, dt, ctx);
    relax_links(cloth, LinkSet(false, 1u, 1u, diagonal, material.shear_compliance), material.inverse_mass, dt, ctx);
    relax_links(cloth, LinkSet(false, 1u, 2u, diagonal, material.shear_compliance), material.inverse_mass, dt, ctx);
    relax_links(cloth, LinkSet(false, 2u, 0u, 2.0 * spacing.x, material.bend_compliance), material.inverse_mass, dt, ctx);
    relax_links(cloth, LinkSet(true, 2u, 0u, 2.0 * spacing.y, material.bend_compliance), material.inverse_mass, dt, ctx);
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
    return Cloth(cloth.allocation, cloth.size, 1u - cloth.front);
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

// All links of the same direction and rest length.
struct LinkSet {
    // Whether the links lead from row to row instead of from column to column.
    down: bool,
    // How many columns or rows each link spans, 1 or 2.
    reach: u32,
    // 0 for straight links. For diagonal ones, 1 if the row grows with the column and 2 if
    // it shrinks.
    slope: u32,
    rest_length: f32,
    compliance: f32,
}

// Solve the links in two passes with a barrier after each. Assign groups of `reach`
// consecutive starting points to alternate passes so no two links in a pass share a
// point.
fn relax_links(cloth: Cloth, links: LinkSet, inverse_mass: f32, dt: f32, ctx: WorkgroupContext) {
    // Measure the sheet along the links and across them.
    let along = select(cloth.size.x, cloth.size.y, links.down);
    let across = select(cloth.size.y, cloth.size.x, links.down);
    let lines = max(across, 1u) - min(links.slope, 1u);
    let period = 2u * links.reach;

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

            let a = vec2u(start, line + select(0u, 1u, links.slope == 2u));
            let b = vec2u(start + links.reach, line + select(0u, 1u, links.slope == 1u));
            relax_link(cloth, select(a, a.yx, links.down), select(b, b.yx, links.down), links, inverse_mass, dt);
        }
        workgroupBarrier();
    }
}

// Adjust the two endpoints of a link at grid coordinates `a` and `b`.
fn relax_link(cloth: Cloth, a: vec2u, b: vec2u, links: LinkSet, inverse_mass: f32, dt: f32) {
    let first = a.x + a.y * cloth.size.x;
    let second = b.x + b.y * cloth.size.x;
    let pinned = vec2(cloth_pinned(cloth, first), cloth_pinned(cloth, second));
    let solved = distance_xpbd_3d(
        PointPair_3d(load_vector(other_start(cloth, first)), load_vector(other_start(cloth, second))),
        select(vec2f(inverse_mass), vec2f(0.0), pinned),
        links.rest_length,
        links.compliance,
        dt,
    );
    store_words(other_start(cloth, first), bitcast<vec3u>(solved.a));
    store_words(other_start(cloth, second), bitcast<vec3u>(solved.b));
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
