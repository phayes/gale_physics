//! Simulate a rope, cable or long strand with one workgroup per rope.
//!
//! Each point belongs to one invocation. The workgroup shares positions through
//! scratch memory so each invocation can read its neighbours' updated positions.
//!
//! ```wesl
//! import gale_physics::effects::rope::{
//!     RopeMaterial, rope_begin, rope_end, rope_load, rope_ok, rope_relax_xpbd, rope_share_masses, rope_store
//! };
//! import workgroup::context::WorkgroupContext;
//!
//! // Advance one point per invocation by one step under gravity. The first point is fixed.
//! fn step_rope(position: vec3f, velocity: vec3f, count: u32, dt: f32, ctx: WorkgroupContext) -> vec3f {
//!     let material = RopeMaterial(0.1, 0.00001, 0.001);
//!     let inverse_mass = select(100.0, 0.0, ctx.index == 0u);
//!     let end_velocity = velocity + vec3f(0.0, -9.8, 0.0) * dt;
//!     let predicted = select(position + end_velocity * dt, position, ctx.index == 0u);
//!
//!     let rope = rope_begin(count, ctx);
//!     let masses = rope_share_masses(rope, inverse_mass, ctx);
//!     rope_store(rope, ctx.index, predicted);
//!     rope_relax_xpbd(rope, masses, material, dt, ctx);
//!     let solved = select(position, rope_load(rope, ctx.index), rope_ok(rope) && ctx.index < count);
//!     rope_end(rope, ctx);
//!     return solved;
//! }
//! ```
//!
//! To take several steps in one dispatch, call `rope_begin`, `rope_share_masses` and
//! `rope_end` once and repeat only the storing, solving and loading. Read your buffers
//! before the first step, keep each point's position and velocity in variables, and write
//! them after the last. See `gale_physics::solvers::xpbd` for working out the new velocity
//! and for compliance.
//!
//! ### Keep positions near the origin
//!
//! Measure positions from a point near the rope, such as its fixed end. At large
//! coordinates, rounding can erase an entire step's motion. With gravity of 9.8, a
//! resting rope never starts to fall above about 128 at 1200 steps per second, or 512
//! at 600 steps per second. Stay well below these limits. At 100 the motion is
//! already off by several percent.
//!
//! ### Step length
//!
//! Each solve carries tension only partway along the rope. A hanging rope therefore
//! stretches more than its material settings predict. More points increase this extra
//! stretch. Halving the step reduces it to about a quarter.
//!
//! The table estimates the extra stretch for rigid links, equal masses, free bending,
//! points 0.1 apart and gravity of 9.8. High bending stiffness can add up to half as
//! much again.
//!
//! | Points | 600 steps per second | 1200 steps per second |
//! |---|---|---|
//! | 16 | 0.2% | 0.05% |
//! | 32 | 0.4% | 0.1% |
//! | 64 | 0.85% | 0.2% |
//!
//! ### Make a swinging rope settle
//!
//! Set `drag_rate` in `gale_physics::dynamics::particle::particle_step_3d`
//! to control how quickly the swing fades. In still air, light drag shrinks the swing to
//! about a third of its size every `2 / drag_rate` seconds. At 0.5 per second, that takes
//! 4 seconds.
//!
//! For the quickest return, try a rate of about `12 / period`, where `period` is the time
//! in seconds for one full swing back and forth without drag. Above that rate, the rope
//! returns without swinging and takes longer as you increase the drag.
//!
//! More drag also makes the rope lean farther in a steady crosswind. The tangent of its
//! angle from vertical is `drag_rate * wind_speed / gravity`.
//!
//! Check the swing at your chosen time step. The solver also removes some
//! energy, so the swing fades faster, especially with long steps and very light drag.
//!
//! ### Rules for calling
//!
//! `rope_begin`, `rope_share_masses`, `rope_relax_xpbd` and `rope_end` are collective. Every
//! invocation in the workgroup must call them in the same order, including invocations
//! without a point. All arguments must be the same, apart from the masses and each
//! invocation's own `ctx`. Calls must not depend on a condition that differs between
//! invocations.
//!
//! `rope_load` and `rope_store` are ordinary calls. They ignore points past the end of the
//! rope.
//!
//! ### Memory
//!
//! A rope needs 3 words of `workgroup::scratch` per point, for its position. The default
//! scratch size of 4 words per invocation is enough for a point for every invocation. If
//! your shader uses scratch for nothing else, lower the size to 3 words per invocation. If
//! the rope does not fit, `rope_ok` is false and
//! `workgroup::scratch::scratch_report_exhaustion` reports how many words are missing.
//!
//! These functions need the WGSL language feature `unrestricted_pointer_parameters`.

import gale_physics::constraints::bend::{PointTriple_3d, bend_xpbd_3d};
import gale_physics::constraints::distance::{PointPair_3d, distance_xpbd_3d};
import workgroup::arena::Allocation;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{scratch, scratch_acquire, scratch_release};

const words_per_point = 3u;

/// A rope held in scratch memory. Create it with `rope_begin`.
public struct Rope {
    /// The scratch memory that holds the points. Its length is zero if the rope could not
    /// be created.
    allocation: Allocation,
}

/// Inverse masses for one invocation's links and bends. Each invocation must use its
/// own result from `rope_share_masses`.
public struct RopeMasses {
    /// Inverse masses of this invocation's point and of the next two. Zero for points past
    /// the end of the rope.
    inverse: vec3f,
}

/// How a rope resists stretching and bending.
public struct RopeMaterial {
    /// Distance between neighbouring points at rest. Must be nonnegative.
    spacing: f32,
    /// Change in link length per unit of force. Zero makes the link rigid.
    stretch_compliance: f32,
    /// Inverse bending stiffness. See `gale_physics::constraints::bend` for how to choose
    /// it. Zero makes the rope as straight as one solve per step allows.
    bend_compliance: f32,
}

/// Reserves scratch memory for a rope of `count` points. Collective.
///
/// Every invocation must pass the same `count`, from 1 to `WORKGROUP_SIZE`. Counts
/// outside this range fail without reporting a memory shortage. Check `rope_ok`
/// before using results.
///
/// Scratch memory starts with unknown contents. Store every point before the first
/// solve. Always call `rope_end` when finished, even if `rope_ok` is false.
@must_use
public fn rope_begin(count: u32, ctx: WorkgroupContext) -> Rope {
    // A request for zero words fails without counting as a shortage.
    let words = select(0u, count * words_per_point, count <= WORKGROUP_SIZE);
    return Rope(scratch_acquire(words, ctx));
}

/// Returns whether the rope was created. All invocations receive the same answer, so it can
/// guard a branch that contains barriers. If it is false, the other functions do nothing
/// and `rope_load` returns zero.
@must_use
public fn rope_ok(rope: Rope) -> bool {
    return point_count(rope) > 0u;
}

/// Returns the inverse masses of this invocation's point and the next two points for
/// `rope_relax_xpbd`. Call this collective once after `rope_begin` and again only
/// when a mass changes. It overwrites positions, so store every point after each
/// call.
///
/// Pass one divided by the mass of this invocation's point as `inverse_mass`. Zero
/// pins the point exactly where you store it. Invocations without a point ignore this
/// argument.
@must_use
public fn rope_share_masses(rope: Rope, inverse_mass: f32, ctx: WorkgroupContext) -> RopeMasses {
    // Borrow the first word of each point's position for its inverse mass.
    let count = point_count(rope);
    workgroupBarrier();
    if ctx.index < count {
        scratch[rope.allocation.first + ctx.index * words_per_point] = bitcast<u32>(inverse_mass);
    }
    workgroupBarrier();

    var inverse = vec3f(0.0);
    for (var i = 0u; i < 3u; i++) {
        if ctx.index + i < count {
            inverse[i] = bitcast<f32>(scratch[rope.allocation.first + (ctx.index + i) * words_per_point]);
        }
    }
    workgroupBarrier();
    return RopeMasses(inverse);
}

/// Returns the position of a point, or zero for a point past the end of the rope.
///
/// After a solve, any invocation may read any point. When reading another
/// invocation's point, call `workgroupBarrier()` after the last store if no solve has
/// run since then. Always call `workgroupBarrier()` after such reads before any
/// invocation stores again.
@must_use
public fn rope_load(rope: Rope, point: u32) -> vec3f {
    if point >= point_count(rope) {
        return vec3f(0.0);
    }
    return load_position(rope, point);
}

/// Sets the position of a point. Points past the end of the rope are ignored. Only one
/// invocation may store a given point between two solves.
///
/// To drag the rope along, store a pinned point at its new position.
public fn rope_store(rope: Rope, point: u32, position: vec3f) {
    if point < point_count(rope) {
        store_position(rope, point, position);
    }
}

/// Adjusts positions to bring the rope back towards its resting length and straighten
/// bends. Call this collective once per step after storing every predicted position.
///
/// `masses` is this invocation's result of `rope_share_masses`. `material` and `dt` must be
/// the same in every invocation. `dt` is the length of the step in seconds and must be
/// positive. The limits in `gale_physics::solvers::xpbd` apply. Neighbouring points closer
/// than about 4.4e-16 have no direction to be pushed apart in, so their link does nothing.
///
/// Waits for all invocations before and after solving, so points stored before the call
/// are seen and every point can be read afterwards.
public fn rope_relax_xpbd(
    rope: Rope,
    masses: RopeMasses,
    material: RopeMaterial,
    dt: f32,
    ctx: WorkgroupContext,
) {
    let count = point_count(rope);
    workgroupBarrier();

    // Solve alternate links together so no two invocations write the same point.
    for (var color = 0u; color < 2u; color++) {
        if ctx.index % 2u == color && ctx.index + 1u < count {
            relax_link(rope, masses, material, dt, ctx.index);
        }
        workgroupBarrier();
    }

    // Each bend spans three points, so every third bend can be solved together.
    for (var color = 0u; color < 3u; color++) {
        if ctx.index % 3u == color && ctx.index + 2u < count {
            relax_bend(rope, masses, material, dt, ctx.index);
        }
        workgroupBarrier();
    }
}

/// Releases the rope's scratch memory. Collective. Call it once for every `rope_begin`,
/// also when `rope_ok` is false.
///
/// First release everything acquired from the stack end of `workgroup::scratch` after
/// this rope, including newer ropes. Otherwise the rope's memory stays reserved.
public fn rope_end(rope: Rope, ctx: WorkgroupContext) {
    // Releasing a failed allocation has no effect.
    _ = scratch_release(rope.allocation, ctx);
}

// Returns the point count, or zero if allocation failed. Chrome recognises the count
// as uniform across the workgroup because the allocation is uniform.
fn point_count(rope: Rope) -> u32 {
    return rope.allocation.length / words_per_point;
}

// Solves the link from `first`, this invocation's point, to the next one.
fn relax_link(rope: Rope, masses: RopeMasses, material: RopeMaterial, dt: f32, first: u32) {
    let solved = distance_xpbd_3d(
        PointPair_3d(load_position(rope, first), load_position(rope, first + 1u)),
        masses.inverse.xy,
        material.spacing,
        material.stretch_compliance,
        dt,
    );
    store_position(rope, first, solved.a);
    store_position(rope, first + 1u, solved.b);
}

// Solves the bend of the three points starting at `first`, this invocation's point.
fn relax_bend(rope: Rope, masses: RopeMasses, material: RopeMaterial, dt: f32, first: u32) {
    let points = PointTriple_3d(
        load_position(rope, first),
        load_position(rope, first + 1u),
        load_position(rope, first + 2u),
    );
    let solved = bend_xpbd_3d(points, masses.inverse, material.bend_compliance, dt);
    store_position(rope, first, solved.a);
    store_position(rope, first + 1u, solved.b);
    store_position(rope, first + 2u, solved.c);
}

// Returns the position of an existing point.
fn load_position(rope: Rope, point: u32) -> vec3f {
    let first = rope.allocation.first + point * words_per_point;
    return bitcast<vec3f>(vec3u(scratch[first], scratch[first + 1u], scratch[first + 2u]));
}

// Replaces the position of an existing point.
fn store_position(rope: Rope, point: u32, position: vec3f) {
    let first = rope.allocation.first + point * words_per_point;
    let words = bitcast<vec3u>(position);
    scratch[first] = words.x;
    scratch[first + 1u] = words.y;
    scratch[first + 2u] = words.z;
}
