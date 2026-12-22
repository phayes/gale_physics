//! Simulate a rope, cable or long strand, with one workgroup working on one rope.
//!
//! Each invocation looks after one point. The points live in the workgroup's scratch
//! memory while the solver runs, so neighbours can see each other's changes without
//! going through a storage buffer.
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
//! Store positions relative to a point near the rope, such as its fixed end. The distance
//! that a point moves in one short step is tiny, and is lost when its coordinates are
//! large. With gravity of 9.8, a resting rope never starts to fall at coordinates above
//! about 128 with 1200 steps per second, or 512 with 600. Stay well below that: at 100 the
//! motion is already several percent off.
//!
//! ### Step length
//!
//! Each solve passes tension along only part of the rope, so a hanging rope stretches a
//! little more than its material says. The extra stretch grows with the number of points,
//! and falls to about a quarter when the step halves. For a rope with rigid links and
//! equal masses that bends freely, with points 0.1 apart and gravity of 9.8, it is about
//! as follows. High bending stiffness adds up to half as much again.
//!
//! | Points | 600 steps per second | 1200 steps per second |
//! |---|---|---|
//! | 16 | 0.2% | 0.05% |
//! | 32 | 0.4% | 0.1% |
//! | 64 | 0.85% | 0.2% |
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

/// The masses that one invocation needs for its share of the solve. Create it with
/// `rope_share_masses`. It differs between invocations.
public struct RopeMasses {
    /// Inverse masses of this invocation's point and of the next two. Zero for points past
    /// the end of the rope.
    inverse: vec3f,
}

/// How a rope resists stretching and bending.
public struct RopeMaterial {
    /// Distance between neighbouring points at rest. Must be nonnegative.
    spacing: f32,
    /// Length that each link gives per unit of force. Zero makes it rigid.
    stretch_compliance: f32,
    /// Inverse bending stiffness. See `gale_physics::constraints::bend` for how to choose
    /// it. Zero makes the rope as straight as one solve per step allows.
    bend_compliance: f32,
}

/// Reserves scratch memory for a rope of `count` points. Collective.
///
/// `count` must be from 1 to `WORKGROUP_SIZE` and the same in every invocation. Any other
/// count fails without being reported as missing memory. Check `rope_ok` before using
/// results. Store every point before the first solve, because the memory starts with
/// unknown contents. Call `rope_end` when finished, also when `rope_ok` is false.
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

/// Tells each invocation the masses of the points after its own, and returns what
/// `rope_relax_xpbd` needs. Collective. Call it once after `rope_begin`, and again only when
/// a mass changes. It overwrites the positions, so store every point afterwards.
///
/// `inverse_mass` is one divided by the mass of this invocation's point. With zero, the
/// point is pinned: solving leaves it exactly where it was stored. It is ignored in
/// invocations without a point.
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
/// An invocation may read any point after a solve. Reading a point that belongs
/// to another invocation needs a `workgroupBarrier()` in two places: after the last store
/// if no solve came between, and before any invocation stores again.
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

/// Moves the points to restore the rope's length and straightness. Collective. Call it
/// once per step, after every point's predicted position is stored.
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

    // Links two apart share no points, so each half can be solved at the same time.
    for (var color = 0u; color < 2u; color++) {
        if ctx.index % 2u == color && ctx.index + 1u < count {
            relax_link(rope, masses, material, dt, ctx.index);
        }
        workgroupBarrier();
    }

    // A bend covers three points, so bends three apart share none.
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
/// Release everything acquired from the stack end of `workgroup::scratch` after this rope
/// first, including newer ropes. Otherwise the rope's memory stays reserved.
public fn rope_end(rope: Rope, ctx: WorkgroupContext) {
    // Releasing a failed allocation has no effect.
    _ = scratch_release(rope.allocation, ctx);
}

// Returns the number of points, or zero if the rope could not be created. Chrome accepts
// the result as the same in every invocation because the allocation is.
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
