//! Make a rope, hair or stem resist bending.
//!
//! The constraint acts on three neighbouring points of a strand that is straight at rest
//! and has its points evenly spaced. It pulls the middle point towards the midpoint of
//! its neighbours, and the neighbours the other way.
//!
//! ```wesl
//! import gale_physics::constraints::bend::{PointTriple_3d, bend_xpbd_3d};
//!
//! // Straighten three points of equal mass, 0.01 kg each (inverse mass 100).
//! fn straighten(points: PointTriple_3d, dt: f32) -> PointTriple_3d {
//!     return bend_xpbd_3d(points, vec3f(100.0), 0.001, dt);
//! }
//! ```
//!
//! ### Choose the compliance
//!
//! The same material needs a different compliance when its points are closer together.
//! For a strand of bending stiffness `B`, in units of force times length squared, with
//! points `spacing` apart, use `spacing * spacing * spacing / B`. The strand then bends
//! about the same however many points it has.
//!
//! See `gale_physics::solvers::xpbd` for how constraints fit into a time step. Triples
//! that share a point must be solved one after the other, not at the same time.

import gale_physics::solvers::xpbd::xpbd_multiplier_change_vec3f;
import nibe_gpu::math::vector::length_squared_vec3f;

/// The positions of three neighbouring points along a strand.
public struct PointTriple_3d {
    /// Position of the first point.
    a: vec3f,
    /// Position of the middle point.
    b: vec3f,
    /// Position of the last point.
    c: vec3f,
}

/// Returns how far the strand is from straight, as the vector `a - 2 b + c`. It is zero
/// when `b` is halfway between its neighbours, and otherwise points from `b` towards
/// their midpoint with twice that distance.
@must_use
public fn bend_error_3d(points: PointTriple_3d) -> vec3f {
    // Subtract neighbours first to keep precision far from the origin.
    return (points.a - points.b) + (points.c - points.b);
}

/// Returns the energy stored in the bend: the squared length of `bend_error_3d` divided
/// by `2 * compliance`.
///
/// Use it to check or compare solvers. `compliance` is the inverse stiffness, in length
/// per unit of force, and must be positive. The energy itself must stay below 2^127.
@must_use
public fn bend_energy_3d(points: PointTriple_3d, compliance: f32) -> f32 {
    return length_squared_vec3f(bend_error_3d(points)) / (2.0 * compliance);
}

/// Returns the positions after moving the three points towards a straight line. Solve
/// each triple once per step.
///
/// - `inverse_masses` holds one divided by the mass of `a`, `b` and `c`, in that order.
///   Zero pins a point, which then keeps its exact position.
/// - `compliance` is the inverse stiffness, in length per unit of force. Zero puts `b`
///   exactly halfway between its neighbours. See the module introduction for how to
///   choose it.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// The points keep their centre of mass and do not start to spin, unless one is pinned.
/// If all are pinned, the result is `points`. The limits in
/// `gale_physics::solvers::xpbd` apply.
@must_use
public fn bend_xpbd_3d(
    points: PointTriple_3d,
    inverse_masses: vec3f,
    compliance: f32,
    dt: f32,
) -> PointTriple_3d {
    // The error changes by 1, -2 and 1 times the movement of each point.
    let weight_sum = dot(inverse_masses, vec3f(1.0, 4.0, 1.0));
    let change = xpbd_multiplier_change_vec3f(bend_error_3d(points), weight_sum, compliance, vec3f(0.0), dt);
    return PointTriple_3d(
        points.a + change * inverse_masses.x,
        points.b - change * (2.0 * inverse_masses.y),
        points.c + change * inverse_masses.z,
    );
}
