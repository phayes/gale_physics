//! Tie rigid bodies together with a rope that pulls when stretched and never pushes.
//!
//! A tether limits the total distance along a path between two ends. You can route it through up
//! to three pulleys, each represented by a point on a body. The rope slides freely over them, so
//! every section has the same tension. When the path is shorter than the rope, the rope goes
//! slack and exerts no force.
//!
//! The rope has no weight and cannot sag. For a rope that swings and drapes, use
//! `gale_physics::effects::rope`.
//!
//! ```wesl
//! import gale_physics::constraints::tether::{TetherPath_3d, tether_pull_3d, tether_tension_xpbd};
//! import gale_physics::dynamics::rigid_body::{
//!     RigidBody_3d, RigidState_3d, rigid_force_at_3d, rigid_inverse_mass_at_3d, rigid_shift_3d
//! };
//! import nibe_gpu::transforms::quaternion::quat_rotate;
//!
//! // Hold a crate with a 5 m rope from its ring to a fixed hook. The rope gives 1 mm per
//! // 1000 N. Call this after `rigid_step_3d` has moved the crate.
//! fn hang(load: RigidState_3d, body: RigidBody_3d, ring: vec3f, hook: vec3f, dt: f32) -> RigidState_3d {
//!     let arm = quat_rotate(load.pose.orientation, ring);
//!     var path = TetherPath_3d();
//!     path.count = 2u;
//!     path.points[0] = hook;
//!     path.points[1] = load.pose.position + arm;
//!
//!     let pull = tether_pull_3d(path, 5.0);
//!     let weight = rigid_inverse_mass_at_3d(load.pose, body, arm, pull.directions[1]);
//!     let tension = tether_tension_xpbd(pull.stretch, weight, 1e-6, dt);
//!     return rigid_shift_3d(load, body, rigid_force_at_3d(arm, tension * pull.directions[1]), dt);
//! }
//! ```
//!
//! If the rope touches one body at several points, sum `rigid_force_at_3d(arm, direction)` for
//! those points before calling `rigid_inverse_mass_along_3d`. Use
//! `gale_physics::effects::rigging` to do this for many ropes.
//!
//! ### Choose the compliance
//!
//! Compliance is the stretch per unit of force. For a rope of length `L`, cross-sectional area
//! `A` and elastic modulus `E`, use `L / (E * A)`. The modulus measures material stiffness. For
//! natural fibre it's roughly 6e8 N/m², so a rope 6 cm across and 12 m long stretches about 7 mm
//! per 1000 N. For tension from the start, choose a rest length slightly shorter than the path.
//!
//! ### Longer paths
//!
//! A path can have at most five points. If three or more consecutive points lie on one body, the
//! length between them stays constant. Keep just the first and last of that run. Reduce the rest
//! length by the distance you removed from the path. Keep any intervening points on other bodies.
//!
//! If you still need more than five points, split the rope at a pulley. The two parts then have
//! separate tensions and rope cannot slide from one part to the other.

import gale_physics::solvers::xpbd::xpbd_multiplier_change_f32;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;

/// Maximum number of path points, including both ends and up to three pulleys.
public const tether_max_points: u32 = 5u;

/// The route of a rope from one attachment point to the other.
public struct TetherPath_3d {
    /// Positions in order from the first end through each pulley to the last end.
    points: array<vec3f, tether_max_points>,
    /// Number of points to use, from 2 to `tether_max_points`. Extra points are ignored. With
    /// fewer than two points the tether has no effect.
    count: u32,
}

/// The rope's stretch and the pull at each point for one unit of tension.
public struct TetherPull_3d {
    /// Path length minus rest length. Zero or a negative value means the rope is slack.
    stretch: f32,
    /// Pull per unit of tension at each point. Each end gets a unit vector along the rope. A
    /// pulley feels both neighbouring sections, so the vector length ranges from zero for a
    /// straight rope to two where the rope doubles back. Unused entries are zero.
    directions: array<vec3f, tether_max_points>,
}

/// Returns the rope's stretch and the pull per unit of tension at each path point.
///
/// Give `rest_length` in length units. It is the longest path for which the rope stays slack.
/// Neighbouring points closer than about 4.4e-16 exert no pull on each other.
@must_use
public fn tether_pull_3d(path: TetherPath_3d, rest_length: f32) -> TetherPull_3d {
    var points = path.points;
    var pull = TetherPull_3d();
    let count = min(path.count, tether_max_points);
    if count < 2u {
        return pull;
    }

    // Each section contributes equal and opposite pulls at its ends.
    var total = 0.0;
    for (var i = 1u; i < count; i++) {
        let offset = points[i] - points[i - 1u];
        let direction = normalize_or_zero_vec3f(offset);
        total += length(offset);
        pull.directions[i - 1u] += direction;
        pull.directions[i] -= direction;
    }
    pull.stretch = total - rest_length;
    return pull;
}

/// Returns the tension correction for one step. A slack rope gives zero. Divide the result by
/// `dt * dt` to get tension as a force.
///
/// Multiply each body's pull by the correction and apply it with
/// `gale_physics::dynamics::rigid_body::rigid_shift_3d`.
///
/// - Pass `stretch` from `tether_pull_3d`.
/// - For `weight_sum`, add the results of
///   `gale_physics::dynamics::rigid_body::rigid_inverse_mass_along_3d` for all bodies. If the sum
///   is zero, nothing can move and the correction is zero.
/// - `compliance` sets the stretch per unit of force. At zero, one correction removes the
///   stretch, though a small amount can remain if the bodies move far.
/// - Pass a positive step length `dt` in seconds.
///
/// Use positive compliance if the bodies might be unable to shorten the path. For example, a
/// block on a rope stretched straight between two fixed points could fly far away with zero
/// compliance.
///
/// Solve once per step. The limits in `gale_physics::solvers::xpbd` apply.
@must_use
public fn tether_tension_xpbd(stretch: f32, weight_sum: f32, compliance: f32, dt: f32) -> f32 {
    if stretch <= 0.0 {
        return 0.0;
    }
    return -xpbd_multiplier_change_f32(stretch, weight_sum, compliance, 0.0, dt);
}
