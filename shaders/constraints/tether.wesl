//! Tie rigid bodies together with a taut rope that can pull but never push.
//!
//! A tether limits the length of a path from one point to another. While the path is
//! shorter, the rope is slack and does nothing. On the way it can run over up to three
//! pulleys, which are also points on bodies. Only the total length counts, so the rope slips
//! freely over the pulleys and pulls equally hard everywhere.
//!
//! The rope has no weight and doesn't sag. For a loose rope that swings and drapes, use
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
//! If a body holds several points of the path, add up `rigid_force_at_3d(arm, direction)`
//! over them and use `rigid_inverse_mass_along_3d` instead. `gale_physics::effects::rigging`
//! does this for a structure with many ropes.
//!
//! ### Choose the compliance
//!
//! A rope of length `L`, cross-section `A` and modulus `E` stretches by `L / (E * A)` per unit
//! of force. For natural fibre, `E` is somewhere near 6e8 N/m². A rope 6 cm across and 12 m
//! long then stretches by about 7 mm per 1000 N. To set a rope up tight, make its rest length
//! a little shorter than its path.
//!
//! ### Longer paths
//!
//! A path has at most five points. If three or more points in a row are on the same body, the
//! rope between them never changes length. Keep only the first and the last of them, and
//! shorten the rest length by as much as this shortens the path. Points on other bodies in
//! between must stay.
//!
//! If more than five points remain, split the rope in two at a pulley. Each part then has its
//! own tension, and no rope slips from one part to the other.

import gale_physics::solvers::xpbd::xpbd_multiplier_change_f32;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;

/// The most points a tether's path can have: two ends and three pulleys.
public const tether_max_points: u32 = 5u;

/// The points a tether runs through, in order.
public struct TetherPath_3d {
    /// Positions of the first end, the pulleys and the last end.
    points: array<vec3f, tether_max_points>,
    /// How many of the points are used, from 2 to `tether_max_points`. Larger values count as
    /// `tether_max_points`. With fewer than two, the tether does nothing.
    count: u32,
}

/// How far a tether is stretched and which way it pulls.
public struct TetherPull_3d {
    /// Length of the path minus the rest length. The tether is slack if this is zero or less.
    stretch: f32,
    /// The pull on each point for a tension of one. An end is pulled along the rope with
    /// length one. A pulley is pulled towards both neighbours, with a length from zero, for a
    /// straight rope, to two, for a rope that turns back. Points past the end of the path get
    /// zero.
    directions: array<vec3f, tether_max_points>,
}

/// Returns the stretch of a tether and the pull on each of its points.
///
/// `rest_length` is the longest path that leaves the rope slack, in length units. Two
/// neighbouring points closer than about 4.4e-16 don't pull on each other.
@must_use
public fn tether_pull_3d(path: TetherPath_3d, rest_length: f32) -> TetherPull_3d {
    var points = path.points;
    var pull = TetherPull_3d();
    let count = min(path.count, tether_max_points);
    if count < 2u {
        return pull;
    }

    // Each stretch of rope pulls its two ends towards each other.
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

/// Returns the tension that shortens a tether during one step, or zero while it is slack.
///
/// Multiply the pull on each body by the result, then apply it with
/// `gale_physics::dynamics::rigid_body::rigid_shift_3d`. Divide the result by `dt * dt` to
/// get the tension as a force.
///
/// - `stretch` comes from `tether_pull_3d`.
/// - `weight_sum` is the sum over all bodies of
///   `gale_physics::dynamics::rigid_body::rigid_inverse_mass_along_3d`. If it is zero, nothing
///   can move and the result is zero.
/// - `compliance` is how far the rope stretches per unit of force. With zero, one correction
///   takes out the stretch, except for a small rest if the bodies move far. Use a positive
///   value if the bodies may be unable to shorten the rope, such as a block on a rope
///   stretched straight between two fixed points. With zero, the block could be thrown far
///   away.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// Solve once per step. The limits in `gale_physics::solvers::xpbd` apply.
@must_use
public fn tether_tension_xpbd(stretch: f32, weight_sum: f32, compliance: f32, dt: f32) -> f32 {
    if stretch <= 0.0 {
        return 0.0;
    }
    return -xpbd_multiplier_change_f32(stretch, weight_sum, compliance, 0.0, dt);
}
