//! Bend grass and other short strands in the wind while keeping their roots fixed.
//!
//! Each blade grows upright from its root and curves towards the tip. Wind and
//! contact push it aside. A spring pulls it upright again, with damping to settle the
//! motion. You only need to store the tip's sideways offset and velocity (16 bytes).
//!
//! Call `grass_step` once per frame. For each point that might touch an object, build
//! the curve, sample the surface at that point and call `grass_contact`. Rebuild the
//! curve before testing the next point because contact can move it.
//!
//! ```wesl
//! import gale_physics::collision::surface::surface_from_grad_3d;
//! import gale_physics::dynamics::spring::spring_from_stiffness;
//! import gale_physics::effects::grass::{GrassContactLimits, GrassShape, grass_contact, grass_curve, grass_step};
//! import nibe_gpu::animation::spring::SpringState_vec2f;
//! import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;
//! import nibe_gpu::sdf::gradient::sdf_sphere_grad;
//!
//! // Apply wind with a drag rate of 2 per second, then test the moved tip
//! // against a stationary ball of radius 0.3.
//! fn sway(shape: GrassShape, blade: SpringState_vec2f, wind: vec3f, ball: vec3f, dt: f32) -> SpringState_vec2f {
//!     let spring = spring_from_stiffness(24.0, 2.5, 1.0);
//!     let wind_drag = 2.0;
//!     let moved = grass_step(shape, blade, wind_drag * wind, spring, dt);
//!
//!     let tip = quadratic_bezier_point_vec3f(grass_curve(shape, moved.position), 1.0);
//!     let surface = surface_from_grad_3d(sdf_sphere_grad(tip - ball, 0.3), vec3f(0.0));
//!     return grass_contact(shape, moved, 1.0, 0.01, surface, GrassContactLimits(0.2, 10.0));
//! }
//! ```
//!
//! ### Limits of the model
//!
//! The straight line from root to tip always measures one blade length and stays at
//! least about 18 degrees above the ground plane. The curve itself stretches as the
//! blade bends. It grows about 4% longer when the tip moves sideways by half the
//! blade length, and about 16% longer at the bend limit.
//!
//! Use one length unit throughout and measure time in seconds.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::spring::{SpringParams, anchored_spring_step_vec2f};
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::curve::bezier::QuadraticBezier_vec3f;

// The tip can move sideways by at most this fraction of the blade length.
const max_bend = 0.95;

// Skip contact if moving the tip sideways by one unit moves the contact point less
// than this far along the surface normal.
const min_leverage = 0.001;

/// Fixed root, length and local directions of a blade. Use three mutually perpendicular
/// unit vectors for `side`, `forward` and `up`.
public struct GrassShape {
    /// Fixed root position in length units.
    root: vec3f,
    /// Positive distance from root to tip in length units.
    length: f32,
    /// Direction of positive x offsets of the tip.
    side: vec3f,
    /// Direction of positive y offsets of the tip.
    forward: vec3f,
    /// Growth direction at the root.
    up: vec3f,
}

/// Limits on how far and how fast one contact can push the tip. Use them to soften
/// large swings from small overlaps near the root. Changes from multiple calls in one
/// frame add up.
public struct GrassContactLimits {
    /// Maximum change in tip offset in length units. Must be nonnegative. Try one fifth
    /// of the blade length.
    offset: f32,
    /// Maximum change in tip velocity in length units per second. Must be nonnegative.
    velocity: f32,
}

// Returns the tip height above the root that keeps the root-to-tip distance fixed.
// Offsets beyond the bend limit give the height at the limit.
fn tip_height(shape: GrassShape, offset: vec2f) -> f32 {
    let bend = offset / shape.length;
    return shape.length * sqrt(1.0 - min(dot(bend, bend), max_bend * max_bend));
}

/// Returns a quadratic Bézier curve from the root at `t = 0` to the tip at `t = 1`.
///
/// Pass the state's `position` as `offset`. Its x and y components are the tip's
/// displacements along `shape.side` and `shape.forward` in length units. The offset's
/// length must be at most 0.95 times `shape.length`. All state updates here enforce
/// that limit.
@must_use
public fn grass_curve(shape: GrassShape, offset: vec2f) -> QuadraticBezier_vec3f {
    let middle = shape.root + shape.up * (0.5 * shape.length);
    let tip = shape.root
        + shape.side * offset.x
        + shape.forward * offset.y
        + shape.up * tip_height(shape, offset);
    return QuadraticBezier_vec3f(shape.root, middle, tip);
}

/// Returns the blade state with sideways tip displacement capped at 95% of the blade
/// length. At or beyond the cap, the tip also loses the velocity component that would
/// bend it farther. Below the cap the state stays unchanged.
///
/// Call this after editing the state yourself. Both `grass_step` and `grass_contact`
/// already apply it.
@must_use
public fn grass_limit(shape: GrassShape, state: SpringState_vec2f) -> SpringState_vec2f {
    let limit = max_bend * shape.length;
    let bend = length(state.position);
    if bend < limit {
        return state;
    }
    let outward = state.position / bend;
    let outward_speed = max(dot(state.velocity, outward), 0.0);
    return SpringState_vec2f(outward * limit, state.velocity - outward * outward_speed);
}

/// Returns the tip's sideways offset and velocity after `dt` seconds. In `state`,
/// measure both along `side` and `forward`. Use length units for the offset and
/// length units per second for velocity.
///
/// Pass external `acceleration` such as wind in length units per second squared. Only
/// the components along those two axes contribute. Account for gravity when choosing
/// spring stiffness and leave it out of this acceleration.
///
/// Steady acceleration shifts the spring's balance point by
/// `acceleration / (omega * omega)` along each axis, subject to `grass_limit`.
///
/// Use nonnegative `dt`. Zero applies only `grass_limit` to `state`. Follow the
/// limits for `spring` and `dt` in `gale_physics::dynamics::spring`. The spring alone
/// must move the tip by at most 2^60 length units.
@must_use
public fn grass_step(
    shape: GrassShape,
    state: SpringState_vec2f,
    acceleration: vec3f,
    spring: SpringParams,
    dt: f32,
) -> SpringState_vec2f {
    return grass_limit(shape, anchored_spring_step_vec2f(state, sideways(shape, acceleration), spring, dt));
}

/// Returns the blade state after testing one point for contact. Start with a tip offset
/// within `grass_limit`.
///
/// Choose `t` from 0 at the root to 1 at the tip. Sample `surface` there on
/// `grass_curve(shape, state.position)`. Use half the local thickness as `radius`, a
/// nonnegative length.
///
/// When `surface.distance` exceeds `radius`, there is no contact. Otherwise the blade
/// bends to clear the overlap. If the point moves into the surface, the response tries
/// to match the surface's velocity along the normal. There is no bounce or friction.
///
/// `limits` caps both changes. The position correction is accurate for shallow
/// overlaps. Deep or capped corrections may need several calls.
///
/// The blade ignores contact if the normal is zero or if moving the tip sideways
/// moves the contact point less than 0.001 times as far along the normal. A sideways
/// push in the first 3% of the curve has too little leverage to bend the blade.
///
/// A foot pressing straight down can pass through a perfectly upright blade. To
/// prevent this, give the blade a small steady sideways acceleration in `grass_step`.
///
/// Every call enforces `grass_limit`, even without contact. This can remove more
/// velocity than `limits` allows. At maximum bend the blade may still overlap the
/// surface.
@must_use
public fn grass_contact(
    shape: GrassShape,
    state: SpringState_vec2f,
    t: f32,
    radius: f32,
    surface: SurfaceSample_3d,
    limits: GrassContactLimits,
) -> SpringState_vec2f {
    let depth = radius - surface.distance;
    if depth < 0.0 {
        return grass_limit(shape, state);
    }

    let old_leverage = contact_leverage(shape, state.position, t, surface.normal);
    let old_slope = length(old_leverage);
    if old_slope < min_leverage {
        return grass_limit(shape, state);
    }

    // Estimate the smallest offset change `x` that clears the overlap by solving
    // `slope * x + curvature * x^2 / 2 = depth`. The tip drops faster as it leans
    // farther, so pushing down gets easier and lifting gets harder.
    let push = old_leverage / old_slope;
    let height = tip_height(shape, state.position);
    let along = dot(state.position, push);
    let lean = along / height;
    let normal_up = dot(surface.normal, shape.up);
    let curvature = -normal_up * t * t * (1.0 + lean * lean) / height;
    let root = sqrt(max(old_slope * old_slope + 2.0 * curvature * depth, 0.0));
    var offset_change = 2.0 * depth / (old_slope + root);

    // Stop lifting when the tip reaches its greatest distance along the normal. In
    // the plane of the push and the up direction, the tip traces a circle. At the
    // farthest point the radius lines up with the normal projected onto that plane.
    if normal_up > 0.0 {
        let normal_push = dot(surface.normal, shape.side * push.x + shape.forward * push.y);
        let furthest = length(vec2f(along, height)) * normal_push / length(vec2f(normal_push, normal_up));
        offset_change = clamp(offset_change, 0.0, max(furthest - along, 0.0));
    }
    offset_change = min(offset_change, limits.offset);
    let target_position = state.position + push * offset_change;
    let moved = grass_limit(shape, SpringState_vec2f(target_position, state.velocity));

    // Recompute leverage at the new position to find the smallest velocity change that
    // stops the approach.
    let leverage = contact_leverage(shape, moved.position, t, surface.normal);
    let slope = length(leverage);
    if slope < min_leverage {
        return moved;
    }
    let approach_speed = max(dot(surface.normal, surface.velocity) - dot(leverage, moved.velocity), 0.0);
    let velocity_change = min(approach_speed / slope, limits.velocity);

    // Apply the limit again to the original target. The clamped position can round just
    // inside the limit and let outward velocity survive.
    return grass_limit(
        shape,
        SpringState_vec2f(target_position, moved.velocity + leverage / slope * velocity_change),
    );
}

// Returns how much the contact point moves along the normal per unit of each tip
// offset component. The tip drops as it bends outward. The point at `t` moves `t^2`
// times as far as the tip.
fn contact_leverage(shape: GrassShape, offset: vec2f, t: f32, normal: vec3f) -> vec2f {
    return t * t * (sideways(shape, normal) - dot(normal, shape.up) * offset / tip_height(shape, offset));
}

// Projects the vector onto the blade's side and forward axes.
fn sideways(shape: GrassShape, vector: vec3f) -> vec2f {
    return vec2f(dot(vector, shape.side), dot(vector, shape.forward));
}
