//! Describe a surface at the point where you want to test for contact.
//!
//! A sample tells the contact functions how far the surface is, which way points out
//! and how fast the surface moves. Supply these values for any shape or use a signed
//! distance and its gradient from `nibe_gpu::sdf::gradient`.
//!
//! ```wesl
//! import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d, surface_nearest_3d};
//! import nibe_gpu::sdf::gradient::sdf_sphere_grad;
//!
//! // Choose between the ground at y = 0 and a moving ball with no spin.
//! fn scene(point: vec3f, ball_centre: vec3f, ball_velocity: vec3f) -> SurfaceSample_3d {
//!     let ground = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
//!     let ball = surface_from_grad_3d(sdf_sphere_grad(point - ball_centre, 0.5), ball_velocity);
//!     return surface_nearest_3d(ground, ball);
//! }
//! ```

import nibe_gpu::math::vector::{normalize_or_zero_vec2f, normalize_or_zero_vec3f, perp_2d};

/// A 2D surface sampled at one point.
public struct SurfaceSample_2d {
    /// Distance to the surface in length units. The sign is negative inside the object
    /// and positive outside.
    distance: f32,
    /// Outward unit vector at the closest surface point. Use zero for an unknown
    /// direction. Contact functions then leave the particle unchanged.
    normal: vec2f,
    /// Velocity at that surface point in length units per second.
    velocity: vec2f,
}

/// A 3D surface sampled at one point.
public struct SurfaceSample_3d {
    /// Distance to the surface in length units. The sign is negative inside the object
    /// and positive outside.
    distance: f32,
    /// Unit vector perpendicular to the surface at its closest point, pointing out of
    /// the object. If the direction is unknown, use zero. Contact functions then
    /// treat the particle as having no contact.
    normal: vec3f,
    /// Velocity at that surface point in length units per second.
    velocity: vec3f,
}

/// Returns a sample from `distance_grad`, packed as `(distance, d/dx, d/dy)` by
/// `nibe_gpu::sdf::gradient`. The derivatives form the gradient, which points towards
/// increasing distance.
///
/// The result scales the gradient to unit length for the outward normal. A gradient
/// shorter than about 4.4e-16 gives a zero normal.
///
/// Pass the velocity of the closest surface point in length units per second as
/// `velocity`. With an exact signed distance and a usable normal, that point is
/// `point - normal * distance`. For a spinning object evaluate
/// `rigid_point_velocity_2d` there.
@must_use
public fn surface_from_grad_2d(distance_grad: vec3f, velocity: vec2f) -> SurfaceSample_2d {
    return SurfaceSample_2d(distance_grad.x, normalize_or_zero_vec2f(distance_grad.yz), velocity);
}

/// Returns a sample from `distance_grad`, packed as `(distance, d/dx, d/dy, d/dz)` by
/// `nibe_gpu::sdf::gradient`. The derivatives form the gradient, which points towards
/// increasing distance.
///
/// The result scales the gradient to unit length for the outward normal. A gradient
/// shorter than about 4.4e-16 gives a zero normal.
///
/// Pass the velocity of the closest surface point in length units per second as
/// `velocity`. With an exact signed distance and a usable normal, that point is
/// `point - normal * distance`. For a spinning object evaluate
/// `rigid_point_velocity_3d` there.
@must_use
public fn surface_from_grad_3d(distance_grad: vec4f, velocity: vec3f) -> SurfaceSample_3d {
    return SurfaceSample_3d(distance_grad.x, normalize_or_zero_vec3f(distance_grad.yzw), velocity);
}

/// Returns a contact sample for ground or water described by heights, with y pointing up.
///
/// Subtract the surface height at the point's horizontal position from the point's y
/// coordinate. Pass this vertical gap as `height_above` in length units, negative below the
/// surface.
///
/// Use the local rise per length unit along x for `slope`. Keep it within ±1e18.
///
/// The returned normal points up and away from the surface. The signed distance measures the
/// gap perpendicular to the slope. It is exact on a flat or uniformly sloping surface. On
/// curved ground or waves the estimate improves closer to the surface.
///
/// Pass the velocity of the surface in length units per second as `velocity`.
@must_use
public fn surface_from_height_2d(height_above: f32, slope: f32, velocity: vec2f) -> SurfaceSample_2d {
    // The upward component of the normal also converts a vertical gap into the shortest
    // distance to the slope.
    let normal = normalize(vec2f(-slope, 1.0));
    return SurfaceSample_2d(height_above * normal.y, normal, velocity);
}

/// Returns a contact sample for ground or water described by heights, with y pointing up.
///
/// Subtract the surface height at the point's horizontal position from the point's y
/// coordinate. Pass this vertical gap as `height_above` in length units, negative below the
/// surface.
///
/// Use the local rise per length unit along x and z for `slope`. Keep each component within
/// ±1e18. For a grid, you can get both from `nibe_gpu::diff::stencil::central_gradient_2d`.
///
/// The returned normal points up and away from the surface. The signed distance measures the
/// gap perpendicular to the slope. It is exact on a flat or uniformly sloping surface. On
/// curved ground or waves the estimate improves closer to the surface.
///
/// Pass the velocity of the surface in length units per second as `velocity`.
@must_use
public fn surface_from_height_3d(height_above: f32, slope: vec2f, velocity: vec3f) -> SurfaceSample_3d {
    // The upward component of the normal also converts a vertical gap into the shortest
    // distance to the sloping plane.
    let normal = normalize(vec3f(-slope.x, 1.0, -slope.y));
    return SurfaceSample_3d(height_above * normal.y, normal, velocity);
}

/// Returns the sample with the smaller signed distance, choosing `a` on a tie. Take
/// both samples at the same point.
///
/// Outside both objects this picks the closer surface. Inside one it picks that object.
/// Inside both it picks the deeper overlap. A sample can win even if its normal is zero
/// and the other sample has a usable normal.
@must_use
public fn surface_nearest_2d(a: SurfaceSample_2d, b: SurfaceSample_2d) -> SurfaceSample_2d {
    if b.distance < a.distance {
        return b;
    }
    return a;
}

/// Returns the sample with the smaller signed distance, choosing `a` on a tie. Take
/// both samples at the same point.
///
/// Outside both objects this picks the closer surface. Inside one it picks that object.
/// Inside both it picks the deeper overlap. A sample can win even if its normal is zero
/// and the other sample has a usable normal.
@must_use
public fn surface_nearest_3d(a: SurfaceSample_3d, b: SurfaceSample_3d) -> SurfaceSample_3d {
    if b.distance < a.distance {
        return b;
    }
    return a;
}

/// Returns the velocity of a point on a moving, rotating 2D object that holds its
/// shape.
///
/// Pass the rotation centre's velocity as `linear` and the vector from that centre to
/// the point as `offset`. Use length units for the offset and length units per second
/// for both linear velocities.
///
/// `angular` is the spin in radians per second. Positive spin turns the x axis towards
/// the y axis.
@must_use
public fn rigid_point_velocity_2d(linear: vec2f, angular: f32, offset: vec2f) -> vec2f {
    return linear + angular * perp_2d(offset);
}

/// Returns the velocity of a point on a moving, rotating 3D object that holds its
/// shape.
///
/// Pass the rotation centre's velocity as `linear` and the vector from that centre to
/// the point as `offset`. Use length units for the offset and length units per second
/// for both linear velocities.
///
/// `angular` points along the rotation axis. Its length is the spin rate in radians per
/// second. In right-handed coordinates, point your right thumb along `angular` and your
/// fingers curl in the direction of rotation.
@must_use
public fn rigid_point_velocity_3d(linear: vec3f, angular: vec3f, offset: vec3f) -> vec3f {
    return linear + cross(angular, offset);
}
