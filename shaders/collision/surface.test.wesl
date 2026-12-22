// Choose gradients whose lengths follow from the Pythagorean theorem so the unit
// normals are easy to calculate by hand.

import gale_physics::collision::surface::{
    SurfaceSample_2d,
    SurfaceSample_3d,
    rigid_point_velocity_2d,
    rigid_point_velocity_3d,
    surface_from_grad_2d,
    surface_from_grad_3d,
    surface_from_height_2d,
    surface_from_height_3d,
    surface_nearest_2d,
    surface_nearest_3d
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec2f, approx_eq_abs_vec3f};

// Each normal component has magnitude at most 1. Allow about 8 ULP at 1.
const tolerance = 1e-6;

// Divide (1.5, -2) by its length 2.5 to get (0.6, -0.8). Keep the signed distance and
// surface velocity.
@expects(vec3(true))
fn test_surface_from_grad_2d() -> vec3<bool> {
    let surface = surface_from_grad_2d(vec3f(-0.25, 1.5, -2.0), vec2f(7.0, 8.0));
    return vec3(
        surface.distance == -0.25,
        approx_eq_abs_vec2f(surface.normal, vec2f(0.6, -0.8), tolerance),
        all(surface.velocity == vec2f(7.0, 8.0)),
    );
}

// Dividing (0.2, -0.3, 0.6) by its length 0.7 gives (2, -3, 6) / 7.
@expects(vec3(true))
fn test_surface_from_grad_3d() -> vec3<bool> {
    let surface = surface_from_grad_3d(vec4f(3.0, 0.2, -0.3, 0.6), vec3f(7.0, 8.0, 9.0));
    return vec3(
        surface.distance == 3.0,
        approx_eq_abs_vec3f(surface.normal, vec3f(0.285714286, -0.428571429, 0.857142857), tolerance),
        all(surface.velocity == vec3f(7.0, 8.0, 9.0)),
    );
}

// A zero gradient preserves the signed distance but gives a zero normal.
@expects(vec4f(-1.0, 0.0, 0.0, -1.0))
fn test_surface_from_zero_grad() -> vec4f {
    let flat = surface_from_grad_2d(vec3f(-1.0, 0.0, 0.0), vec2f(1.0));
    let solid = surface_from_grad_3d(vec4f(-1.0, 0.0, 0.0, 0.0), vec3f(1.0));
    return vec4f(flat.distance, length(flat.normal), length(solid.normal), solid.distance);
}

// A length of 2^-52 falls below the cutoff for a usable normal. At 2^-50 the normal
// points along the chosen axis.
@expects(vec4f(0.0, 1.0, 0.0, 1.0))
fn test_surface_from_short_grad() -> vec4f {
    let short = 2.220446049250313e-16;
    let enough = 8.881784197001252e-16;
    return round(vec4f(
        surface_from_grad_2d(vec3f(1.0, 0.0, short), vec2f(0.0)).normal.y,
        surface_from_grad_2d(vec3f(1.0, 0.0, enough), vec2f(0.0)).normal.y,
        surface_from_grad_3d(vec4f(1.0, 0.0, 0.0, short), vec3f(0.0)).normal.z,
        surface_from_grad_3d(vec4f(1.0, 0.0, 0.0, enough), vec3f(0.0)).normal.z,
    ));
}

// A slope of 0.75 gives an upward unit normal of (-3, 4) / 5. Projecting a vertical gap of 2.5
// onto it gives 2.5 * 4 / 5 = 2. Below the surface the distance changes sign and the normal
// stays the same.
@expects(vec4(true))
fn test_surface_from_height_2d() -> vec4<bool> {
    let above = surface_from_height_2d(2.5, 0.75, vec2f(7.0, 8.0));
    let below = surface_from_height_2d(-2.5, 0.75, vec2f(0.0));
    return vec4(
        abs(above.distance - 2.0) < tolerance,
        approx_eq_abs_vec2f(above.normal, vec2f(-0.6, 0.8), tolerance),
        all(above.velocity == vec2f(7.0, 8.0)),
        abs(below.distance + 2.0) < tolerance && approx_eq_abs_vec2f(below.normal, vec2f(-0.6, 0.8), tolerance),
    );
}

// The plane rises by 2 along x and falls by 2 along z. Its perpendicular vector (-2, 1, 2) has
// length 3, so the upward component of the unit normal is 1 / 3. A vertical gap of 1.5 gives a
// positive distance of 1.5 / 3 = 0.5.
@expects(vec3(true))
fn test_surface_from_height_3d_above_slope() -> vec3<bool> {
    let surface = surface_from_height_3d(1.5, vec2f(2.0, -2.0), vec3f(7.0, 8.0, 9.0));
    return vec3(
        abs(surface.distance - 0.5) < tolerance,
        approx_eq_abs_vec3f(surface.normal, vec3f(-0.666666667, 0.333333333, 0.666666667), tolerance),
        all(surface.velocity == vec3f(7.0, 8.0, 9.0)),
    );
}

// Slopes of (3, 1.5) give an upward perpendicular vector (-6, 2, -3) of length 7. A depth of
// 3.5 gives a perpendicular gap of 3.5 * 2 / 7 = 1. Below the plane the signed distance is -1
// and the normal still points up.
@expects(vec2(true))
fn test_surface_from_height_3d_below_slope() -> vec2<bool> {
    let surface = surface_from_height_3d(-3.5, vec2f(3.0, 1.5), vec3f(0.0));
    return vec2(
        abs(surface.distance + 1.0) < tolerance,
        approx_eq_abs_vec3f(surface.normal, vec3f(-0.857142857, 0.285714286, -0.428571429), tolerance),
    );
}

// Velocity identifies the selected sample (1 for `a`, 2 for `b`). In order, `b` is
// closer, `a` is closer, `b` has deeper overlap and a tie selects `a`.
@expects(vec4f(2.0, 1.0, 2.0, 1.0))
fn test_surface_nearest_2d() -> vec4f {
    let normal = vec2f(1.0, 0.0);
    return vec4f(
        surface_nearest_2d(SurfaceSample_2d(3.0, normal, vec2f(1.0)), SurfaceSample_2d(2.0, normal, vec2f(2.0))).velocity.x,
        surface_nearest_2d(SurfaceSample_2d(2.0, normal, vec2f(1.0)), SurfaceSample_2d(3.0, normal, vec2f(2.0))).velocity.x,
        surface_nearest_2d(SurfaceSample_2d(-1.0, normal, vec2f(1.0)), SurfaceSample_2d(-2.0, normal, vec2f(2.0))).velocity.x,
        surface_nearest_2d(SurfaceSample_2d(1.0, normal, vec2f(1.0)), SurfaceSample_2d(1.0, normal, vec2f(2.0))).velocity.x,
    );
}

@expects(vec4f(2.0, 1.0, 2.0, 1.0))
fn test_surface_nearest_3d() -> vec4f {
    let normal = vec3f(1.0, 0.0, 0.0);
    return vec4f(
        surface_nearest_3d(SurfaceSample_3d(3.0, normal, vec3f(1.0)), SurfaceSample_3d(2.0, normal, vec3f(2.0))).velocity.x,
        surface_nearest_3d(SurfaceSample_3d(2.0, normal, vec3f(1.0)), SurfaceSample_3d(3.0, normal, vec3f(2.0))).velocity.x,
        surface_nearest_3d(SurfaceSample_3d(-1.0, normal, vec3f(1.0)), SurfaceSample_3d(-2.0, normal, vec3f(2.0))).velocity.x,
        surface_nearest_3d(SurfaceSample_3d(1.0, normal, vec3f(1.0)), SurfaceSample_3d(1.0, normal, vec3f(2.0))).velocity.x,
    );
}

// A negative distance wins over a positive one in either order. The normal and velocity
// must come from the same sample.
@expects(vec4(true))
fn test_surface_nearest_keeps_whole_sample() -> vec4<bool> {
    let inside2 = SurfaceSample_2d(-2.0, vec2f(0.6, 0.8), vec2f(3.0, 4.0));
    let outside2 = SurfaceSample_2d(0.125, vec2f(1.0, 0.0), vec2f(5.0, 6.0));
    let inside3 = SurfaceSample_3d(-2.0, vec3f(0.6, 0.8, 0.0), vec3f(3.0, 4.0, 5.0));
    let outside3 = SurfaceSample_3d(0.125, vec3f(0.0, 0.0, 1.0), vec3f(6.0, 7.0, 8.0));
    return vec4(
        same_2d(surface_nearest_2d(inside2, outside2)),
        same_2d(surface_nearest_2d(outside2, inside2)),
        same_3d(surface_nearest_3d(inside3, outside3)),
        same_3d(surface_nearest_3d(outside3, inside3)),
    );
}

fn same_2d(surface: SurfaceSample_2d) -> bool {
    return surface.distance == -2.0
        && all(surface.normal == vec2f(0.6, 0.8))
        && all(surface.velocity == vec2f(3.0, 4.0));
}

fn same_3d(surface: SurfaceSample_3d) -> bool {
    return surface.distance == -2.0
        && all(surface.normal == vec3f(0.6, 0.8, 0.0))
        && all(surface.velocity == vec3f(3.0, 4.0, 5.0));
}

// At (3, 4), a spin of 2 rad/s from x towards y contributes 2 * (-4, 3) = (-8, 6). Add
// (10, 20) to get (2, 26).
@expects(vec2f(2.0, 26.0))
fn test_rigid_point_velocity_2d() -> vec2f {
    return rigid_point_velocity_2d(vec2f(10.0, 20.0), 2.0, vec2f(3.0, 4.0));
}

// Rotation adds (1, 2, 3) × (4, 5, 6) = (12 - 15, 12 - 6, 5 - 8) = (-3, 6, -3) to (10,
// 20, 30), giving (7, 26, 27).
@expects(vec3f(7.0, 26.0, 27.0))
fn test_rigid_point_velocity_3d() -> vec3f {
    return rigid_point_velocity_3d(vec3f(10.0, 20.0, 30.0), vec3f(1.0, 2.0, 3.0), vec3f(4.0, 5.0, 6.0));
}
