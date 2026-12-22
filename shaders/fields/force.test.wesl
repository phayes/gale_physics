// Calculate the expected acceleration and velocity by hand from the field profiles.

import gale_physics::fields::force::{radial_acceleration, vortex_velocity};
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;

// Allow an absolute error of about 10 ULP at the largest magnitude, 10.
const tolerance = 1e-5;

// For radius 5, full strength 10 occurs at 5 / sqrt(5) ≈ 2.236068. At distance 2.5, x =
// 0.5 gives 10 * 25 sqrt(5) / 16 * 0.5 * 0.75^2 ≈ 9.82647061. Multiply by (3/5, -4/5)
// to get the two components.
@expects(vec2(true))
fn test_radial_acceleration_shape() -> vec2<bool> {
    return vec2(
        approx_eq_abs_vec3f(radial_acceleration(vec3f(0.0, 0.0, 2.236068), 10.0, 5.0), vec3f(0.0, 0.0, 10.0), tolerance),
        approx_eq_abs_vec3f(
            radial_acceleration(vec3f(1.5, -2.0, 0.0), 10.0, 5.0),
            vec3f(5.89588237, -7.86117649, 0.0),
            tolerance,
        ),
    );
}

// The push vanishes at the centre, at the boundary and beyond it. Reversing strength
// turns the peak push into a pull.
@expects(vec4(true))
fn test_radial_acceleration_limits() -> vec4<bool> {
    return vec4(
        all(radial_acceleration(vec3f(0.0), 10.0, 5.0) == vec3f(0.0)),
        all(radial_acceleration(vec3f(5.0, 0.0, 0.0), 10.0, 5.0) == vec3f(0.0)),
        all(radial_acceleration(vec3f(0.0, 40.0, 0.0), 10.0, 5.0) == vec3f(0.0)),
        approx_eq_abs_vec3f(radial_acceleration(vec3f(2.236068, 0.0, 0.0), -10.0, 5.0), vec3f(-10.0, 0.0, 0.0), tolerance),
    );
}

// A multiple of the axis has zero flow. The cross product can retain one rounding error
// from a product near 3.2e7. That puts the point at most 1 off the axis, giving speed
// about 2 * 10 * 1 / 1000 = 0.02. Scaling the offset first can give 0.039.
@expects(true)
fn test_vortex_velocity_far_along_axis() -> bool {
    let axis = vec3f(0.6, 0.8, 0.0);
    return length(vortex_velocity(axis * 67108864.0, axis, 10.0, 1000.0)) <= 0.025;
}

// Subtract 7 times the axis (0.6, 0, 0.8) to leave (0, 3, 0). The cross product gives
// direction (-2.4, 0, 1.8). With radius 5, the distance ratio is 3/5 = 0.6 and speed is
// 2 * 10 * 0.6 / (1 + 0.36) ≈ 8.82352941.
@expects(true)
fn test_vortex_velocity_tilted_axis() -> bool {
    let axis = vec3f(0.6, 0.0, 0.8);
    let flow = vortex_velocity(vec3f(4.2, 3.0, 5.6), axis, 10.0, 5.0);
    return approx_eq_abs_vec3f(flow, vec3f(-7.05882353, 0.0, 5.29411765), tolerance);
}

// Far from the axis, 2 * speed * radius / distance gives about 2 * 2^-60 / 2^59 =
// 2^-118. Scale by 2^118 to compare with 1.
@expects(true)
fn test_vortex_velocity_keeps_tiny_flow() -> bool {
    let flow = vortex_velocity(vec3f(5.764607523e17, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 8.673617380e-19, 1.0);
    return abs(flow.y * 3.323069989e35 - 1.0) <= 1e-5;
}

// At radius 2 on the x axis, flow around z peaks at 10 along y. Negative speed reverses
// it. At y = 4, the speed is 10 * 2 * 2 / (1 + 4) = 8 along -x. Height has no effect
// and the axis itself is still.
@expects(vec4(true))
fn test_vortex_velocity() -> vec4<bool> {
    let axis = vec3f(0.0, 0.0, 1.0);
    return vec4(
        approx_eq_abs_vec3f(vortex_velocity(vec3f(2.0, 0.0, 0.0), axis, 10.0, 2.0), vec3f(0.0, 10.0, 0.0), tolerance),
        approx_eq_abs_vec3f(vortex_velocity(vec3f(0.0, 4.0, 7.0), axis, 10.0, 2.0), vec3f(-8.0, 0.0, 0.0), tolerance),
        all(vortex_velocity(vec3f(0.0, 0.0, 3.0), axis, 10.0, 2.0) == vec3f(0.0)),
        approx_eq_abs_vec3f(vortex_velocity(vec3f(2.0, 0.0, 0.0), axis, -10.0, 2.0), vec3f(0.0, -10.0, 0.0), tolerance),
    );
}
