// Most cases use the 3-4-5 triangle so lengths and directions are known by hand.

import gale_physics::constraints::distance::{
    PointPair_3d,
    distance_energy_3d,
    distance_error_3d,
    distance_xpbd_3d
};
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;

const tolerance = 2e-6;

fn same(points: PointPair_3d, a: vec3f, b: vec3f) -> bool {
    return approx_eq_abs_vec3f(points.a, a, tolerance) && approx_eq_abs_vec3f(points.b, b, tolerance);
}

// From (1, 1, 1) to (4, 1, 5) the offset is (3, 0, 4) with length 5.
@expects(vec4(true))
fn test_distance_error() -> vec4<bool> {
    let points = PointPair_3d(vec3f(1.0), vec3f(4.0, 1.0, 5.0));
    let stretched = distance_error_3d(points, 4.0);
    let compressed = distance_error_3d(points, 7.0);
    let together = distance_error_3d(PointPair_3d(vec3f(1.0), vec3f(1.0)), 2.0);
    return vec4(
        abs(stretched.value - 1.0) <= tolerance,
        abs(compressed.value + 2.0) <= tolerance,
        approx_eq_abs_vec3f(stretched.direction, vec3f(0.6, 0.0, 0.8), tolerance)
            && approx_eq_abs_vec3f(compressed.direction, vec3f(0.6, 0.0, 0.8), tolerance),
        together.value == -2.0 && all(together.direction == vec3f(0.0)),
    );
}

// A separation of 2^-50 still gives direction +y. At 2^-52 the points are too
// close to define a direction, so expect the zero vector.
@expects(vec2(true))
fn test_distance_error_direction_cutoff() -> vec2<bool> {
    let near = distance_error_3d(PointPair_3d(vec3f(0.0), vec3f(0.0, 8.881784197001252e-16, 0.0)), 1.0);
    let nearer = distance_error_3d(PointPair_3d(vec3f(0.0), vec3f(0.0, 2.220446049250313e-16, 0.0)), 1.0);
    return vec2(
        approx_eq_abs_vec3f(near.direction, vec3f(0.0, 1.0, 0.0), tolerance),
        all(nearer.direction == vec3f(0.0)),
    );
}

// Stretching or compressing by 2 at compliance 0.25 stores the same energy, 2^2
// / (2 * 0.25) = 4 / 0.5 = 8.
@expects(vec2(true))
fn test_distance_energy() -> vec2<bool> {
    let points = PointPair_3d(vec3f(1.0), vec3f(4.0, 1.0, 5.0));
    return vec2(
        abs(distance_energy_3d(points, 3.0, 0.25) - 8.0) <= 1e-5,
        abs(distance_energy_3d(points, 7.0, 0.25) - 8.0) <= 1e-5,
    );
}

// Shortening a rigid link from 5 to 1 moves the ends together by 4. Inverse
// masses 1 and 3 split that distance into 1 and 3. Lengthening the link from 5
// to 9 reverses both movements.
@expects(vec2(true))
fn test_distance_xpbd_rigid() -> vec2<bool> {
    let points = PointPair_3d(vec3f(0.0), vec3f(3.0, 0.0, 4.0));
    return vec2(
        same(distance_xpbd_3d(points, vec2f(1.0, 3.0), 1.0, 0.0, 0.5), vec3f(0.6, 0.0, 0.8), vec3f(1.2, 0.0, 1.6)),
        same(distance_xpbd_3d(points, vec2f(1.0, 3.0), 9.0, 0.0, 0.5), vec3f(-0.6, 0.0, -0.8), vec3f(4.8, 0.0, 6.4)),
    );
}

// The link is 4 too long. Compliance 1 and dt 0.5 give 1 / 0.25 = 4, so the multiplier
// change is -4 / (1 + 3 + 4) = -0.5. The points move by 0.5 and 1.5.
@expects(true)
fn test_distance_xpbd_compliant() -> bool {
    let points = PointPair_3d(vec3f(0.0), vec3f(3.0, 0.0, 4.0));
    return same(distance_xpbd_3d(points, vec2f(1.0, 3.0), 1.0, 1.0, 0.5), vec3f(0.3, 0.0, 0.4), vec3f(2.1, 0.0, 2.8));
}

// A pinned point keeps its exact position and the other makes the whole correction. Two
// pinned points or two points in one place stay exactly where they are.
@expects(vec4(true))
fn test_distance_xpbd_pinned_and_coincident() -> vec4<bool> {
    let hook = vec3f(0.1, 0.2, 0.3);
    let points = PointPair_3d(hook, hook + vec3f(0.0, -2.0, 0.0));
    let first = distance_xpbd_3d(points, vec2f(0.0, 3.0), 1.0, 0.0, 0.5);
    let second = distance_xpbd_3d(PointPair_3d(points.b, points.a), vec2f(3.0, 0.0), 1.0, 0.0, 0.5);
    let both = distance_xpbd_3d(points, vec2f(0.0), 1.0, 0.0, 0.5);
    let together = distance_xpbd_3d(PointPair_3d(hook, hook), vec2f(1.0), 1.0, 0.0, 0.5);
    return vec4(
        all(first.a == hook) && approx_eq_abs_vec3f(first.b, hook - vec3f(0.0, 1.0, 0.0), tolerance),
        all(second.b == hook) && approx_eq_abs_vec3f(second.a, hook - vec3f(0.0, 1.0, 0.0), tolerance),
        all(both.a == points.a) && all(both.b == points.b),
        all(together.a == hook) && all(together.b == hook),
    );
}

// A mass of 0.5 hangs from a fixed hook on a link of rest length 1. At
// compliance 0.01, its weight stretches the link by 9.8 * 0.5 * 0.01 = 0.049.
// Drag of 4 per second damps the bounce and scales each step's velocity gain
// from gravity by exp(-4 / 600). That reduces the final stretch to 0.04867.
@expects(vec2(true))
fn test_distance_xpbd_hanging_weight_settles() -> vec2<bool> {
    let dt = 1.0 / 600.0;
    var position = vec3f(0.0, -1.0, 0.0);
    var velocity = vec3f(0.0);
    var lowest = 0.0;
    for (var i = 0; i < 3000; i++) {
        velocity = (velocity + vec3f(0.0, -9.8, 0.0) * dt) * exp(-4.0 * dt);
        let previous = position;
        position += velocity * dt;
        position = distance_xpbd_3d(PointPair_3d(vec3f(0.0), position), vec2f(0.0, 2.0), 1.0, 0.01, dt).b;
        velocity = (position - previous) / dt;
        lowest = min(lowest, position.y);
    }
    // The first swing passes well below the resting place.
    return vec2(lowest < -1.06, abs(position.y + 1.04867) <= 3e-4);
}
