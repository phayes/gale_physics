// Check fitted poses against a double-precision reference and against shapes whose answer is
// known by hand. Conservation tests add up the pulls on all points.

import gale_physics::constraints::shape_match::{
    ShapePose_3d,
    ShapeSums_3d,
    shape_match_add_3d,
    shape_match_goal_3d,
    shape_match_merge_3d,
    shape_match_pull_3d,
    shape_match_rest_inverse_3d,
    shape_match_rigid_3d,
    shape_match_stretchy_3d
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_f32, approx_eq_abs_vec3f};

// Five points with uneven masses whose rest positions are far from centred, and the same points
// after an arbitrary deformation.
const point_count = 5u;
const masses = array<f32, 5>(1.0, 2.0, 1.0, 3.0, 1.0);
const rests = array<vec3f, 5>(
    vec3f(1.0, 2.0, 3.0),
    vec3f(2.0, 2.0, 3.0),
    vec3f(1.0, 3.5, 3.0),
    vec3f(1.0, 2.0, 5.0),
    vec3f(2.0, 3.0, 4.0),
);
const deformed = array<vec3f, 5>(
    vec3f(0.5, 0.25, 0.0),
    vec3f(0.75, 1.5, 0.25),
    vec3f(-1.0, 0.5, 0.5),
    vec3f(0.25, 0.0, 2.25),
    vec3f(-0.5, 1.5, 1.0),
);

fn sum_up(positions: array<vec3f, 5>) -> ShapeSums_3d {
    var points = positions;
    var rest = rests;
    var mass = masses;
    var sums = ShapeSums_3d();
    for (var i = 0u; i < point_count; i++) {
        sums = shape_match_add_3d(sums, points[i], rest[i], mass[i]);
    }
    return sums;
}

// Returns the largest distance between a point's place in the shape and `expected`.
fn worst_goal(pose: ShapePose_3d, expected: array<vec3f, 5>) -> f32 {
    var places = expected;
    var rest = rests;
    var worst = 0.0;
    for (var i = 0u; i < point_count; i++) {
        worst = max(worst, distance(shape_match_goal_3d(pose, rest[i]), places[i]));
    }
    return worst;
}

// A double-precision program found the best rotation from the singular value decomposition of
// the centred spread.
const rigid_goals = array<vec3f, 5>(
    vec3f(0.46657839, 0.33995820, 0.19510545),
    vec3f(0.64163522, 1.31529125, 0.32956935),
    vec3f(-1.00547347, 0.61571876, 0.11132338),
    vec3f(0.30818472, 0.09559657, 2.17379158),
    vec3f(-0.41892952, 1.37695081, 1.26305771),
);

// The same program kept a share of 0.6 of the best linear transform, scaled to volume 1.
const stretchy_goals = array<vec3f, 5>(
    vec3f(0.49488212, 0.31239145, 0.26295872),
    vec3f(0.66945621, 1.38438140, 0.26219574),
    vec3f(-0.96330595, 0.54883917, 0.29422228),
    vec3f(0.26560618, 0.06691117, 2.14767679),
    vec3f(-0.41730713, 1.41927307, 1.22539715),
);

@expects(vec3(true))
fn test_shape_match_reference() -> vec3<bool> {
    let sums = sum_up(deformed);
    let rigid = shape_match_rigid_3d(sums);
    let rest_inverse = shape_match_rest_inverse_3d(sum_up(rests));
    let stretchy = shape_match_stretchy_3d(sums, rest_inverse, 0.6);
    let unstretched = shape_match_stretchy_3d(sums, rest_inverse, 0.0);
    return vec3(
        worst_goal(rigid, rigid_goals) < 2e-5,
        worst_goal(stretchy, stretchy_goals) < 2e-5,
        worst_goal(unstretched, rigid_goals) < 2e-5,
    );
}

// Splitting the group in two and merging the sums must give the reference too.
@expects(true)
fn test_shape_match_merge() -> bool {
    var points = deformed;
    var rest = rests;
    var mass = masses;
    var parts = array<ShapeSums_3d, 2>();
    for (var i = 0u; i < point_count; i++) {
        parts[i % 2u] = shape_match_add_3d(parts[i % 2u], points[i], rest[i], mass[i]);
    }
    return worst_goal(shape_match_rigid_3d(shape_match_merge_3d(parts[0], parts[1])), rigid_goals) < 2e-5;
}

// Pulling must not change the centre of mass or add spin. The pulls themselves must be large.
fn conserves(pose: ShapePose_3d, softness: f32) -> vec3<bool> {
    var points = deformed;
    var rest = rests;
    var mass = masses;
    var push = vec3f(0.0);
    var twist = vec3f(0.0);
    var moved = 0.0;
    for (var i = 0u; i < point_count; i++) {
        let change = mass[i] * (shape_match_pull_3d(points[i], pose, rest[i], softness, 0.01) - points[i]);
        push += change;
        twist += cross(points[i], change);
        moved += length(change);
    }
    return vec3(length(push) < 1e-5, length(twist) < 2e-5, moved > 0.2);
}

@expects(vec3(true))
fn test_shape_match_rigid_conserves_momentum() -> vec3<bool> {
    return conserves(shape_match_rigid_3d(sum_up(deformed)), 0.01);
}

@expects(vec3(true))
fn test_shape_match_stretchy_conserves_momentum() -> vec3<bool> {
    let rest_inverse = shape_match_rest_inverse_3d(sum_up(rests));
    return conserves(shape_match_stretchy_3d(sum_up(deformed), rest_inverse, 0.6), 0.01);
}

// Turn a direction a quarter turn about y and a quarter turn about x: x to -z, then to y.
// Likewise y goes to z, and z to x.
fn turned(v: vec3f) -> vec3f {
    return vec3f(v.z, v.x, v.y);
}

// Transforms every rest position by a scale along the axes, then turns and moves it.
fn moved_shape(scale: vec3f) -> array<vec3f, 5> {
    var rest = rests;
    var points = array<vec3f, 5>();
    for (var i = 0u; i < point_count; i++) {
        points[i] = turned(scale * rest[i]) + vec3f(4.0, -5.0, 6.0);
    }
    return points;
}

// A shape that only turned and moved is already in place. Stretched to twice its length and half
// its width, its volume is still 1. With a share of 1 it is in place too. At twice the size in
// every direction, the fit scales back to volume 1 around the centre, which moves from
// (1.375, 2.3125, 3.875) to twice that, turned and moved. The first point is at -0.375, -0.3125
// and -0.875 from the centre.
@expects(vec3(true))
fn test_shape_match_known_shapes() -> vec3<bool> {
    let rest_inverse = shape_match_rest_inverse_3d(sum_up(rests));
    let same = moved_shape(vec3f(1.0));
    let long = moved_shape(vec3f(2.0, 1.0, 0.5));
    let doubled = shape_match_stretchy_3d(sum_up(moved_shape(vec3f(2.0))), rest_inverse, 1.0);
    let first = turned(vec3f(2.75, 4.625, 7.75) + vec3f(-0.375, -0.3125, -0.875)) + vec3f(4.0, -5.0, 6.0);
    return vec3(
        worst_goal(shape_match_rigid_3d(sum_up(same)), same) < 3e-5,
        worst_goal(shape_match_stretchy_3d(sum_up(long), rest_inverse, 1.0), long) < 3e-5,
        approx_eq_abs_vec3f(shape_match_goal_3d(doubled, rests[0]), first, 3e-5),
    );
}

// A mirrored or flattened shape must be matched by a rotation, never by a reflection or a
// collapse. A rotation has determinant 1. The sheared group shows that other deformations
// are kept: its transform differs from the rotation.
@expects(vec4(true))
fn test_shape_match_mirrored_and_flat() -> vec4<bool> {
    let rest_inverse = shape_match_rest_inverse_3d(sum_up(rests));
    let mirrored = sum_up(moved_shape(vec3f(-1.0, 1.0, 1.0)));
    let flat = sum_up(moved_shape(vec3f(1.0, 0.0, 1.0)));
    let long = sum_up(moved_shape(vec3f(2.0, 1.0, 0.5)));
    let pressed = shape_match_stretchy_3d(flat, rest_inverse, 0.9);
    let stretched = shape_match_stretchy_3d(long, rest_inverse, 0.9);
    return vec4(
        approx_eq_abs_f32(determinant(shape_match_rigid_3d(mirrored).axes), 1.0, 1e-5),
        approx_eq_abs_f32(determinant(shape_match_stretchy_3d(mirrored, rest_inverse, 0.9).axes), 1.0, 1e-5),
        approx_eq_abs_f32(determinant(pressed.axes), 1.0, 1e-4),
        approx_eq_abs_f32(length(stretched.axes[0]), 1.9, 0.05),
    );
}

// The volume spanned by the first four points. It is 1.5 x 2 x 1 = 3 at rest and changes sign
// in a mirror image.
fn spanned_volume(positions: array<vec3f, 5>) -> f32 {
    var points = positions;
    return dot(cross(points[1] - points[0], points[2] - points[0]), points[3] - points[0]);
}

// Repeated soft pulls must bring a flattened and a mirrored shape back to the original. With
// equal times for softness and step, each pull covers half the way.
fn recover(start: array<vec3f, 5>) -> array<vec3f, 5> {
    var points = start;
    var rest = rests;
    for (var step = 0u; step < 100u; step++) {
        let pose = shape_match_rigid_3d(sum_up(points));
        for (var i = 0u; i < point_count; i++) {
            points[i] = shape_match_pull_3d(points[i], pose, rest[i], 0.01, 0.01);
        }
    }
    return points;
}

@expects(vec4(true))
fn test_shape_match_recovers() -> vec4<bool> {
    let flat = moved_shape(vec3f(1.0, 0.0, 1.0));
    let mirrored = moved_shape(vec3f(-1.0, 1.0, 1.0));
    return vec4(
        abs(spanned_volume(flat)) < 1e-4,
        approx_eq_abs_f32(spanned_volume(mirrored), -3.0, 1e-4),
        approx_eq_abs_f32(spanned_volume(recover(flat)), 3.0, 1e-3),
        approx_eq_abs_f32(spanned_volume(recover(mirrored)), 3.0, 1e-3),
    );
}

// Start 10% too large and at rest. Sizes then swing about the original with a period of
// 2 pi x 0.05 s = 0.31416 s. At 2000 steps per second, half a period is 314 steps. Damping
// leaves exp(-pi x 0.0005 / (2 x 0.05)) = 0.9844 of the swing, so the shape is then at
// 1 - 0.09844 = 0.9016 of its size. After a quarter period it passes 1.
@expects(vec2(true))
fn test_shape_match_wobble_period() -> vec2<bool> {
    const wobble_dt = 0.0005;
    var rest = rests;
    var points = array<vec3f, 5>();
    var velocities = array<vec3f, 5>();
    for (var i = 0u; i < point_count; i++) {
        points[i] = 1.1 * (rest[i] - vec3f(1.375, 2.3125, 3.875));
    }

    var quarter = 0.0;
    for (var step = 0u; step < 314u; step++) {
        var moved = points;
        for (var i = 0u; i < point_count; i++) {
            moved[i] += wobble_dt * velocities[i];
        }
        let pose = shape_match_rigid_3d(sum_up(moved));
        for (var i = 0u; i < point_count; i++) {
            let pulled = shape_match_pull_3d(moved[i], pose, rest[i], 0.05, wobble_dt);
            velocities[i] = (pulled - points[i]) / wobble_dt;
            points[i] = pulled;
        }
        if step == 156u {
            quarter = distance(points[0], points[3]) / 2.0;
        }
    }
    return vec2(
        approx_eq_abs_f32(quarter, 1.0, 0.002),
        approx_eq_abs_f32(distance(points[0], points[3]) / 2.0, 0.9016, 0.002),
    );
}

// Any selection of points must fit on its own. Without points nothing should move.
@expects(vec2(true))
fn test_shape_match_part_and_empty() -> vec2<bool> {
    var points = moved_shape(vec3f(1.0));
    var rest = rests;
    var part = ShapeSums_3d();
    for (var i = 1u; i < point_count; i++) {
        part = shape_match_add_3d(part, points[i], rest[i], 0.5);
    }

    // The point left out also lands in its place, because the shape has only moved and turned.
    let missing = shape_match_goal_3d(shape_match_rigid_3d(part), rest[0]);
    let nothing = shape_match_goal_3d(shape_match_rigid_3d(ShapeSums_3d()), vec3f(1.0, 2.0, 3.0));
    return vec2(approx_eq_abs_vec3f(missing, points[0], 5e-5), all(nothing == vec3f(1.0, 2.0, 3.0)));
}
