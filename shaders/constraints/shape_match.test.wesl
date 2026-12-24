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

// The same program kept a share of 0.6 of the best linear transform.
const stretchy_goals = array<vec3f, 5>(
    vec3f(0.51245103, 0.29458984, 0.22435365),
    vec3f(0.69558851, 1.42242798, 0.21912282),
    vec3f(-1.01694348, 0.54136947, 0.26092280),
    vec3f(0.26958536, 0.03700912, 2.19861499),
    vec3f(-0.44544066, 1.45815737, 1.23063292),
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
// its width, it is in place with a share of 1.
@expects(vec2(true))
fn test_shape_match_known_shapes() -> vec2<bool> {
    let rest_inverse = shape_match_rest_inverse_3d(sum_up(rests));
    let same = moved_shape(vec3f(1.0));
    let long = moved_shape(vec3f(2.0, 1.0, 0.5));
    return vec2(
        worst_goal(shape_match_rigid_3d(sum_up(same)), same) < 3e-5,
        worst_goal(shape_match_stretchy_3d(sum_up(long), rest_inverse, 1.0), long) < 3e-5,
    );
}

// Without softness, a single pull must move every point all the way to its place.
@expects(true)
fn test_shape_match_pull_without_softness() -> bool {
    var points = deformed;
    var rest = rests;
    var goals = rigid_goals;
    let pose = shape_match_rigid_3d(sum_up(deformed));
    var worst = 0.0;
    for (var i = 0u; i < point_count; i++) {
        worst = max(worst, distance(shape_match_pull_3d(points[i], pose, rest[i], 0.0, 0.01), goals[i]));
    }
    return worst < 2e-5;
}

// The volume spanned by the first four points. It is 1.5 x 2 x 1 = 3 at rest and changes sign
// in a mirror image.
fn spanned_volume(positions: array<vec3f, 5>) -> f32 {
    var points = positions;
    return dot(cross(points[1] - points[0], points[2] - points[0]), points[3] - points[0]);
}

// Repeated soft pulls must bring a flattened and a mirrored shape back to the original. With
// equal times for softness and step, each pull covers half the way.
fn recover(start: array<vec3f, 5>, stretch: f32) -> array<vec3f, 5> {
    var points = start;
    var rest = rests;
    let rest_inverse = shape_match_rest_inverse_3d(sum_up(rests));
    for (var step = 0u; step < 100u; step++) {
        let pose = shape_match_stretchy_3d(sum_up(points), rest_inverse, stretch);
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
        approx_eq_abs_f32(spanned_volume(recover(flat, 0.0)), 3.0, 1e-3),
        approx_eq_abs_f32(spanned_volume(recover(mirrored, 0.0)), 3.0, 1e-3),
    );
}

// The stretchy fit keeps half of the deformation, so each pull covers a quarter of the way.
@expects(vec2(true))
fn test_shape_match_stretchy_recovers() -> vec2<bool> {
    return vec2(
        approx_eq_abs_f32(spanned_volume(recover(moved_shape(vec3f(1.0, 0.0, 1.0)), 0.5)), 3.0, 1e-3),
        approx_eq_abs_f32(spanned_volume(recover(moved_shape(vec3f(-1.0, 1.0, 1.0)), 0.5)), 3.0, 1e-3),
    );
}

// Moves the shape for `steps` steps of `wobble_dt` seconds with a softness of 0.05 s. It starts
// at rest and 10% too large. Returns its size compared to the original.
fn wobble(wobble_dt: f32, steps: u32) -> f32 {
    var rest = rests;
    var points = array<vec3f, 5>();
    var velocities = array<vec3f, 5>();
    for (var i = 0u; i < point_count; i++) {
        points[i] = 1.1 * (rest[i] - vec3f(1.375, 2.3125, 3.875));
    }

    for (var step = 0u; step < steps; step++) {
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
    }
    return distance(points[0], points[3]) / 2.0;
}

// The size swings about the original with a period of 2 pi x 0.05 s = 0.31416 s. At 2000 steps
// per second it passes 1 after a quarter period, 157 steps, and is smallest after half, 314
// steps. With h = dt / softness, n steps leave (1 + h h)^(-n / 2) cos(n atan(h)) of the
// swing: -0.98442 here. At 200 steps per second, 63 steps make a full period and leave 0.73093.
@expects(vec3(true))
fn test_shape_match_wobble() -> vec3<bool> {
    return vec3(
        approx_eq_abs_f32(wobble(0.0005, 157u), 1.0, 0.0005),
        approx_eq_abs_f32(wobble(0.0005, 314u), 0.901556, 0.0005),
        approx_eq_abs_f32(wobble(0.005, 63u), 1.073093, 0.0005),
    );
}

struct Landing {
    // Largest energy during the simulation, compared to the energy at the start.
    peak: f32,
    // Smallest and final height of the cube in metres.
    lowest: f32,
    height: f32,
}

// Lands a 10 cm cube of eight points flat on the ground at 2.4 m/s, with a softness of 0.02 s
// and 240 steps per second. Contact without friction or bounce only takes energy away.
fn land(stretch: f32, steps: u32) -> Landing {
    const land_dt = 1.0 / 240.0;
    var rest = array<vec3f, 8>();
    var points = array<vec3f, 8>();
    var velocities = array<vec3f, 8>();
    var rest_sums = ShapeSums_3d();
    for (var i = 0u; i < 8u; i++) {
        rest[i] = 0.1 * (vec3f(vec3u(i, i >> 1u, i >> 2u) & vec3u(1u)) - 0.5);
        points[i] = rest[i] + vec3f(0.0, 0.05, 0.0);
        velocities[i] = vec3f(0.0, -2.4, 0.0);
        rest_sums = shape_match_add_3d(rest_sums, rest[i], rest[i], 0.01);
    }
    let rest_inverse = shape_match_rest_inverse_3d(rest_sums);

    var result = Landing(0.0, 1.0, 0.0);
    for (var step = 0u; step < steps; step++) {
        var moved = points;
        var sums = ShapeSums_3d();
        for (var i = 0u; i < 8u; i++) {
            moved[i] += land_dt * (velocities[i] + land_dt * vec3f(0.0, -9.8, 0.0));
            sums = shape_match_add_3d(sums, moved[i], rest[i], 0.01);
        }

        // Pull, then stop at the ground.
        let pose = shape_match_stretchy_3d(sums, rest_inverse, stretch);
        var energy = 0.0;
        result.height = 0.0;
        for (var i = 0u; i < 8u; i++) {
            var pulled = shape_match_pull_3d(moved[i], pose, rest[i], 0.02, land_dt);
            pulled.y = max(pulled.y, 0.0);
            velocities[i] = (pulled - points[i]) / land_dt;
            points[i] = pulled;
            energy += 0.5 * dot(velocities[i], velocities[i]) + 9.8 * pulled.y;
            result.height = max(result.height, pulled.y);
        }
        result.peak = max(result.peak, energy / (8.0 * (0.5 * 2.4 * 2.4 + 9.8 * 0.05)));
        result.lowest = min(result.lowest, result.height);
    }
    return result;
}

// The ground stops the lower half of the cube in the first step, which leaves 0.5726 of the
// energy. The upper half then squashes the cube, and the energy must never rise again. At rest
// the cube sinks into itself by 9.8 x (0.02 x 0.02 + 1/240 x 1/240) / 0.5 = 0.00818 m, because
// half its mass touches the ground.
@expects(vec3(true))
fn test_shape_match_rigid_landing() -> vec3<bool> {
    let landing = land(0.0, 720u);
    return vec3(
        landing.peak < 0.575,
        landing.lowest < 0.05,
        approx_eq_abs_f32(landing.height, 0.1 - 0.00818, 0.0001),
    );
}

// Keeping half the squash doubles the depth. It must still not add any energy.
@expects(vec3(true))
fn test_shape_match_stretchy_landing() -> vec3<bool> {
    let landing = land(0.5, 1200u);
    return vec3(
        landing.peak < 0.575,
        landing.lowest < 0.05,
        approx_eq_abs_f32(landing.height, 0.1 - 0.01636, 0.0002),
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
