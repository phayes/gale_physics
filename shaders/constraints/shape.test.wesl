// Unless stated otherwise, the parent segment points up at rest and the child
// extends one unit along x from the parent's tip.

import gale_physics::constraints::bend::PointTriple_3d;
import gale_physics::constraints::shape::{
    ShapeRest_3d,
    shape_energy_3d,
    shape_error_3d,
    shape_xpbd_3d
};
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;

const tolerance = 1e-6;

fn side_twig() -> ShapeRest_3d {
    return ShapeRest_3d(vec3f(0.0, 2.0, 0.0), vec3f(1.0, 0.0, 0.0));
}

fn same(points: PointTriple_3d, a: vec3f, b: vec3f, c: vec3f) -> bool {
    return approx_eq_abs_vec3f(points.a, a, tolerance) && approx_eq_abs_vec3f(points.b, b, tolerance)
        && approx_eq_abs_vec3f(points.c, c, tolerance);
}

// Returns the child's expected offset from `b` for a parent segment with
// displacement `parent`.
fn child_place(parent: vec3f) -> vec3f {
    let points = PointTriple_3d(vec3f(1.0), vec3f(1.0) + parent, vec3f(1.0) + parent);
    return -shape_error_3d(points, side_twig());
}

// With the parent upright, the child points along x. A quarter turn towards x
// points the child down. Tilting the parent towards z leaves the child
// unchanged. Beyond a quarter turn, parent direction (0.6, -0.8, 0) gives child
// direction (-0.8, -0.6, 0). Segment lengths do not affect the turn.
@expects(vec4(true))
fn test_shape_error_follows_parent() -> vec4<bool> {
    return vec4(
        approx_eq_abs_vec3f(child_place(vec3f(0.0, 3.0, 0.0)), vec3f(1.0, 0.0, 0.0), tolerance),
        approx_eq_abs_vec3f(child_place(vec3f(3.0, 0.0, 0.0)), vec3f(0.0, -1.0, 0.0), tolerance),
        approx_eq_abs_vec3f(child_place(vec3f(0.0, 0.0, 3.0)), vec3f(1.0, 0.0, 0.0), tolerance),
        approx_eq_abs_vec3f(child_place(vec3f(1.2, -1.6, 0.0)), vec3f(-0.8, -0.6, 0.0), tolerance),
    );
}

// A parent of length 2^-50 along x still turns the child. At 2^-52 its direction is lost,
// and the child belongs at its unrotated offset. The same holds for a missing rest
// direction. None of these may move points that are already in place.
@expects(vec3(true))
fn test_shape_error_direction_cutoff() -> vec3<bool> {
    let near = PointTriple_3d(vec3f(0.0), vec3f(8.881784197001252e-16, 0.0, 0.0), vec3f(0.0));
    let nearer = PointTriple_3d(vec3f(0.0), vec3f(2.220446049250313e-16, 0.0, 0.0), vec3f(1.0, 0.0, 0.0));
    let missing = PointTriple_3d(vec3f(0.0), vec3f(3.0, 0.0, 0.0), vec3f(4.0, 0.0, 0.0));
    let missing_rest = ShapeRest_3d(vec3f(0.0), vec3f(1.0, 0.0, 0.0));
    let kept = shape_xpbd_3d(missing, vec3f(1.0), missing_rest, 0.0, 0.5);
    return vec3(
        approx_eq_abs_vec3f(shape_error_3d(near, side_twig()), vec3f(0.0, 1.0, 0.0), tolerance),
        all(abs(shape_error_3d(nearer, side_twig())) <= vec3f(1e-15)),
        all(kept.a == missing.a) && all(kept.b == missing.b) && all(kept.c == missing.c),
    );
}

// The child's end is at (1, 2, 0) but belongs at (1, 1, 0), so the error is (0, 1, 0). With
// compliance 0.25 that stores 1 / 0.5 = 2.
fn raised_twig() -> PointTriple_3d {
    return PointTriple_3d(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(1.0, 2.0, 0.0));
}

@expects(true)
fn test_shape_energy() -> bool {
    return abs(shape_energy_3d(raised_twig(), side_twig(), 0.25) - 2.0) <= 1e-5;
}

// The parent and child have equal lengths, so raising the child by a small s
// changes the error as much as tilting the parent's top by s along x. The error
// gradients at a, b and c are (-1, 0, 0), (1, -1, 0) and (0, 1, 0). For unit
// masses their squared lengths give weight 1 + 2 + 1 = 4. A rigid solve moves
// each point by -1/4 of its gradient. Compliance 1 at dt = 0.5 adds 4 to the
// denominator, halving each move.
@expects(vec2(true))
fn test_shape_xpbd_side_twig() -> vec2<bool> {
    let rigid = shape_xpbd_3d(raised_twig(), vec3f(1.0), side_twig(), 0.0, 0.5);
    let soft = shape_xpbd_3d(raised_twig(), vec3f(1.0), side_twig(), 1.0, 0.5);
    return vec2(
        same(rigid, vec3f(0.25, 0.0, 0.0), vec3f(-0.25, 1.25, 0.0), vec3f(1.0, 1.75, 0.0)),
        same(soft, vec3f(0.125, 0.0, 0.0), vec3f(-0.125, 1.125, 0.0), vec3f(1.0, 1.875, 0.0)),
    );
}

// A bent parent, a child with offsets on every axis and unequal masses. The expected
// positions come from a double-precision program that found the gradients by finite
// differences of the error's length.
@expects(vec2(true))
fn test_shape_xpbd_general() -> vec2<bool> {
    let points = PointTriple_3d(vec3f(0.0), vec3f(1.0, 1.0, 0.5), vec3f(2.0, 0.5, 1.5));
    let inverse_masses = vec3f(0.5, 1.0, 2.0);
    let rest = ShapeRest_3d(vec3f(0.0, 2.0, 0.0), vec3f(1.0, 0.5, -0.5));
    return vec2(
        same(
            shape_xpbd_3d(points, inverse_masses, rest, 0.0, 0.5),
            vec3f(-0.0032059, 0.014312, -0.0222122),
            vec3f(0.9651933, 0.8683297, 0.9875234),
            vec3f(2.082437, 0.7060926, 0.6138019),
        ),
        same(
            shape_xpbd_3d(points, inverse_masses, rest, 1.0, 0.5),
            vec3f(-0.0014334, 0.0063991, -0.0099314),
            vec3f(0.9844373, 0.9411281, 0.7179796),
            vec3f(2.0368589, 0.5921473, 1.1037666),
        ),
    );
}

// With only `c` free, it moves all the way to its place. With only `a` free, the weight is
// 1, so it moves by one along x. Pinned points never change.
@expects(vec3(true))
fn test_shape_xpbd_pinned() -> vec3<bool> {
    let points = raised_twig();
    let child = shape_xpbd_3d(points, vec3f(0.0, 0.0, 3.0), side_twig(), 0.0, 0.5);
    let start = shape_xpbd_3d(points, vec3f(3.0, 0.0, 0.0), side_twig(), 0.0, 0.5);
    let none = shape_xpbd_3d(points, vec3f(0.0), side_twig(), 0.5, 0.5);
    return vec3(
        all(child.a == points.a) && all(child.b == points.b)
            && approx_eq_abs_vec3f(child.c, vec3f(1.0, 1.0, 0.0), tolerance),
        approx_eq_abs_vec3f(start.a, vec3f(1.0, 0.0, 0.0), tolerance) && all(start.b == points.b)
            && all(start.c == points.c),
        all(none.a == points.a) && all(none.b == points.b) && all(none.c == points.c),
    );
}

// Only `a` can move, and moving it barely changes the error. Its gradient is
// about 1/1024, so a rigid solve would move it 1024 units. Limit the move along
// x to the parent's length of 1. The same limit must hold for mass 2^50 and
// child length 2^-35, even though the uncapped multiplier would overflow f32.
@expects(vec2(true))
fn test_shape_xpbd_limits_turn() -> vec2<bool> {
    let points = PointTriple_3d(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(2.0, 1.0009765625, 0.0));
    let moved = shape_xpbd_3d(points, vec3f(1.0, 0.0, 0.0), side_twig(), 0.0, 1.0);

    let heavy_points = PointTriple_3d(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 1025.0, 0.0));
    let tiny_child = ShapeRest_3d(vec3f(0.0, 1.0, 0.0), vec3f(2.9103830456733704e-11, 0.0, 0.0));
    let heavy = shape_xpbd_3d(heavy_points, vec3f(8.881784197001252e-16, 0.0, 0.0), tiny_child, 0.0, 1.0);
    return vec2(
        approx_eq_abs_vec3f(moved.a, vec3f(1.0, 0.0, 0.0), tolerance) && all(moved.b == points.b)
            && all(moved.c == points.c),
        abs(length(heavy.a) - 1.0) <= tolerance,
    );
}

// The parent points almost opposite its rest direction, about 0.0001 or 0.1
// radians off. The child's error must start above 0.5 and fall to at most 1e-3
// in 60 rigid solves. Every point must stay within
// 4 units of the origin throughout.
@expects(vec2(true))
fn test_shape_xpbd_folded_back() -> vec2<bool> {
    var ok = vec2(false);
    for (var i = 0; i < 2; i++) {
        let lean = select(1e-4, 0.1, i == 1);
        var points = PointTriple_3d(vec3f(0.0), vec3f(lean, -1.0, 0.0), vec3f(0.5, -0.5, 0.7));
        let before = length(shape_error_3d(points, side_twig()));
        var furthest = 0.0;
        for (var solve = 0; solve < 60; solve++) {
            points = shape_xpbd_3d(points, vec3f(1.0), side_twig(), 0.0, 0.5);
            furthest = max(furthest, max(length(points.a), max(length(points.b), length(points.c))));
        }
        let after = length(shape_error_3d(points, side_twig()));
        ok[i] = before > 0.5 && after <= 1e-3 && furthest < 4.0;
    }
    return ok;
}

// The twig folds back along a stem with a fixed root. Without a force from the
// twig back onto the stem, oscillations would grow even in still air. Push both
// free points at 1 unit per second. They must move and then settle into the
// original shape within 4 s without drag.
@expects(vec2(true))
fn test_shape_drooping_twig_settles() -> vec2<bool> {
    let dt = 1.0 / 600.0;
    let below = vec3f(0.0, -0.1, 0.0);
    let root = vec3f(0.0);
    let stem_rest = vec3f(0.0, 0.1, 0.0);
    let twig_rest = vec3f(0.1, -0.2, 0.0);
    var stem = stem_rest;
    var twig = stem_rest + twig_rest;
    var stem_velocity = vec3f(0.6, 0.0, 0.8);
    var twig_velocity = vec3f(0.0, 0.8, -0.6);
    var peak = 0.0;
    var late = 0.0;
    for (var i = 0; i < 2400; i++) {
        // Solve the stem against a fixed point below the root, then the twig.
        var points = PointTriple_3d(below, root, stem + stem_velocity * dt);
        points = shape_xpbd_3d(points, vec3f(0.0, 0.0, 100.0), ShapeRest_3d(stem_rest, stem_rest), 0.001, dt);
        points = PointTriple_3d(root, points.c, twig + twig_velocity * dt);
        points = shape_xpbd_3d(points, vec3f(0.0, 100.0, 100.0), ShapeRest_3d(stem_rest, twig_rest), 0.001, dt);

        stem_velocity = (points.b - stem) / dt;
        twig_velocity = (points.c - twig) / dt;
        stem = points.b;
        twig = points.c;
        let displaced = max(distance(stem, stem_rest), distance(twig, stem_rest + twig_rest));
        peak = max(peak, displaced);
        if i >= 2160 {
            late = max(late, displaced);
        }
    }
    return vec2(peak > 1e-3 && peak < 0.05, late <= 1e-5);
}
