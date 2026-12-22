// Bend the middle point 1 below its neighbours along y and 2 along z, so the error
// a - 2b + c is (0, 2, 4) and its squared length is 20.

import gale_physics::constraints::bend::{
    PointTriple_3d,
    bend_energy_3d,
    bend_error_3d,
    bend_xpbd_3d
};
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;

const tolerance = 1e-6;

fn bent() -> PointTriple_3d {
    return PointTriple_3d(vec3f(-1.0, 1.0, 2.0), vec3f(0.0), vec3f(1.0, 1.0, 2.0));
}

fn same(points: PointTriple_3d, a: vec3f, b: vec3f, c: vec3f) -> bool {
    return approx_eq_abs_vec3f(points.a, a, tolerance) && approx_eq_abs_vec3f(points.b, b, tolerance)
        && approx_eq_abs_vec3f(points.c, c, tolerance);
}

// A straight, evenly spaced strand has no error in any direction. With compliance 0.25
// the bent one stores 20 / 0.5 = 40.
@expects(vec3(true))
fn test_bend_error_and_energy() -> vec3<bool> {
    let straight = PointTriple_3d(vec3f(1.0, 2.0, 3.0), vec3f(2.0, 4.0, 6.0), vec3f(3.0, 6.0, 9.0));
    return vec3(
        all(bend_error_3d(bent()) == vec3f(0.0, 2.0, 4.0)),
        all(bend_error_3d(straight) == vec3f(0.0)),
        abs(bend_energy_3d(bent(), 0.25) - 40.0) <= 1e-4,
    );
}

// Rigid. Equal masses have weight 1 + 4 + 1 = 6, so the change is -1/6 of the error: the
// ends move by -1/6 and the middle by 2/6 of it, and all meet at y = 2/3. A middle point
// of twice the mass has weight 1 + 2 + 1 = 4 and they meet at y = 1/2.
@expects(vec2(true))
fn test_bend_xpbd_rigid() -> vec2<bool> {
    let even = 2.0 / 3.0;
    return vec2(
        same(
            bend_xpbd_3d(bent(), vec3f(1.0), 0.0, 0.5),
            vec3f(-1.0, even, 2.0 * even),
            vec3f(0.0, even, 2.0 * even),
            vec3f(1.0, even, 2.0 * even),
        ),
        same(
            bend_xpbd_3d(bent(), vec3f(1.0, 0.5, 1.0), 0.0, 0.5),
            vec3f(-1.0, 0.5, 1.0),
            vec3f(0.0, 0.5, 1.0),
            vec3f(1.0, 0.5, 1.0),
        ),
    );
}

// Inverse masses 1, 0.5 and 3 have weight 1 + 2 + 3 = 6. Compliance 0.5 with dt 0.5 adds
// 2, so the change is -1/8 of the error, or (0, -0.25, -0.5). The points move by 1, -1
// and 3 times that.
@expects(true)
fn test_bend_xpbd_compliant() -> bool {
    return same(
        bend_xpbd_3d(bent(), vec3f(1.0, 0.5, 3.0), 0.5, 0.5),
        vec3f(-1.0, 0.75, 1.5),
        vec3f(0.0, 0.25, 0.5),
        vec3f(1.0, 0.25, 0.5),
    );
}

// With pinned ends the middle moves all the way. With a pinned middle and one pinned end,
// the free end moves to the opposite side of the middle. Pinned points never change.
@expects(vec3(true))
fn test_bend_xpbd_pinned() -> vec3<bool> {
    let points = bent();
    let middle = bend_xpbd_3d(points, vec3f(0.0, 1.0, 0.0), 0.0, 0.5);
    let end = bend_xpbd_3d(points, vec3f(0.0, 0.0, 1.0), 0.0, 0.5);
    let none = bend_xpbd_3d(points, vec3f(0.0), 0.5, 0.5);
    return vec3(
        all(middle.a == points.a) && approx_eq_abs_vec3f(middle.b, vec3f(0.0, 1.0, 2.0), tolerance)
            && all(middle.c == points.c),
        all(end.a == points.a) && all(end.b == points.b)
            && approx_eq_abs_vec3f(end.c, vec3f(1.0, -1.0, -2.0), tolerance),
        all(none.a == points.a) && all(none.b == points.b) && all(none.c == points.c),
    );
}
