// The multiplier change is -(value + s * multiplier) / (weight_sum + s), where s is
// compliance / dt^2. Every input below is a binary fraction, so results are exact.

import gale_physics::solvers::xpbd::{xpbd_multiplier_change_f32, xpbd_multiplier_change_vec3f};

// A rigid constraint gives -1 / 2. At weight sum 3 and compliance 0.25, s = 1
// gives -1 / 4. Raising compliance to 0.5 gives s = 2. With weight sum 2 and
// running multiplier 0.5 the change is -(1 + 1) / 4. At dt = 0.25 and weight
// sum 8, s = 8 gives -1 / 16.
@expects(vec4f(-0.5, -0.25, -0.5, -0.0625))
fn test_xpbd_multiplier_change_f32() -> vec4f {
    return vec4f(
        xpbd_multiplier_change_f32(1.0, 2.0, 0.0, 0.0, 0.5),
        xpbd_multiplier_change_f32(1.0, 3.0, 0.25, 0.0, 0.5),
        xpbd_multiplier_change_f32(1.0, 2.0, 0.5, 0.5, 0.5),
        xpbd_multiplier_change_f32(1.0, 8.0, 0.5, 0.0, 0.25),
    );
}

// Apply the first three cases independently to axis values 1, -2 and 0. In the
// third case the running multipliers are 0.5, 0 and 1, so even the axis with
// zero error needs a change of -2 / 4.
@expects(vec3(true))
fn test_xpbd_multiplier_change_vec3f() -> vec3<bool> {
    let value = vec3f(1.0, -2.0, 0.0);
    return vec3(
        all(xpbd_multiplier_change_vec3f(value, 2.0, 0.0, vec3f(0.0), 0.5) == vec3f(-0.5, 1.0, 0.0)),
        all(xpbd_multiplier_change_vec3f(value, 3.0, 0.25, vec3f(0.0), 0.5) == vec3f(-0.25, 0.5, 0.0)),
        all(xpbd_multiplier_change_vec3f(value, 2.0, 0.5, vec3f(0.5, 0.0, 1.0), 0.5) == vec3f(-0.5, 0.5, -0.5)),
    );
}

// With every point pinned, rigid and soft constraints both leave the multiplier alone.
@expects(vec4(true))
fn test_xpbd_multiplier_change_when_nothing_can_move() -> vec4<bool> {
    return vec4(
        xpbd_multiplier_change_f32(3.0, 0.0, 0.0, 0.0, 0.5) == 0.0,
        xpbd_multiplier_change_f32(3.0, 0.0, 0.5, 1.0, 0.5) == 0.0,
        all(xpbd_multiplier_change_vec3f(vec3f(3.0), 0.0, 0.0, vec3f(0.0), 0.5) == vec3f(0.0)),
        all(xpbd_multiplier_change_vec3f(vec3f(3.0), 0.0, 0.5, vec3f(1.0), 0.5) == vec3f(0.0)),
    );
}

// Pull a point from x = 1 towards zero with inverse mass 2, compliance 0.5 and
// dt = 0.5. The inertia term (x - 1)^2 / (2 * 2 * 0.25) plus spring energy x^2
// / (2 * 0.5) is smallest at x = 0.5. Keeping the accumulated multiplier must
// hold that position on later solves. Resetting
// it moves the point again to 0.25.
@expects(vec3f(0.5, 0.5, 0.25))
fn test_xpbd_repeats_need_running_multiplier() -> vec3f {
    var x = 1.0;
    var multiplier = 0.0;
    var first = 0.0;
    for (var i = 0; i < 4; i++) {
        let change = xpbd_multiplier_change_f32(x, 2.0, 0.5, multiplier, 0.5);
        multiplier += change;
        x += 2.0 * change;
        if i == 0 {
            first = x;
        }
    }
    let dropped = first + 2.0 * xpbd_multiplier_change_f32(first, 2.0, 0.5, 0.0, 0.5);
    return vec3f(first, x, dropped);
}
