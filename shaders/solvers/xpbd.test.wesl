// The multiplier change is -(value + s * multiplier) / (weight_sum + s), where s is
// compliance / dt^2. Every input below is a binary fraction, so results are exact.

import gale_physics::solvers::xpbd::{xpbd_multiplier_change_f32, xpbd_multiplier_change_vec3f};

// Rigid: -1 / 2. With weight sum 3 and compliance 0.25, s = 1 gives -1 / 4. With
// compliance 0.5, s = 2 and a running multiplier of 0.5 give -(1 + 1) / 4. With dt 0.25
// and weight sum 8, s = 8 gives -1 / 16.
@expects(vec4f(-0.5, -0.25, -0.5, -0.0625))
fn test_xpbd_multiplier_change_f32() -> vec4f {
    return vec4f(
        xpbd_multiplier_change_f32(1.0, 2.0, 0.0, 0.0, 0.5),
        xpbd_multiplier_change_f32(1.0, 3.0, 0.25, 0.0, 0.5),
        xpbd_multiplier_change_f32(1.0, 2.0, 0.5, 0.5, 0.5),
        xpbd_multiplier_change_f32(1.0, 8.0, 0.5, 0.0, 0.25),
    );
}

// The same cases on separate axes, with values 1, -2 and 0.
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

// Hold a point of inverse mass 2 to zero with compliance 0.5 and dt 0.5, starting at 1.
// The least total of inertia (x - 1)^2 / (2 * 2 * 0.25) and spring x^2 / (2 * 0.5) is at
// x = 0.5. Repeating with the running multiplier stays there. Dropping it makes the
// point move on to 0.25.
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
