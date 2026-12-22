// Expected values come from the exact solution for a critically damped spring. Released at
// rest a distance d from its balance point, it is still d * (1 + w t) * exp(-w t) away after
// t seconds. For w t = 2 that is 3 * exp(-2) = 0.40600585 of d.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::spring::SpringParams;
import gale_physics::effects::grass::{GrassContactLimits, GrassShape, grass_contact, grass_curve};
import gale_physics::effects::vegetation::{
    VegetationCell,
    vegetation_bend,
    vegetation_shape,
    vegetation_step,
    vegetation_trample
};
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec2f, approx_eq_abs_vec3f};

const spring = SpringParams(4.0, 1.0);
const still = SpringState_vec2f(vec2f(0.0), vec2f(0.0));

// The x axis of the grid must match the world's x axis, and its y axis the world's z axis. At
// an offset of (0.6, 0), a plant 1 long is sqrt(1 - 0.36) = 0.8 high.
@expects(vec2(true))
fn test_vegetation_shape_axes() -> vec2<bool> {
    let shape = vegetation_shape(vec3f(5.0, 6.0, 7.0), 1.0);
    return vec2(
        approx_eq_abs_vec3f(grass_curve(shape, vec2f(0.6, 0.0)).p2, vec3f(5.6, 6.8, 7.0), 1e-5),
        approx_eq_abs_vec3f(grass_curve(shape, vec2f(0.0, 0.6)).p2, vec3f(5.0, 6.8, 7.6), 1e-5),
    );
}

// Upright plants with a lean of (0.3, -0.2) cover 1 - 0.40600585 = 0.59399415 of the way in
// half a second. The lean itself halves, because the recovery rate is 2 ln(2).
@expects(vec2(true))
fn test_vegetation_step_moves_to_lean() -> vec2<bool> {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    let cell = vegetation_step(shape, VegetationCell(still, vec2f(0.3, -0.2)), vec3f(0.0), spring, 1.38629436, 0.5);
    return vec2(
        approx_eq_abs_vec2f(cell.sway.position, vec2f(0.178198245, -0.11879883), 1e-6),
        approx_eq_abs_vec2f(cell.lean, vec2f(0.15, -0.1), 1e-6),
    );
}

// Wind along z adds 1.6 / 4^2 = 0.1 to the balance point. Starting there, nothing moves.
// Acceleration along y has no effect.
@expects(vec2(true))
fn test_vegetation_step_adds_wind_to_lean() -> vec2<bool> {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    let start = VegetationCell(SpringState_vec2f(vec2f(0.3, -0.1), vec2f(0.0)), vec2f(0.3, -0.2));
    let cell = vegetation_step(shape, start, vec3f(0.0, 50.0, 1.6), spring, 0.0, 0.5);
    return vec2(
        approx_eq_abs_vec2f(cell.sway.position, vec2f(0.3, -0.1), 1e-6),
        approx_eq_abs_vec2f(cell.sway.velocity, vec2f(0.0), 1e-5) && all(cell.lean == vec2f(0.3, -0.2)),
    );
}

// The lean and the wind together ask for an offset of 0.9 + 0.5. The tip stops at 0.95.
@expects(true)
fn test_vegetation_step_limits_total_bend() -> bool {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    let cell = vegetation_step(shape, VegetationCell(still, vec2f(0.9, 0.0)), vec3f(8.0, 0.0, 0.0), spring, 0.0, 10.0);
    return approx_eq_abs_vec2f(cell.sway.position, vec2f(0.95, 0.0), 1e-6);
}

// A rate of 8 ln(2) for a quarter of a second closes 3/4 of the gap between the lean and the
// current bend, and leaves the motion alone.
@expects(vec3(true))
fn test_vegetation_trample() -> vec3<bool> {
    let start = VegetationCell(SpringState_vec2f(vec2f(0.4, 0.2), vec2f(3.0, 5.0)), vec2f(0.0, 0.6));
    let cell = vegetation_trample(start, 5.54517744, 0.25);
    return vec3(
        approx_eq_abs_vec2f(cell.lean, vec2f(0.3, 0.3), 1e-6),
        all(cell.sway.position == vec2f(0.4, 0.2)),
        all(cell.sway.velocity == vec2f(3.0, 5.0)),
    );
}

// The grid's plants are 2 long and bend by 0.6 along x and 0.8 along z. A plant 0.5 long
// bends a quarter as far: (0.15, 0.2). Its side points along z and its forward along -x. The
// tip must end up in the same direction in the world.
@expects(vec2(true))
fn test_vegetation_bend_turns_and_scales() -> vec2<bool> {
    let shape = GrassShape(vec3f(0.0), 0.5, vec3f(0.0, 0.0, 1.0), vec3f(-1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0));
    let offset = vegetation_bend(shape, vec2f(0.6, 0.8), 2.0);
    let tip = grass_curve(shape, offset).p2;
    return vec2(
        approx_eq_abs_vec2f(offset, vec2f(0.2, -0.15), 1e-6),
        approx_eq_abs_vec2f(tip.xz, vec2f(0.15, 0.2), 1e-6),
    );
}

// A wall moves along x at 1 unit per second and pushes the plant ahead of it for half a
// second, to x = 0.5. Its normal is horizontal, so the tip follows it exactly. With trampling
// the plant stays down after the wall is gone, and then recovers. Without it, the plant
// stands up at once.
@expects(vec4(true))
fn test_vegetation_path() -> vec4<bool> {
    let trampled = push_and_release(6.0);
    let untouched = push_and_release(0.0);
    return vec4(
        abs(trampled.x - 0.5) < 1e-3 && abs(untouched.x - 0.5) < 1e-3,
        trampled.y > 0.25,
        abs(untouched.y) < 1e-3,
        abs(trampled.z) < 1e-3,
    );
}

// Returns the bend at the end of the push, 5 seconds later without recovery, and 5 seconds
// after that with fast recovery.
fn push_and_release(rate: f32) -> vec3f {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    let dt = 1.0 / 64.0;
    var cell = VegetationCell(still, vec2f(0.0));
    for (var i = 1u; i <= 32u; i++) {
        cell = vegetation_step(shape, cell, vec3f(0.0), spring, 0.0, dt);
        let tip = grass_curve(shape, cell.sway.position).p2;
        let wall = SurfaceSample_3d(tip.x - f32(i) * dt, vec3f(1.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0));
        cell.sway = grass_contact(shape, cell.sway, 1.0, 0.0, wall, GrassContactLimits(0.2, 10.0));
        cell = vegetation_trample(cell, rate, dt);
    }
    let pushed = cell.sway.position.x;
    for (var i = 0u; i < 320u; i++) {
        cell = vegetation_step(shape, cell, vec3f(0.0), spring, 0.0, dt);
    }
    let rested = cell.sway.position.x;
    for (var i = 0u; i < 320u; i++) {
        cell = vegetation_step(shape, cell, vec3f(0.0), spring, 3.0, dt);
    }
    return vec3f(pushed, rested, cell.sway.position.x);
}
