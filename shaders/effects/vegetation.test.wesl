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
// an offset of (1.2, 0), a plant 2 long is sqrt(4 - 1.44) = 1.6 high.
@expects(vec2(true))
fn test_vegetation_shape_axes() -> vec2<bool> {
    let shape = vegetation_shape(vec3f(5.0, 6.0, 7.0), 2.0);
    return vec2(
        approx_eq_abs_vec3f(grass_curve(shape, vec2f(1.2, 0.0)).p2, vec3f(6.2, 7.6, 7.0), 1e-5),
        approx_eq_abs_vec3f(grass_curve(shape, vec2f(0.0, 1.2)).p2, vec3f(5.0, 7.6, 8.2), 1e-5),
    );
}

// Upright plants cover 1 - 0.40600585 = 0.59399415 of the way to the lean in half a second.
// With recovery, the lean halves in that time, because the rate is 2 ln(2). The plants aim
// for its value in the middle of the step, 1 / sqrt(2) of the start.
@expects(vec3(true))
fn test_vegetation_step_moves_to_lean() -> vec3<bool> {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    let start = VegetationCell(still, vec2f(0.3, -0.2));
    let steady = vegetation_step(shape, start, vec3f(0.0), spring, 0.0, 0.5);
    let fading = vegetation_step(shape, start, vec3f(0.0), spring, 1.38629436, 0.5);
    return vec3(
        approx_eq_abs_vec2f(steady.sway.position, vec2f(0.178198245, -0.11879883), 1e-6),
        approx_eq_abs_vec2f(fading.sway.position, vec2f(0.12600519, -0.08400346), 1e-6),
        approx_eq_abs_vec2f(fading.lean, vec2f(0.15, -0.1), 1e-6),
    );
}

// While the lean fades at a rate of 4 (the same as omega), a plant that starts on it lags
// behind: x = 0.5 * (1 + w t + (w t)^2 / 2) * exp(-w t). After one second w t = 4 and
// x = 0.5 * 13 * exp(-4) = 0.11905. Steps of 1/20 s come close.
@expects(true)
fn test_vegetation_step_follows_fading_lean() -> bool {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    var cell = VegetationCell(SpringState_vec2f(vec2f(0.5, 0.0), vec2f(0.0)), vec2f(0.5, 0.0));
    for (var i = 0u; i < 20u; i++) {
        cell = vegetation_step(shape, cell, vec3f(0.0), spring, 4.0, 0.05);
    }
    return approx_eq_abs_vec2f(cell.sway.position, vec2f(0.11905, 0.0), 5e-4);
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

// A wall lies 0.25 deep in the resting plant's tip, plus a radius of 0.05. Clearing it takes
// the lean from 0.1 to 0.4 along x. A rate of 8 ln(2) for a quarter of a second covers 3/4 of
// that. The other axis and the swing stay the same, and so does the lean 0.06 away from the
// wall.
@expects(vec3(true))
fn test_vegetation_trample() -> vec3<bool> {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    let start = VegetationCell(SpringState_vec2f(vec2f(0.7, 0.2), vec2f(3.0, 5.0)), vec2f(0.1, 0.6));
    let wall = SurfaceSample_3d(-0.25, vec3f(1.0, 0.0, 0.0), vec3f(9.0));
    let cell = vegetation_trample(shape, start, 1.0, 0.05, wall, 5.54517744, 0.25);
    let clear = SurfaceSample_3d(0.06, vec3f(1.0, 0.0, 0.0), vec3f(9.0));
    return vec3(
        approx_eq_abs_vec2f(cell.lean, vec2f(0.325, 0.6), 1e-6),
        all(cell.sway.position == vec2f(0.7, 0.2)) && all(cell.sway.velocity == vec2f(3.0, 5.0)),
        all(vegetation_trample(shape, start, 1.0, 0.05, clear, 5.0, 0.25).lean == vec2f(0.1, 0.6)),
    );
}

// Without contact the lean stays exactly the same, even past the bend limit of 0.95. Here it
// is 0.968 long.
@expects(true)
fn test_vegetation_trample_without_contact() -> bool {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    let lean = vec2f(0.6, 0.76);
    let clear = SurfaceSample_3d(0.06, vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    let cell = vegetation_trample(shape, VegetationCell(still, lean), 1.0, 0.05, clear, 1.0, 1.0);
    return all(bitcast<vec2u>(cell.lean) == bitcast<vec2u>(lean));
}

// The middle of the plant, t = 0.5, moves a quarter as far as the tip. Clearing 0.1 there
// takes a lean of 0.4. An object that would need more than the bend limit stops at 0.95.
@expects(vec2(true))
fn test_vegetation_trample_middle_and_limit() -> vec2<bool> {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    let start = VegetationCell(still, vec2f(0.0));
    let shallow = SurfaceSample_3d(-0.1, vec3f(0.0, 0.0, 1.0), vec3f(0.0));
    let deep = SurfaceSample_3d(-3.0, vec3f(0.0, 0.0, 1.0), vec3f(0.0));
    return vec2(
        approx_eq_abs_vec2f(vegetation_trample(shape, start, 0.5, 0.0, shallow, 100.0, 1.0).lean, vec2f(0.0, 0.4), 1e-6),
        approx_eq_abs_vec2f(vegetation_trample(shape, start, 1.0, 0.0, deep, 100.0, 1.0).lean, vec2f(0.0, 0.95), 1e-6),
    );
}

// Wind along x bends the plant by 3.2 / 4^2 = 0.2, while a still wall holds it at 0.3 along
// z. After 3 s only the wall may have left a lean: 0.3 along z and none along x.
@expects(vec3(true))
fn test_vegetation_trample_ignores_wind() -> vec3<bool> {
    let shape = vegetation_shape(vec3f(0.0), 1.0);
    let dt = 1.0 / 64.0;
    var cell = VegetationCell(still, vec2f(0.0));
    for (var i = 0u; i < 192u; i++) {
        cell = vegetation_step(shape, cell, vec3f(3.2, 0.0, 0.0), spring, 0.0, dt);
        let tip = grass_curve(shape, cell.sway.position).p2;
        let wall = SurfaceSample_3d(tip.z - 0.3, vec3f(0.0, 0.0, 1.0), vec3f(0.0));
        cell.sway = grass_contact(shape, cell.sway, 1.0, 0.0, wall, GrassContactLimits(0.3, 10.0));
        let rest = grass_curve(shape, cell.lean).p2;
        let rest_wall = SurfaceSample_3d(rest.z - 0.3, vec3f(0.0, 0.0, 1.0), vec3f(0.0));
        cell = vegetation_trample(shape, cell, 1.0, 0.0, rest_wall, 4.0, dt);
    }
    return vec3(abs(cell.sway.position.x - 0.2) < 2e-3, abs(cell.lean.x) < 1e-6, abs(cell.lean.y - 0.3) < 2e-3);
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

// A plant that grows at right angles to a slope of 30 degrees. Its side runs up the slope,
// along (0.866, 0.5, 0). A level bend of 0.8 along x becomes 0.8 * 0.8660254 along it, and a
// bend along z stays the same.
@expects(true)
fn test_vegetation_bend_on_slope() -> bool {
    let shape = GrassShape(vec3f(0.0), 1.0, vec3f(0.8660254, 0.5, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(-0.5, 0.8660254, 0.0));
    return approx_eq_abs_vec2f(vegetation_bend(shape, vec2f(0.8, 0.3), 1.0), vec2f(0.69282032, 0.3), 1e-6);
}

// A wall moves along x at 1 unit per second and pushes the plant ahead of it for half a
// second, to x = 0.5. Its normal is horizontal, so the tip follows it exactly.
//
// With trampling at a rate of 6, the lean chases a bend that grows as t, and ends at
// 0.5 - (1 - exp(-3)) / 6 = 0.342. Steps of 1/64 s add 0.007. The plant stays there after
// the wall is gone, and then recovers. Without trampling, it stands up at once.
@expects(vec4(true))
fn test_vegetation_path() -> vec4<bool> {
    let trampled = push_and_release(6.0);
    let untouched = push_and_release(0.0);
    return vec4(
        abs(trampled.x - 0.5) < 1e-3 && abs(untouched.x - 0.5) < 1e-3,
        abs(trampled.y - 0.349) < 2e-3,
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
        let rest = grass_curve(shape, cell.lean).p2;
        let rest_wall = SurfaceSample_3d(rest.x - f32(i) * dt, vec3f(1.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0));
        cell = vegetation_trample(shape, cell, 1.0, 0.0, rest_wall, rate, dt);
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
