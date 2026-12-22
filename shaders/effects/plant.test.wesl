// The stem extends 2 units along its parent's y axis. A quarter turn about z
// maps x to y and y to -x, so the resting stem points along -x in the scene.

import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d};
import gale_physics::dynamics::spring::SpringParams;
import gale_physics::effects::plant::{
    PlantContactLimits,
    PlantStem,
    plant_contact,
    plant_limit,
    plant_step
};
import nibe_gpu::animation::spring::SpringState_vec3f;
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;
import nibe_gpu::sdf::gradient::sdf_capsule_grad_3d;

const parent = vec4f(0.0, 0.0, 0.70710678, 0.70710678);
const upright = vec4f(0.0, 0.0, 0.0, 1.0);
const stem = PlantStem(vec3f(0.0, 1.0, 0.0), 2.0, 1.25);
const no_limits = PlantContactLimits(1.5, 1000.0);

// Returns the offset from the base at fraction `t` along the stem, in the
// parent's coordinates. Use Rodrigues' rotation formula
// to rotate the y axis by `bend`.
fn point_at(bend: vec3f, t: f32) -> vec3f {
    let y = vec3f(0.0, 1.0, 0.0);
    let angle = length(bend);
    if angle == 0.0 {
        return 2.0 * t * y;
    }
    let axis = bend / angle;
    return 2.0 * t * (y * cos(angle) + cross(axis, y) * sin(angle) + axis * axis.y * (1.0 - cos(angle)));
}

// Turns a vector from the parent's frame into the scene.
fn to_scene(v: vec3f) -> vec3f {
    return vec3f(-v.y, v.x, v.z);
}

// A push of (-100, 8, 0) in the scene becomes (8, 100, 0) in the parent's
// coordinates. Only the sideways component of 8 bends the stem. It gives
// angular acceleration 8 / 2 = 4 from y towards x, around -z. With omega = 2
// the spring balances the push at 4 / 4 = 1 radian.
@expects(vec2(true))
fn test_plant_step_settles_in_wind() -> vec2<bool> {
    var state = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    for (var i = 0u; i < 1200u; i++) {
        state = plant_step(stem, state, parent, vec3f(-100.0, 8.0, 0.0), SpringParams(2.0, 0.5), 1.0 / 60.0);
    }
    return vec2(
        approx_eq_abs_vec3f(state.position, vec3f(0.0, 0.0, -1.0), 1e-3),
        approx_eq_abs_vec3f(state.velocity, vec3f(0.0), 1e-3),
    );
}

// Without a step, only the limit applies. (1.5, 0, 2) has length 2.5, so it shortens to
// 1.25 (0.6, 0, 0.8). The outward part of (5, 0, 0) is 3, which leaves (5, 0, 0) - 3 (0.6, 0,
// 0.8). Inward velocity and states below the limit do not change.
@expects(vec4(true))
fn test_plant_limit() -> vec4<bool> {
    let outward = SpringState_vec3f(vec3f(1.5, 0.0, 2.0), vec3f(5.0, 0.0, 0.0));
    let limited = plant_limit(stem, outward);
    let stepped = plant_step(stem, outward, parent, vec3f(9.0), SpringParams(2.0, 0.5), 0.0);
    let inward = plant_limit(stem, SpringState_vec3f(vec3f(1.5, 0.0, 2.0), vec3f(-5.0, 0.0, 0.0)));
    let within = plant_limit(stem, SpringState_vec3f(vec3f(0.7, 0.0, 1.0), vec3f(5.0, 0.0, 1.0)));
    return vec4(
        approx_eq_abs_vec3f(limited.position, vec3f(0.75, 0.0, 1.0), 1e-6)
            && approx_eq_abs_vec3f(limited.velocity, vec3f(3.2, 0.0, -2.4), 1e-6),
        approx_eq_abs_vec3f(stepped.position, vec3f(0.75, 0.0, 1.0), 1e-6)
            && approx_eq_abs_vec3f(stepped.velocity, vec3f(3.2, 0.0, -2.4), 1e-6),
        all(inward.velocity == vec3f(-5.0, 0.0, 0.0)),
        all(within.position == vec3f(0.7, 0.0, 1.0)) && all(within.velocity == vec3f(5.0, 0.0, 1.0)),
    );
}

// A storm must press the stem to its limit and never beyond. Released, it must swing past
// rest before it settles there.
@expects(vec3(true))
fn test_plant_step_recovers_from_storm() -> vec3<bool> {
    let spring = SpringParams(4.0, 0.2);
    var state = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    var furthest = 0.0;
    for (var i = 0u; i < 600u; i++) {
        state = plant_step(stem, state, upright, vec3f(5000.0, 0.0, 0.0), spring, 1.0 / 30.0);
        furthest = max(furthest, length(state.position));
    }
    let pressed = approx_eq_abs_vec3f(state.position, vec3f(0.0, 0.0, -1.25), 1e-5) && furthest <= 1.25001;

    var highest = 0.0;
    for (var i = 0u; i < 900u; i++) {
        state = plant_step(stem, state, upright, vec3f(0.0), spring, 1.0 / 30.0);
        highest = max(highest, state.position.z);
    }
    return vec3(pressed, highest >= 0.4, length(state.position) <= 1e-3 && length(state.velocity) <= 1e-3);
}

// Start with an overlap of 0.25 - 0.2 = 0.05. Return the overlap left after
// contact, measured along `normal` in the parent's coordinates.
fn remaining_overlap(bend: vec3f, t: f32, normal: vec3f) -> f32 {
    let surface = SurfaceSample_3d(0.2, to_scene(normal), vec3f(0.0));
    let after = plant_contact(stem, SpringState_vec3f(bend, vec3f(0.0)), parent, t, 0.25, surface, no_limits);
    return 0.05 - dot(point_at(after.position, t) - point_at(bend, t), normal);
}

// The stem must turn just enough to clear the overlap in four cases. Push
// sideways at rest, diagonally halfway up a bent
// stem, from below and from above.
@expects(vec4(true))
fn test_plant_contact_clears_overlap() -> vec4<bool> {
    return vec4(
        abs(remaining_overlap(vec3f(0.0), 1.0, vec3f(1.0, 0.0, 0.0))) <= 2e-4,
        abs(remaining_overlap(vec3f(0.3, 0.0, -0.4), 0.5, vec3f(0.6, 0.0, 0.8))) <= 2e-4,
        abs(remaining_overlap(vec3f(0.6, 0.0, 0.0), 1.0, vec3f(0.0, 1.0, 0.0))) <= 2e-4,
        abs(remaining_overlap(vec3f(0.3, 0.0, 0.2), 0.75, vec3f(-0.48, -0.64, 0.6))) <= 2e-4,
    );
}

// At rest the stem points along y. To turn towards the normal n = (0.6, 0,
// 0.8), rotate about y cross n = (0.8, 0, -0.6). Moving the tip by 1 along the
// normal requires sin(angle) = 1 / 2 for a stem of length 2, giving 30 degrees.
@expects(true)
fn test_plant_contact_turns_towards_normal() -> bool {
    let surface = SurfaceSample_3d(-0.75, to_scene(vec3f(0.6, 0.0, 0.8)), vec3f(0.0));
    let after = plant_contact(stem, SpringState_vec3f(vec3f(0.0), vec3f(0.0)), parent, 1.0, 0.25, surface, no_limits);
    return approx_eq_abs_vec3f(after.position, 0.52359878 * vec3f(0.8, 0.0, -0.6), 5e-4);
}

// A foot lowers the tip of a nearly upright stem by 0.01. That lowers the cosine of its
// angle by 0.005, from cos(0.01) to cos(0.10054). A linear estimate would turn it by 0.5.
@expects(true)
fn test_plant_contact_pressed_from_above() -> bool {
    let foot = SurfaceSample_3d(0.24, vec3f(0.0, -1.0, 0.0), vec3f(0.0));
    let state = SpringState_vec3f(vec3f(0.01, 0.0, 0.0), vec3f(0.0));
    let after = plant_contact(stem, state, upright, 1.0, 0.25, foot, no_limits);
    return approx_eq_abs_vec3f(after.position, vec3f(0.10054, 0.0, 0.0), 5e-4);
}

// A lift of 9 exceeds the stem's reach. The tip reaches farthest when the stem
// points along the normal (0.6, 0.8, 0). Stop there, at a rotation around -z
// with sine 0.6, without gaining speed.
@expects(vec2(true))
fn test_plant_contact_stops_at_furthest_place() -> vec2<bool> {
    let normal = vec3f(0.6, 0.8, 0.0);
    let state = SpringState_vec3f(vec3f(0.2, 0.0, 0.1), vec3f(0.0));
    let after = plant_contact(stem, state, upright, 1.0, 0.0, SurfaceSample_3d(-9.0, normal, normal), no_limits);
    return vec2(
        approx_eq_abs_vec3f(after.position, vec3f(0.0, 0.0, -0.64350111), 5e-4),
        length(after.velocity) <= 0.5,
    );
}

// How fast the point at `t` moves along `normal`, estimated from two positions 1/128 s
// apart.
fn speed_along(state: SpringState_vec3f, t: f32, normal: vec3f) -> f32 {
    let h = 1.0 / 256.0;
    let ahead = point_at(state.position + h * state.velocity, t);
    let behind = point_at(state.position - h * state.velocity, t);
    return dot(ahead - behind, normal) / (2.0 * h);
}

// Exact contact leaves the bend alone. A point that moves into the surface must end up with
// the surface's speed along the normal, 0.6 * 1 + 0.64 * 0.5 - 0.48 * 0.5 = 0.68. One that
// already leaves faster keeps its velocity.
@expects(vec4(true))
fn test_plant_contact_matches_surface_velocity() -> vec4<bool> {
    let normal = vec3f(0.6, 0.64, 0.48);
    let surface = SurfaceSample_3d(0.25, to_scene(normal), to_scene(vec3f(1.0, 0.5, -0.5)));
    let bend = vec3f(0.5, 0.0, 0.7);
    let approaching = SpringState_vec3f(bend, vec3f(-0.5, 0.0, 0.3));
    let hit = plant_contact(stem, approaching, parent, 0.75, 0.25, surface, no_limits);
    let leaving = SpringState_vec3f(bend, vec3f(3.0, 0.0, -3.0));
    let missed = plant_contact(stem, leaving, parent, 0.75, 0.25, surface, no_limits);
    return vec4(
        all(hit.position == bend) && speed_along(approaching, 0.75, normal) < 0.5,
        abs(speed_along(hit, 0.75, normal) - 0.68) <= 1e-3,
        speed_along(leaving, 0.75, normal) > 0.8,
        all(missed.position == bend) && all(missed.velocity == leaving.velocity),
    );
}

// Expect no change for a gap, a missing normal, a push along the stem, and contact at the
// base.
@expects(vec4(true))
fn test_plant_contact_without_effect() -> vec4<bool> {
    let x = vec3f(1.0, 0.0, 0.0);
    return vec4(
        unchanged(vec3f(0.3, 0.0, 0.2), 1.0, SurfaceSample_3d(0.251, x, vec3f(3.0))),
        unchanged(vec3f(0.3, 0.0, 0.2), 1.0, SurfaceSample_3d(-1.0, vec3f(0.0), vec3f(3.0))),
        unchanged(vec3f(0.0), 1.0, SurfaceSample_3d(-1.0, vec3f(0.0, -1.0, 0.0), vec3f(3.0))),
        unchanged(vec3f(0.3, 0.0, 0.2), 0.0, SurfaceSample_3d(-1.0, x, vec3f(3.0))),
    );
}

fn unchanged(bend: vec3f, t: f32, surface: SurfaceSample_3d) -> bool {
    let velocity = vec3f(-3.0, 0.0, 1.0);
    let after = plant_contact(stem, SpringState_vec3f(bend, velocity), upright, t, 0.25, surface, no_limits);
    return all(after.position == bend) && all(after.velocity == velocity);
}

// A push along x with depth 1 at a tenth of the length would turn the stem all the way. The
// caps allow 0.25 radians and 2 radians per second, both about -z.
@expects(vec2(true))
fn test_plant_contact_limits() -> vec2<bool> {
    let surface = SurfaceSample_3d(-0.75, vec3f(1.0, 0.0, 0.0), vec3f(3.0, 0.0, 0.0));
    let state = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    let after = plant_contact(stem, state, upright, 0.1, 0.25, surface, PlantContactLimits(0.25, 2.0));
    return vec2(
        approx_eq_abs_vec3f(after.position, vec3f(0.0, 0.0, -0.25), 5e-4),
        approx_eq_abs_vec3f(after.velocity, vec3f(0.0, 0.0, -2.0), 1e-5),
    );
}

// The stem slides into a stationary surface at its bend limit of 1.25 radians
// around x. Discard the part of the push that would bend it further. The rest
// must stop motion into the surface without adding outward speed. Below the
// limit, both components can contribute.
@expects(vec3(true))
fn test_plant_contact_at_bend_limit() -> vec3<bool> {
    let normal = vec3f(0.6, -0.8, 0.0);
    let surface = SurfaceSample_3d(0.25, normal, vec3f(0.0));
    let sliding = SpringState_vec3f(vec3f(1.25, 0.0, 0.0), vec3f(0.0, 0.0, 1.0));
    let after = plant_contact(stem, sliding, upright, 1.0, 0.25, surface, no_limits);
    let below = SpringState_vec3f(vec3f(1.2, 0.0, 0.0), vec3f(0.0, 0.0, 1.0));
    let free = plant_contact(stem, below, upright, 1.0, 0.25, surface, no_limits);
    return vec3(
        speed_along(sliding, 1.0, normal) < -0.5,
        abs(speed_along(after, 1.0, normal)) <= 2e-3 && after.velocity.x <= 1e-6,
        abs(speed_along(free, 1.0, normal)) <= 2e-3 && free.velocity.x > 0.1,
    );
}

// A stem at its limit swings back into a resting surface. A push straight outward must stop
// it. A push that is mostly outward must stop the point without adding speed, because a
// stem at rest would satisfy both the surface and the limit.
@expects(vec4(true))
fn test_plant_contact_stops_inward_swing_at_limit() -> vec4<bool> {
    let x = vec3f(1.0, 0.0, 0.0);
    let swinging = SpringState_vec3f(vec3f(0.0, 0.0, -1.25), vec3f(0.0, 0.0, 1.0));
    let straight = plant_contact(stem, swinging, upright, 1.0, 0.25, SurfaceSample_3d(0.25, x, vec3f(0.0)), no_limits);

    let normal = vec3f(0.1, -0.99498744, 0.0);
    let slanted = SpringState_vec3f(vec3f(1.25, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0));
    let after = plant_contact(stem, slanted, upright, 1.0, 0.25, SurfaceSample_3d(0.25, normal, vec3f(0.0)), no_limits);
    return vec4(
        length(straight.velocity) <= 1e-4,
        speed_along(slanted, 1.0, normal) < -0.5,
        abs(speed_along(after, 1.0, normal)) <= 2e-3,
        length(after.velocity) <= 1.0,
    );
}

// At the bend limit the stem swings inward and sideways into a stationary
// surface. A single correction along the normal would bend it too far. Stop the
// inward swing first, then the sideways motion. The stem should come to rest.
@expects(vec2(true))
fn test_plant_contact_stops_mixed_swing_at_limit() -> vec2<bool> {
    let normal = vec3f(0.6, -0.8, 0.0);
    let state = SpringState_vec3f(vec3f(1.25, 0.0, 0.0), vec3f(-0.2, 0.0, 1.0));
    let after = plant_contact(stem, state, upright, 1.0, 0.25, SurfaceSample_3d(0.25, normal, vec3f(0.0)), no_limits);
    return vec2(speed_along(state, 1.0, normal) < -0.5, length(after.velocity) <= 2e-3);
}

// A plane at x = 1.95 is out of reach, because the tip only gets to 2 sin(1.25) = 1.898. It
// must hold the stem at its limit without the spring building up speed.
@expects(vec2(true))
fn test_plant_contact_holds_stem_at_limit() -> vec2<bool> {
    let limits = PlantContactLimits(0.5, 50.0);
    var state = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    for (var i = 0u; i < 240u; i++) {
        state = plant_step(stem, state, upright, vec3f(0.0), SpringParams(4.0, 0.2), 1.0 / 60.0);
        let height = point_at(state.position, 1.0).x - 1.95;
        state = plant_contact(stem, state, upright, 1.0, 0.0, SurfaceSample_3d(height, vec3f(1.0, 0.0, 0.0), vec3f(0.0)), limits);
    }
    return vec2(
        approx_eq_abs_vec3f(state.position, vec3f(0.0, 0.0, -1.25), 1e-3),
        length(state.velocity) <= 1e-2,
    );
}

// A half turn of the parent puts the normal at (0.99271297, 0.12050277, 0) in
// the stem's coordinates. The stem reaches farthest at acos(0.12050277) = 1.45
// radians. The second overlap barely covers the required 1 - 0.12050277 =
// 0.87949723. A parent quaternion slightly shorter or longer than unit length
// can leave a small misalignment. Even then, the moving surface must add no
// velocity at maximum reach.
@expects(vec4(true))
fn test_plant_contact_no_kick_at_furthest_place() -> vec4<bool> {
    let short = PlantStem(vec3f(0.0, 1.0, 0.0), 1.0, 1.5);
    let normal = vec3f(-0.99271297, -0.12050277, 0.0);
    let rest = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    let small_parent = vec4f(0.0, 0.0, 0.99999982, 0.0);
    let deep = plant_contact(short, rest, small_parent, 1.0, 0.0, SurfaceSample_3d(-2.0, normal, normal), no_limits);
    let large_parent = vec4f(0.0, 0.0, 1.00000024, 0.0);
    let barely = plant_contact(short, rest, large_parent, 1.0, 0.0, SurfaceSample_3d(-0.8794974, normal, normal), no_limits);
    return vec4(
        approx_eq_abs_vec3f(deep.position, vec3f(0.0, 0.0, -1.45), 2e-3),
        all(deep.velocity == vec3f(0.0)),
        approx_eq_abs_vec3f(barely.position, vec3f(0.0, 0.0, -1.45), 3e-3),
        all(barely.velocity == vec3f(0.0)),
    );
}

// A push within 0.07 degrees of the stem must have no effect at exact contact
// or with slight overlap. At 0.17 degrees both cases must respond. The sine is
// 0.003, so a normal speed of 0.01 requires 0.01 / (2 * 0.003) = 1.667 radians
// per second around -z.
@expects(vec4(true))
fn test_plant_contact_push_along_stem_is_consistent() -> vec4<bool> {
    return vec4(
        abs(pushed_along(0.0012, 0.0)) <= 1e-6,
        abs(pushed_along(0.0012, 1e-7)) <= 1e-6,
        abs(pushed_along(0.003, 0.0) + 1.6667) <= 0.01,
        abs(pushed_along(0.003, 1e-7) + 1.6667) <= 0.05,
    );
}

fn pushed_along(sine: f32, depth: f32) -> f32 {
    let normal = vec3f(sine, sqrt(1.0 - sine * sine), 0.0);
    let rest = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    let surface = SurfaceSample_3d(-depth, normal, 0.01 * normal);
    return plant_contact(stem, rest, upright, 1.0, 0.0, surface, no_limits).velocity.z;
}

// Clearing 1e-6 with a stem of length 2 requires a projected change of 5e-7 per
// unit length. The angle to the normal has sine 0.002, so a first estimate is
// 5e-7 / 0.002 = 2.5e-4 radians. Including curvature gives 0.002 p - p^2 / 2 ≈
// 5e-7, with the smaller root p ≈ 2.68e-4 around -z. Subtracting angles from
// rounded cosines loses too much precision. A zero
// turn cap must keep the stem still.
@expects(vec2(true))
fn test_plant_contact_small_overlap() -> vec2<bool> {
    let rest = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    let shallow = SurfaceSample_3d(-1e-6, vec3f(0.002, 0.999998, 0.0), vec3f(0.0));
    let after = plant_contact(stem, rest, upright, 1.0, 0.0, shallow, no_limits);
    let side = SurfaceSample_3d(-1e-4, vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    let held = plant_contact(stem, rest, upright, 1.0, 0.0, side, PlantContactLimits(0.0, 0.0));
    return vec2(abs(after.position.z + 2.68e-4) <= 5e-6, all(held.position == vec3f(0.0)));
}

// Combining several joint rotations can leave the parent quaternion slightly
// off unit length. For a nearly opposing push the cosine can round below -1.
// The bend must remain valid. The normal is about 0.06 degrees from opposing
// the stem, so allow at most about 1e-7 / 0.001 =
// 1e-4 radians of turn plus rounding.
@expects(true)
fn test_plant_contact_with_inexact_parent() -> bool {
    let turned = vec4f(-0.49566451, 0.17512837, -0.80846673, 0.26462924);
    let short = PlantStem(vec3f(0.0, 1.0, 0.0), 1.0, 1.25);
    let bend = vec3f(0.15047126, 0.0, 0.20622908);
    let surface = SurfaceSample_3d(-1e-7, vec3f(-0.45413828, 0.65247637, 0.60665727), vec3f(0.0));
    let state = SpringState_vec3f(bend, vec3f(0.0));
    let after = plant_contact(short, state, turned, 1.0, 0.0, surface, PlantContactLimits(0.2, 10.0));
    return approx_eq_abs_vec3f(after.position, bend, 5e-4) && all(after.velocity == vec3f(0.0));
}

// A pole of radius 0.2 crosses the upright stem at height 1.6, moving along x at speed 2. It
// must push the stem aside without sinking into any of four samples, and the stem must
// settle after the pole has passed.
@expects(vec3(true))
fn test_moving_pole_pushes_plant() -> vec3<bool> {
    let dt = 1.0 / 120.0;
    let limits = PlantContactLimits(0.5, 50.0);
    var state = SpringState_vec3f(vec3f(0.0), vec3f(0.0));
    var furthest = 0.0;
    var deepest = 0.0;
    for (var i = 0u; i < 1200u; i++) {
        state = plant_step(stem, state, upright, vec3f(0.0), SpringParams(4.0, 0.5), dt);
        let centre = vec3f(-1.5 + 2.0 * f32(i) * dt, 1.6, 0.0);
        for (var k = 1u; k <= 4u; k++) {
            let t = 0.25 * f32(k);
            state = plant_contact(stem, state, upright, t, 0.02, pole(centre, point_at(state.position, t)), limits);
        }
        furthest = max(furthest, -state.position.z);
        for (var k = 1u; k <= 4u; k++) {
            deepest = max(deepest, 0.02 - pole(centre, point_at(state.position, 0.25 * f32(k))).distance);
        }
    }
    return vec3(furthest >= 0.4, deepest <= 0.002, length(state.position) <= 1e-2 && length(state.velocity) <= 1e-2);
}

fn pole(centre: vec3f, point: vec3f) -> SurfaceSample_3d {
    let reach = vec3f(0.0, 0.0, 10.0);
    return surface_from_grad_3d(sdf_capsule_grad_3d(point, centre - reach, centre + reach, 0.2), vec3f(2.0, 0.0, 0.0));
}
