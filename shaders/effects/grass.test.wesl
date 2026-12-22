// A length of 5 and sideways offset of 3 give height 4. Check contacts by sampling the
// resulting curve to see where the point actually moved.

import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d};
import gale_physics::dynamics::spring::SpringParams;
import gale_physics::effects::grass::{
    GrassContactLimits,
    GrassShape,
    grass_contact,
    grass_curve,
    grass_limit,
    grass_step
};
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec2f, approx_eq_abs_vec3f};
import nibe_gpu::sdf::gradient::sdf_capsule_grad_3d;

// For blade coordinates up to 15, this tolerance allows about 5 times the
// spacing between adjacent f32 values at 15.
const tolerance = 5e-6;

const no_limits = GrassContactLimits(1000.0, 1000.0);

// Place the root at (10, 0, 0). Use x for side, z for forward and y for up.
fn blade() -> GrassShape {
    return GrassShape(vec3f(10.0, 0.0, 0.0), 5.0, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0));
}

fn point_at(offset: vec2f, t: f32) -> vec3f {
    return quadratic_bezier_point_vec3f(grass_curve(blade(), offset), t);
}

// Check the root and the control point 2.5 above it. Bending by 3 along x leaves height
// 4. Bending by -4 along z leaves height 3.
@expects(vec4(true))
fn test_grass_curve() -> vec4<bool> {
    let curve = grass_curve(blade(), vec2f(3.0, 0.0));
    return vec4(
        all(curve.p0 == vec3f(10.0, 0.0, 0.0)),
        approx_eq_abs_vec3f(curve.p1, vec3f(10.0, 2.5, 0.0), tolerance),
        approx_eq_abs_vec3f(curve.p2, vec3f(13.0, 4.0, 0.0), tolerance),
        approx_eq_abs_vec3f(grass_curve(blade(), vec2f(0.0, -4.0)).p2, vec3f(10.0, 3.0, -4.0), tolerance),
    );
}

// The bend limit is 0.95 * 5 = 4.75. Scale (6, 8) to 4.75 * (0.6, 0.8).
// Velocity (5, 0) has outward speed 3, so subtract 3 * (0.6, 0.8). Preserve
// inward velocity (-5, 0) and leave states inside the limit unchanged.
@expects(vec4(true))
fn test_grass_limit() -> vec4<bool> {
    let outward = grass_limit(blade(), SpringState_vec2f(vec2f(6.0, 8.0), vec2f(5.0, 0.0)));
    let inward = grass_limit(blade(), SpringState_vec2f(vec2f(6.0, 8.0), vec2f(-5.0, 0.0)));
    let within = grass_limit(blade(), SpringState_vec2f(vec2f(2.8, 3.8), vec2f(5.0, 1.0)));
    return vec4(
        approx_eq_abs_vec2f(outward.position, vec2f(2.85, 3.8), tolerance),
        approx_eq_abs_vec2f(outward.velocity, vec2f(3.2, -2.4), tolerance),
        all(inward.velocity == vec2f(-5.0, 0.0)),
        all(within.position == vec2f(2.8, 3.8)) && all(within.velocity == vec2f(5.0, 1.0)),
    );
}

// At the exact limit, remove outward motion while preserving sideways and inward
// motion.
@expects(vec2(true))
fn test_grass_limit_at_boundary() -> vec2<bool> {
    let outward = grass_limit(blade(), SpringState_vec2f(vec2f(4.75, 0.0), vec2f(3.0, 2.0)));
    let inward = grass_limit(blade(), SpringState_vec2f(vec2f(4.75, 0.0), vec2f(-3.0, 2.0)));
    return vec2(
        approx_eq_abs_vec2f(outward.velocity, vec2f(0.0, 2.0), tolerance),
        approx_eq_abs_vec2f(inward.velocity, vec2f(-3.0, 2.0), tolerance),
    );
}

// Only the horizontal part of (8, 100, 4) bends the blade. Divide (8, 4) by the
// squared spring frequency, omega^2 = 2^2 = 4, to get the steady offset (2, 1).
@expects(true)
fn test_grass_step_settles_in_wind() -> bool {
    var state = SpringState_vec2f(vec2f(0.0), vec2f(0.0));
    for (var i = 0u; i < 1200u; i++) {
        state = grass_step(blade(), state, vec3f(8.0, 100.0, 4.0), SpringParams(2.0, 0.5), 1.0 / 60.0);
    }
    return approx_eq_abs_vec2f(state.position, vec2f(2.0, 1.0), 1e-3)
        && approx_eq_abs_vec2f(state.velocity, vec2f(0.0), 1e-3);
}

// A strong wind pushes the blade to 4.75. After release it should swing past upright
// before settling.
@expects(vec3(true))
fn test_grass_step_recovers_from_storm() -> vec3<bool> {
    let spring = SpringParams(2.0, 0.25);
    var state = SpringState_vec2f(vec2f(0.0), vec2f(0.0));
    var furthest = 0.0;
    for (var i = 0u; i < 600u; i++) {
        state = grass_step(blade(), state, vec3f(400.0, 0.0, 0.0), spring, 1.0 / 60.0);
        furthest = max(furthest, length(state.position));
    }
    let pressed = abs(state.position.x - 4.75) <= tolerance && furthest <= 4.75 + tolerance;

    var lowest = 0.0;
    for (var i = 0u; i < 1800u; i++) {
        state = grass_step(blade(), state, vec3f(0.0), spring, 1.0 / 60.0);
        lowest = min(lowest, state.position.x);
    }
    return vec3(pressed, lowest <= -1.0, length(state.position) <= 1e-3 && length(state.velocity) <= 1e-3);
}

// At offset (2, -1), the point at `t` overlaps the plane by 0.25 - 0.24 = 0.01.
// Measure the remaining overlap perpendicular to the plane. The point follows a
// curve, so allow an error on the scale of the squared overlap.
fn remaining_overlap(t: f32, normal: vec3f) -> f32 {
    let before = point_at(vec2f(2.0, -1.0), t);
    let state = SpringState_vec2f(vec2f(2.0, -1.0), vec2f(0.0));
    let after = grass_contact(blade(), state, t, 0.25, SurfaceSample_3d(0.24, normal, vec3f(0.0)), no_limits);
    let moved = dot(point_at(after.position, t) - before, normal);
    return 0.01 - moved;
}

@expects(vec4(true))
fn test_grass_contact_clears_overlap() -> vec4<bool> {
    return vec4(
        abs(remaining_overlap(1.0, vec3f(1.0, 0.0, 0.0))) <= 1e-4,
        abs(remaining_overlap(0.5, vec3f(0.6, 0.0, 0.8))) <= 1e-4,
        abs(remaining_overlap(1.0, vec3f(0.0, 1.0, 0.0))) <= 1e-3,
        abs(remaining_overlap(0.75, vec3f(-0.48, 0.64, 0.6))) <= 1e-3,
    );
}

// A foot lowers the nearly upright tip by 0.01 from height sqrt(5^2 - 0.01^2).
// At the new height h, the offset is sqrt(5^2 - h^2) ≈ 0.31623. Ignoring the
// curved path would push the blade to its limit.
@expects(true)
fn test_grass_contact_pressed_from_above() -> bool {
    let foot = SurfaceSample_3d(0.24, vec3f(0.0, -1.0, 0.0), vec3f(0.0));
    let state = SpringState_vec2f(vec2f(0.01, 0.0), vec2f(0.0));
    let after = grass_contact(blade(), state, 1.0, 0.25, foot, no_limits);
    return abs(after.position.x - 0.31623) <= 0.01 && after.position.y == 0.0;
}

// At t = 0.5 the point drops 0.5^2 = 1/4 as far as the tip. Lowering it by 0.1 drops
// the tip from 3 to 2.6 and gives offset sqrt(5^2 - 2.6^2) ≈ 4.27083.
@expects(true)
fn test_grass_contact_pressed_when_bent() -> bool {
    let foot = SurfaceSample_3d(0.15, vec3f(0.0, -1.0, 0.0), vec3f(0.0));
    let state = SpringState_vec2f(vec2f(4.0, 0.0), vec2f(0.0));
    return abs(grass_contact(blade(), state, 0.5, 0.25, foot, no_limits).position.x - 4.27083) <= 0.005;
}

// After a large change in bend, the tip should match the foot's downward speed of 0.1
// at the new offset.
@expects(true)
fn test_grass_contact_follows_foot() -> bool {
    let down = vec3f(0.0, -1.0, 0.0);
    let foot = SurfaceSample_3d(0.24, down, 0.1 * down);
    let state = SpringState_vec2f(vec2f(0.01, 0.0), vec2f(0.0));
    let after = grass_contact(blade(), state, 1.0, 0.25, foot, no_limits);
    return abs(speed_along(after, 1.0, down) - 0.1) <= 1e-3;
}

// An unreachable surface lifts the tip as high as possible. The blade should stop
// upright to avoid swinging back and forth across that position.
@expects(true)
fn test_grass_contact_lifted_out_of_reach() -> bool {
    let lift = SurfaceSample_3d(-0.5, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let state = SpringState_vec2f(vec2f(0.25, 0.0), vec2f(0.0));
    return length(grass_contact(blade(), state, 1.0, 0.25, lift, no_limits).position) <= 0.005;
}

// The slope moves along its normal (0.8, 0.6, 0). The tip reaches farthest
// along that normal at 5 * (0.8, 0.6), with offset 4 and projection 5. At
// offset 3.9 the projection is 0.8 * 3.9 + 0.6 * sqrt(5^2 - 3.9^2) ≈ 4.9973.
// Clearing 0.003 would exceed 5, so the tip must stop at maximum reach without
// gaining speed from the slope.
@expects(vec2(true))
fn test_grass_contact_stops_at_furthest_place() -> vec2<bool> {
    let normal = vec3f(0.8, 0.6, 0.0);
    let state = SpringState_vec2f(vec2f(3.9, 0.0), vec2f(0.0));
    let after = grass_contact(blade(), state, 1.0, 0.25, SurfaceSample_3d(0.247, normal, 0.1 * normal), no_limits);
    return vec2(
        approx_eq_abs_vec2f(after.position, vec2f(4.0, 0.0), tolerance),
        approx_eq_abs_vec2f(after.velocity, vec2f(0.0), tolerance),
    );
}

// A push of 0.2 along x reaches the 4.75 limit and should leave no outward speed.
// Starting at (4.7, 0.24) gives direction (4.9, 0.24). Rounding the limited offset can
// put it just inside the boundary.
@expects(vec4(true))
fn test_grass_contact_limits_bend() -> vec4<bool> {
    let surface = SurfaceSample_3d(0.05, vec3f(1.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0));
    let straight = grass_contact(blade(), SpringState_vec2f(vec2f(4.7, 0.0), vec2f(0.0)), 1.0, 0.25, surface, no_limits);
    let oblique = grass_contact(blade(), SpringState_vec2f(vec2f(4.7, 0.24), vec2f(0.0)), 1.0, 0.25, surface, no_limits);
    let outward = vec2f(4.9, 0.24) / sqrt(24.0676);
    return vec4(
        approx_eq_abs_vec2f(straight.position, vec2f(4.75, 0.0), tolerance),
        approx_eq_abs_vec2f(straight.velocity, vec2f(0.0), tolerance),
        approx_eq_abs_vec2f(oblique.position, 4.75 * outward, tolerance),
        abs(dot(oblique.velocity, outward)) <= tolerance,
    );
}

// At offset 4.5 the tip height is sqrt(4.75). At t = 0.025 the lift per unit of
// inward tip motion is 0.025^2 * 4.5 / sqrt(4.75) ≈ 0.0013. This exceeds the
// cutoff, so the blade must straighten slightly. At t = 0.02 the rate is only
// 0.0008, so the bend must stay unchanged.
@expects(vec2(true))
fn test_grass_contact_leverage_threshold() -> vec2<bool> {
    let lift = SurfaceSample_3d(0.249, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let bent = SpringState_vec2f(vec2f(4.5, 0.0), vec2f(0.0));
    return vec2(
        grass_contact(blade(), bent, 0.025, 0.25, lift, no_limits).position.x < 4.0,
        all(grass_contact(blade(), bent, 0.02, 0.25, lift, no_limits).position == vec2f(4.5, 0.0)),
    );
}

// Estimate speed along `normal` at `t` from two positions 1/128 s apart.
fn speed_along(state: SpringState_vec2f, t: f32, normal: vec3f) -> f32 {
    let h = 1.0 / 256.0;
    let ahead = point_at(state.position + h * state.velocity, t);
    let behind = point_at(state.position - h * state.velocity, t);
    return dot(ahead - behind, normal) / (2.0 * h);
}

// Exact contact leaves position unchanged. An approaching point should match the
// surface's normal speed of 0.68. A point already moving away faster keeps its
// velocity.
//
// The height is sqrt(20). The normal displacement per unit of tip offset is
// g = 0.75^2 (0.6 - 0.64 * 2 / sqrt(20), 0.48 + 0.64 / sqrt(20))
// ≈ (0.176503, 0.350498). The velocity change is (0.68 - g · v) g / |g|^2.
@expects(vec4(true))
fn test_grass_contact_matches_surface_velocity() -> vec4<bool> {
    let normal = vec3f(0.6, 0.64, 0.48);
    let surface = SurfaceSample_3d(0.25, normal, vec3f(1.0, 0.5, -0.5));
    let surface_speed = 0.68;
    let approaching = SpringState_vec2f(vec2f(2.0, -1.0), vec2f(-2.0, 0.0));
    let hit = grass_contact(blade(), approaching, 0.75, 0.25, surface, no_limits);
    let leaving = SpringState_vec2f(vec2f(2.0, -1.0), vec2f(20.0, 20.0));
    let missed = grass_contact(blade(), leaving, 0.75, 0.25, surface, no_limits);
    return vec4(
        all(hit.position == vec2f(2.0, -1.0)),
        speed_along(approaching, 0.75, normal) < 0.0,
        abs(speed_along(hit, 0.75, normal) - surface_speed) <= 1e-3
            && approx_eq_abs_vec2f(hit.velocity, vec2f(-0.816066, 2.351047), 1e-5),
        all(missed.velocity == vec2f(20.0, 20.0)),
    );
}

// Expect no change for a gap, a missing normal, a push along an upright blade or
// contact too close to the root.
@expects(vec4(true))
fn test_grass_contact_without_effect() -> vec4<bool> {
    let x = vec3f(1.0, 0.0, 0.0);
    let away = SurfaceSample_3d(0.251, x, vec3f(3.0));
    let lost = SurfaceSample_3d(-1.0, vec3f(0.0), vec3f(3.0));
    let along = SurfaceSample_3d(-1.0, vec3f(0.0, 1.0, 0.0), vec3f(3.0));
    let deep = SurfaceSample_3d(-1.0, x, vec3f(3.0));
    return vec4(
        unchanged(vec2f(2.0, -1.0), 1.0, away),
        unchanged(vec2f(2.0, -1.0), 1.0, lost),
        unchanged(vec2f(0.0), 1.0, along),
        unchanged(vec2f(2.0, -1.0), 0.03, deep),
    );
}

fn unchanged(offset: vec2f, t: f32, surface: SurfaceSample_3d) -> bool {
    let state = grass_contact(blade(), SpringState_vec2f(offset, vec2f(-3.0, 1.0)), t, 0.25, surface, no_limits);
    return all(state.position == offset) && all(state.velocity == vec2f(-3.0, 1.0));
}

// At t = 0.1 the contact point moves only 0.1^2 as far as the tip. A push of 1
// requires a tip offset change of 1 / 0.1^2 = 100 and a speed change of 3 /
// 0.1^2 = 300. Limit those changes to 0.5 and 2 respectively, both along x.
@expects(vec2(true))
fn test_grass_contact_limits() -> vec2<bool> {
    let limits = GrassContactLimits(0.5, 2.0);
    let surface = SurfaceSample_3d(-0.75, vec3f(1.0, 0.0, 0.0), vec3f(3.0, 0.0, 0.0));
    let state = grass_contact(blade(), SpringState_vec2f(vec2f(0.0), vec2f(0.0)), 0.1, 0.25, surface, limits);
    return vec2(
        approx_eq_abs_vec2f(state.position, vec2f(0.5, 0.0), tolerance),
        approx_eq_abs_vec2f(state.velocity, vec2f(2.0, 0.0), tolerance),
    );
}

// A pole of radius 0.5 crosses the upright blade at height 4, moving along x at speed
// 4. Check that it pushes the tip aside, all four samples stay within the overlap
// tolerance each frame and the blade settles after the pole passes.
@expects(vec3(true))
fn test_moving_capsule_pushes_blade() -> vec3<bool> {
    let dt = 1.0 / 120.0;
    let spring = SpringParams(4.0, 0.5);
    let limits = GrassContactLimits(0.5, 50.0);
    let sweep = vec3f(4.0, 0.0, 0.0);
    var state = SpringState_vec2f(vec2f(0.0), vec2f(0.0));
    var furthest = 0.0;
    var deepest = 0.0;
    for (var i = 0u; i < 1200u; i++) {
        state = grass_step(blade(), state, vec3f(0.0), spring, dt);
        let centre = vec3f(7.0, 4.0, 0.0) + sweep * (f32(i) * dt);
        for (var k = 1u; k <= 4u; k++) {
            let t = 0.25 * f32(k);
            state = grass_contact(blade(), state, t, 0.05, pole(centre, sweep, point_at(state.position, t)), limits);
        }
        furthest = max(furthest, state.position.x);
        for (var k = 1u; k <= 4u; k++) {
            deepest = max(deepest, 0.05 - pole(centre, sweep, point_at(state.position, 0.25 * f32(k))).distance);
        }
    }
    return vec3(
        furthest >= 1.0,
        deepest <= 0.002,
        length(state.position) <= 1e-2 && length(state.velocity) <= 1e-2,
    );
}

fn pole(centre: vec3f, velocity: vec3f, point: vec3f) -> SurfaceSample_3d {
    let reach = vec3f(0.0, 0.0, 10.0);
    return surface_from_grad_3d(sdf_capsule_grad_3d(point, centre - reach, centre + reach, 0.5), velocity);
}
