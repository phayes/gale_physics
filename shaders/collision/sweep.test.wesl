// Work out where paths meet walls and spheres by hand, then check that sweeps stop there and
// nowhere else. A sweep may stop anywhere from first contact to `margin` deep, so most checks
// use that range.

import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_physics::collision::surface::{SurfaceSample_2d, SurfaceSample_3d};
import gale_physics::collision::sweep::{
    Sweep_2d,
    Sweep_3d,
    sweep_begin_2d,
    sweep_begin_3d,
    sweep_done_2d,
    sweep_done_3d,
    sweep_point_2d,
    sweep_point_3d,
    sweep_step_2d,
    sweep_step_3d
};
import gale_physics::dynamics::particle::ParticleState_3d;
import nibe_gpu::hash::float::hash_to_unit_vec3f;
import nibe_gpu::hash::integer::pcg3d;

const radius = 0.05;
const margin = 0.02;

// The wall is 0.02 thick and centred on x = 5, facing along the x axis.
fn wall_distance(x: f32) -> f32 {
    return abs(x - 5.0) - 0.01;
}

fn wall_side(x: f32) -> f32 {
    return select(-1.0, 1.0, x >= 5.0);
}

struct Trace_3d {
    sweep: Sweep_3d,
    samples: u32,
}

struct Trace_2d {
    sweep: Sweep_2d,
    samples: u32,
}

// Sweeps towards the wall with at most `limit` samples.
fn sweep_wall_3d(start: vec3f, motion: vec3f, limit: u32) -> Trace_3d {
    var trace = Trace_3d(sweep_begin_3d(start, motion, radius, margin), 0u);
    while trace.samples < limit && !sweep_done_3d(trace.sweep) {
        let x = sweep_point_3d(trace.sweep).x;
        let wall = SurfaceSample_3d(wall_distance(x), vec3f(wall_side(x), 0.0, 0.0), vec3f(0.0));
        trace.sweep = sweep_step_3d(trace.sweep, wall);
        trace.samples += 1u;
    }
    return trace;
}

fn sweep_wall_2d(start: vec2f, motion: vec2f, limit: u32) -> Trace_2d {
    var trace = Trace_2d(sweep_begin_2d(start, motion, radius, margin), 0u);
    while trace.samples < limit && !sweep_done_2d(trace.sweep) {
        let x = sweep_point_2d(trace.sweep).x;
        let wall = SurfaceSample_2d(wall_distance(x), vec2f(wall_side(x), 0.0), vec2f(0.0));
        trace.sweep = sweep_step_2d(trace.sweep, wall);
        trace.samples += 1u;
    }
    return trace;
}

// The near face is at x = 4.99, so contact starts with the centre at 4.94. The end of the
// motion, x = 20, is far beyond the wall. Four samples cover the open space before it.
@expects(vec4(true))
fn test_sweep_stops_at_thin_wall_3d() -> vec4<bool> {
    let trace = sweep_wall_3d(vec3f(0.0, 1.0, 2.0), vec3f(20.0, 4.0, 0.0), 32u);
    let point = sweep_point_3d(trace.sweep);
    return vec4(
        trace.sweep.hit && trace.samples <= 5u,
        point.x >= 4.94 - 1e-5 && point.x <= 4.94 + margin + 1e-5,
        abs(point.y - (1.0 + 0.2 * point.x)) < 1e-5 && point.z == 2.0,
        wall_distance(20.0) > radius,
    );
}

@expects(vec4(true))
fn test_sweep_stops_at_thin_wall_2d() -> vec4<bool> {
    let trace = sweep_wall_2d(vec2f(0.0, 1.0), vec2f(20.0, 4.0), 32u);
    let point = sweep_point_2d(trace.sweep);
    return vec4(
        trace.sweep.hit && trace.samples <= 5u,
        point.x >= 4.94 - 1e-5 && point.x <= 4.94 + margin + 1e-5,
        abs(point.y - (1.0 + 0.2 * point.x)) < 1e-5,
        wall_distance(20.0) > radius,
    );
}

// Coming from the other side, contact starts at x = 5.01 + 0.05 = 5.06. A path that ends at
// x = 4.9 stops 0.04 short of contact, so it completes.
@expects(vec4(true))
fn test_sweep_direction_and_short_path() -> vec4<bool> {
    let back = sweep_wall_3d(vec3f(9.0, 0.0, 0.0), vec3f(-9.0, 0.0, 0.0), 32u).sweep;
    let back_2d = sweep_wall_2d(vec2f(9.0, 0.0), vec2f(-9.0, 0.0), 32u).sweep;
    let short = sweep_wall_3d(vec3f(0.0), vec3f(4.9, 0.0, 0.0), 32u).sweep;
    let short_2d = sweep_wall_2d(vec2f(0.0), vec2f(4.9, 0.0), 32u).sweep;
    let x = sweep_point_3d(back).x;
    let x_2d = sweep_point_2d(back_2d).x;
    return vec4(
        back.hit && x <= 5.06 + 1e-5 && x >= 5.06 - margin - 1e-5,
        back_2d.hit && x_2d <= 5.06 + 1e-5 && x_2d >= 5.06 - margin - 1e-5,
        !short.hit && short.t == 1.0,
        !short_2d.hit && short_2d.t == 1.0,
    );
}

// With too few samples the sweep reports no hit and leaves the ball on the near side, further
// along than it started.
@expects(vec2(true))
fn test_sweep_out_of_samples_stays_safe() -> vec2<bool> {
    let trace = sweep_wall_3d(vec3f(0.0), vec3f(20.0, 0.0, 0.0), 1u);
    let trace_2d = sweep_wall_2d(vec2f(0.0), vec2f(20.0, 0.0), 1u);
    let x = sweep_point_3d(trace.sweep).x;
    let x_2d = sweep_point_2d(trace_2d.sweep).x;
    return vec2(
        !sweep_done_3d(trace.sweep) && x > 4.9 && x <= 4.96 + 1e-5,
        !sweep_done_2d(trace_2d.sweep) && x_2d > 4.9 && x_2d <= 4.96 + 1e-5,
    );
}

// Sweeps above flat ground at y = 0.
fn sweep_ground_3d(start: vec3f, motion: vec3f) -> Trace_3d {
    var trace = Trace_3d(sweep_begin_3d(start, motion, radius, margin), 0u);
    while trace.samples < 200u && !sweep_done_3d(trace.sweep) {
        let height = sweep_point_3d(trace.sweep).y;
        trace.sweep = sweep_step_3d(trace.sweep, SurfaceSample_3d(height, vec3f(0.0, 1.0, 0.0), vec3f(0.0)));
        trace.samples += 1u;
    }
    return trace;
}

fn sweep_ground_2d(start: vec2f, motion: vec2f) -> Trace_2d {
    var trace = Trace_2d(sweep_begin_2d(start, motion, radius, margin), 0u);
    while trace.samples < 200u && !sweep_done_2d(trace.sweep) {
        let height = sweep_point_2d(trace.sweep).y;
        trace.sweep = sweep_step_2d(trace.sweep, SurfaceSample_2d(height, vec2f(0.0, 1.0), vec2f(0.0)));
        trace.samples += 1u;
    }
    return trace;
}

// A ball touching the ground slides 1 unit while gravity pulls it 0.003 down, less than the
// margin. It finishes in 1 / 0.02 = 50 samples, plus one for rounding. Pulled 0.03 down, it
// presses too deep and stops at once.
@expects(vec4(true))
fn test_sweep_lets_balls_slide() -> vec4<bool> {
    let slide = sweep_ground_3d(vec3f(0.0, radius, 0.0), vec3f(1.0, -0.003, 0.0));
    let slide_2d = sweep_ground_2d(vec2f(0.0, radius), vec2f(1.0, -0.003));
    let press = sweep_ground_3d(vec3f(0.0, radius, 0.0), vec3f(1.0, -0.03, 0.0)).sweep;
    let press_2d = sweep_ground_2d(vec2f(0.0, radius), vec2f(1.0, -0.03)).sweep;
    return vec4(
        !slide.sweep.hit && slide.sweep.t == 1.0 && slide.samples >= 40u && slide.samples <= 51u,
        !slide_2d.sweep.hit && slide_2d.sweep.t == 1.0 && slide_2d.samples >= 40u && slide_2d.samples <= 51u,
        press.hit && press.t < 0.05,
        press_2d.hit && press_2d.t < 0.05,
    );
}

// The ball sinks 0.03 in all, more than the margin. But it touches the ground only halfway and
// ends 0.05 - 0.035 = 0.015 deep, less than the margin, so it completes the motion.
@expects(vec2(true))
fn test_sweep_allows_shallow_landing() -> vec2<bool> {
    let trace = sweep_ground_3d(vec3f(0.0, 0.065, 0.0), vec3f(1.0, -0.03, 0.0));
    let trace_2d = sweep_ground_2d(vec2f(0.0, 0.065), vec2f(1.0, -0.03));
    return vec2(
        !trace.sweep.hit && trace.sweep.t == 1.0 && trace.samples > 20u,
        !trace_2d.sweep.hit && trace_2d.sweep.t == 1.0 && trace_2d.samples > 20u,
    );
}

// A ball that starts 0.04 deep, twice the margin, can leave but can't sink further. A surface
// with an unknown direction never stops it.
@expects(vec4(true))
fn test_sweep_from_inside() -> vec4<bool> {
    let leave = sweep_ground_3d(vec3f(0.0, 0.01, 0.0), vec3f(0.0, 1.0, 0.0)).sweep;
    let sink = sweep_ground_3d(vec3f(0.0, 0.01, 0.0), vec3f(0.0, -1.0, 0.0)).sweep;
    let begun = sweep_begin_3d(vec3f(0.0), vec3f(1.0, 0.0, 0.0), radius, margin);
    let unknown = sweep_step_3d(begun, SurfaceSample_3d(-1.0, vec3f(0.0), vec3f(0.0)));
    let begun_2d = sweep_begin_2d(vec2f(0.0), vec2f(1.0, 0.0), radius, margin);
    let unknown_2d = sweep_step_2d(begun_2d, SurfaceSample_2d(-1.0, vec2f(0.0), vec2f(0.0)));
    return vec4(
        !leave.hit && leave.t == 1.0,
        sink.hit && sink.t == 0.0,
        !unknown.hit && abs(unknown.t - 0.02) < 1e-6,
        !unknown_2d.hit && abs(unknown_2d.t - 0.02) < 1e-6,
    );
}

// Once a sweep has hit something, a clear sample must not set it moving again.
@expects(vec2(true))
fn test_sweep_keeps_hit() -> vec2<bool> {
    let hit = sweep_wall_3d(vec3f(0.0), vec3f(20.0, 0.0, 0.0), 32u).sweep;
    let hit_2d = sweep_wall_2d(vec2f(0.0), vec2f(20.0, 0.0), 32u).sweep;
    let again = sweep_step_3d(hit, SurfaceSample_3d(3.0, vec3f(1.0, 0.0, 0.0), vec3f(0.0)));
    let again_2d = sweep_step_2d(hit_2d, SurfaceSample_2d(3.0, vec2f(1.0, 0.0), vec2f(0.0)));
    return vec2(
        hit.hit && again.hit && again.t == hit.t,
        hit_2d.hit && again_2d.hit && again_2d.t == hit_2d.t,
    );
}

// A still ball has nowhere to go. Stepping a finished sweep must not change it.
@expects(vec4(true))
fn test_sweep_done() -> vec4<bool> {
    let still = sweep_begin_3d(vec3f(1.0, 2.0, 3.0), vec3f(0.0), radius, margin);
    let still_2d = sweep_begin_2d(vec2f(1.0, 2.0), vec2f(0.0), radius, margin);
    let again = sweep_step_3d(still, SurfaceSample_3d(-1.0, vec3f(1.0, 0.0, 0.0), vec3f(0.0)));
    let again_2d = sweep_step_2d(still_2d, SurfaceSample_2d(-1.0, vec2f(1.0, 0.0), vec2f(0.0)));
    return vec4(
        sweep_done_3d(still) && !still.hit && all(sweep_point_3d(still) == vec3f(1.0, 2.0, 3.0)),
        sweep_done_2d(still_2d) && !still_2d.hit && all(sweep_point_2d(still_2d) == vec2f(1.0, 2.0)),
        again.t == 1.0 && !again.hit,
        again_2d.t == 1.0 && !again_2d.hit,
    );
}

// Throw 64 balls past or into a unit sphere at the origin. Relative to the sphere the ball's
// centre crosses a sphere of radius 1.05. The closest approach of each path decides the result:
// a gap must never count as a hit, and an overlap deeper than the margin always must.
@expects(vec4(true))
fn test_sweep_against_sphere() -> vec4<bool> {
    var result = vec4(true);
    var hits = 0u;
    var misses = 0u;
    for (var i = 0u; i < 64u; i++) {
        // Start between x = -3 and -2 and end between x = 2 and 3, up to 1.5 to each side.
        let before = 2.0 * hash_to_unit_vec3f(pcg3d(vec3u(i, 7u, 1u))) - 1.0;
        let after = 2.0 * hash_to_unit_vec3f(pcg3d(vec3u(i, 7u, 2u))) - 1.0;
        let start = vec3f(-2.5 + 0.5 * before.x, 1.5 * before.yz);
        let motion = vec3f(2.5 + 0.5 * after.x, 1.5 * after.yz) - start;

        var sweep = sweep_begin_3d(start, motion, radius, margin);
        for (var step = 0u; step < 64u && !sweep_done_3d(sweep); step++) {
            let point = sweep_point_3d(sweep);
            sweep = sweep_step_3d(sweep, SurfaceSample_3d(length(point) - 1.0, normalize(point), vec3f(0.0)));
        }

        let along = clamp(-dot(start, motion) / dot(motion, motion), 0.0, 1.0);
        let depth = 1.0 + radius - length(start + along * motion);
        let sunk = 1.0 + radius - length(sweep_point_3d(sweep));
        if sweep.hit {
            hits += 1u;
            result.x &= depth > -1e-5 && sunk > -1e-5 && sunk <= margin + 1e-5 && sweep.t <= along + 1e-5;
        } else {
            misses += 1u;
            result.y &= depth <= margin + 1e-5 && sweep.t == 1.0;
        }
    }
    result.z = hits >= 10u;
    result.w = misses >= 10u;
    return result;
}

// Both move along x: the ball by 10 and the wall by 4, starting at x = 5. The gap closes at the
// difference, 6, so first contact is at t = 4.94 / 6 = 0.8233. The ball is then at x = 8.233.
@expects(vec2(true))
fn test_sweep_moving_wall() -> vec2<bool> {
    let sweep = sweep_wall_3d(vec3f(0.0), vec3f(10.0 - 4.0, 0.0, 0.0), 32u).sweep;
    let x = 10.0 * sweep.t;
    return vec2(sweep.hit && sweep.t >= 0.82332 && sweep.t <= 0.8268, x >= 8.233 && x <= 8.268);
}

// The ball flies at 600 per second for 1/60 s, 10 units in all. The sweep puts it at the wall,
// where the contact reverses half its speed and moves it out to x = 4.94. Without the sweep
// it ends at x = 10 and the contact does nothing.
@expects(vec3(true))
fn test_sweep_then_contact() -> vec3<bool> {
    let velocity = vec3f(600.0, 0.0, 0.0);
    let bouncy = ContactMaterial(0.5, 0.0, 0.1, 1.0);
    let sweep = sweep_wall_3d(vec3f(0.0), velocity / 60.0, 32u).sweep;
    let stopped = ParticleState_3d(sweep_point_3d(sweep), velocity);
    let wall = SurfaceSample_3d(wall_distance(stopped.position.x), vec3f(-1.0, 0.0, 0.0), vec3f(0.0));
    let after = contact_resolve_3d(stopped, radius, wall, bouncy);

    let unswept = ParticleState_3d(vec3f(10.0, 0.0, 0.0), velocity);
    let beyond = SurfaceSample_3d(wall_distance(10.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    let missed = contact_resolve_3d(unswept, radius, beyond, bouncy);
    return vec3(
        abs(after.velocity.x + 300.0) < 1e-3,
        abs(after.position.x - 4.94) < 1e-5,
        missed.velocity.x == 600.0,
    );
}
