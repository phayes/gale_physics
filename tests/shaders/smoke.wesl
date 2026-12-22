// Run `drift` to release smoke from a chimney and move it around a ball.
// Then run `block_light` to find the optical depth at each puff's centre.

import gale_physics::collision::contact::contact_project_3d;
import gale_physics::collision::surface::surface_from_grad_3d;
import gale_physics::effects::smoke::{smoke_length, smoke_optical_depth, smoke_width};
import nibe_gpu::sdf::gradient::sdf_sphere_grad;

struct Trail {
    // Where new smoke appears.
    source: vec3f,
    dt: f32,
    air_velocity: vec3f,
    // Advance this index by one each step, wrapping to zero at the end of the buffer.
    newest: u32,
    ball: vec3f,
    ball_radius: f32,
}

struct Point {
    position: vec3f,
    age: f32,
}

@group(0) @binding(0) var<uniform> trail: Trail;
@group(0) @binding(1) var<storage, read_write> points: array<Point>;
@group(0) @binding(2) var<storage, read_write> depths: array<f32>;

@compute @workgroup_size(64)
fn drift(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&points) {
        return;
    }
    if id.x == trail.newest {
        points[id.x] = Point(trail.source, 0.0);
        return;
    }
    let point = points[id.x];
    let moved = point.position + trail.air_velocity * trail.dt;
    let surface = surface_from_grad_3d(sdf_sphere_grad(moved - trail.ball, trail.ball_radius), vec3f(0.0));
    let resolved = contact_project_3d(moved, point.position, 0.02, surface, 0.0, 0.1, trail.dt);
    points[id.x] = Point(resolved.position, point.age + trail.dt);
}

@compute @workgroup_size(64)
fn block_light(@builtin(global_invocation_id) id: vec3u) {
    let count = arrayLength(&points);
    if id.x >= min(count, arrayLength(&depths)) {
        return;
    }
    let point = points[id.x];

    // Use the gap to the next puff to stretch this one. For the newest puff, use the
    // distance to the chimney.
    let next = select(points[(id.x + 1u) % count].position, trail.source, id.x == trail.newest);
    let width = smoke_width(0.05, 0.01, point.age);
    let size = vec2f(smoke_length(width, distance(point.position, next)), width);
    depths[id.x] = smoke_optical_depth(0.005, size, vec2f(0.0));
}
