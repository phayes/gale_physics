// Run `step_fire` once to update the flame and its light as a ball passes through it.
// Then run `draw` to write the flame's opacity along each view ray.

import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d};
import gale_physics::effects::flame::{
    Flame,
    FlameLight,
    FlameState,
    flame_bounds,
    flame_light,
    flame_part,
    flame_push,
    flame_sample,
    flame_step
};
import nibe_gpu::geom::box::box_ray_interval_3d;
import nibe_gpu::light::medium::beer_lambert;
import nibe_gpu::sdf::gradient::sdf_sphere_grad;

struct Fire {
    flame: Flame,
    // Centre of the flame's base in world space.
    base: vec3f,
    dt: f32,
    wind: vec3f,
    ball_radius: f32,
    ball: vec3f,
    ball_velocity: vec3f,
}

// A ray in world space with a direction of length 1.
struct Ray {
    origin: vec3f,
    direction: vec3f,
}

@group(0) @binding(0) var<uniform> fire: Fire;
@group(0) @binding(1) var<storage, read_write> state: FlameState;
@group(0) @binding(2) var<storage, read_write> light: FlameLight;
@group(0) @binding(3) var<storage> rays: array<Ray>;
@group(0) @binding(4) var<storage, read_write> glow: array<f32>;

const reach = 0.3;

fn ball_surface(point: vec3f) -> SurfaceSample_3d {
    return surface_from_grad_3d(sdf_sphere_grad(point - fire.ball, fire.ball_radius), fire.ball_velocity);
}

@compute @workgroup_size(1)
fn step_fire() {
    let middle = fire.base + vec3f(0.0, 0.5 * fire.flame.height, 0.0);
    state = flame_step(state, fire.flame, fire.wind + flame_push(ball_surface(middle), reach), fire.dt);
    light = flame_light(fire.flame, state);
}

@compute @workgroup_size(64)
fn draw(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&rays), arrayLength(&glow)) {
        return;
    }
    let ray = rays[id.x];
    var box = flame_bounds(fire.flame, state);
    box.low -= reach;
    box.high += reach;
    let span = box_ray_interval_3d(box, ray.origin - fire.base, ray.direction, 0.0, 100.0);
    let step = max(span.y - span.x, 0.0) / 32.0;
    var depth = 0.0;
    for (var i = 0u; i < 32u; i++) {
        let point = ray.origin + (span.x + (f32(i) + 0.5) * step) * ray.direction;
        let parted = flame_part(point, ball_surface(point), reach);
        depth += 4.0 * step * parted.share * flame_sample(parted.point - fire.base, fire.flame, state).density;
    }
    glow[id.x] = beer_lambert(depth).opacity;
}
