// Drift mist past a moving ball, then work out how much of it lies above each cell.

import gale_physics::collision::surface::surface_from_grad_3d;
import gale_physics::effects::mist::{Mist, MistCell, mist_density, mist_flow, mist_push, mist_step};
import nibe_gpu::memory::index::flatten_2d;
import nibe_gpu::sdf::gradient::sdf_sphere_grad;

const size = vec2u(64u, 64u);
const spacing = 0.2;

struct Air {
    wind: vec2f,
    dt: f32,
    ball_radius: f32,
    ball: vec3f,
    ball_velocity: vec3f,
    drift: vec3f,
    mist: Mist,
}

@group(0) @binding(0) var<uniform> air: Air;
@group(0) @binding(1) var<storage> old_cells: array<MistCell>;
@group(0) @binding(2) var<storage, read_write> new_cells: array<MistCell>;
@group(0) @binding(3) var<storage, read_write> columns: array<f32>;

fn mist_at(p: vec2i) -> MistCell {
    if any(p < vec2i(0)) || any(p >= vec2i(size)) {
        return MistCell();
    }
    return old_cells[flatten_2d(vec2u(p), size)];
}

@compute @workgroup_size(8, 8)
fn step_mist(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= size) {
        return;
    }
    let p = vec2i(id.xy);
    let here = mist_at(p);
    var gain = 0.0;
    for (var axis = 0u; axis < 2u; axis++) {
        let step = vec2i(vec2u(1u - axis, axis));
        gain += mist_flow(mist_at(p - step), here, air.wind, vec2f(step), spacing, air.dt);
        gain -= mist_flow(here, mist_at(p + step), air.wind, vec2f(step), spacing, air.dt);
    }
    let next = mist_step(here, gain, 10.0, 0.5, air.dt);
    let point = vec3f((f32(p.x) + 0.5) * spacing, 0.3, (f32(p.y) + 0.5) * spacing);
    let surface = surface_from_grad_3d(sdf_sphere_grad(point - air.ball, air.ball_radius), air.ball_velocity);
    new_cells[flatten_2d(id.xy, size)] = mist_push(next, surface, 0.4);
}

@compute @workgroup_size(8, 8)
fn add_up(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= size) {
        return;
    }
    let index = flatten_2d(id.xy, size);
    var total = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let height = (f32(i) + 0.5) * 0.1;
        let point = vec3f((f32(id.x) + 0.5) * spacing, height, (f32(id.y) + 0.5) * spacing);
        total += 0.1 * mist_density(point, height, old_cells[index].excess, air.mist, air.drift);
    }
    columns[index] = total;
}
