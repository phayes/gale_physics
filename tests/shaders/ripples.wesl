// Update ripples from a moving ball. Reflect waves on three sides and damp them on the fourth
// to suggest open water.

import gale_physics::effects::ripples::{
    RippleCell,
    RippleMaterial,
    ripple_edge_damping,
    ripple_filled,
    ripple_step,
    ripple_wave_speed
};
import nibe_gpu::memory::index::flatten_2d;
import nibe_gpu::sdf::primitives::sdf_sphere;

struct Pool {
    // Centre of the ball in world space. The resting surface lies at y = 0 and the first
    // cell's corner at the origin.
    ball: vec3f,
    radius: f32,
    size: vec2u,
    spacing: f32,
    dt: f32,
    material: RippleMaterial,
}

@group(0) @binding(0) var<uniform> pool: Pool;
@group(0) @binding(1) var<storage> old_cells: array<RippleCell>;
@group(0) @binding(2) var<storage, read_write> new_cells: array<RippleCell>;

// Clamping the coordinate turns the edges into walls.
fn height(cell: vec2i) -> f32 {
    return old_cells[flatten_2d(vec2u(clamp(cell, vec2i(0), vec2i(pool.size) - 1)), pool.size)].height;
}

fn filled_column(top: vec3f) -> f32 {
    const part = 0.4 / 8.0;
    var filled = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let point = top - vec3f(0.0, (f32(i) + 0.5) * part, 0.0);
        filled += ripple_filled(sdf_sphere(point - pool.ball, pool.radius), part, pool.spacing);
    }
    return filled;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= pool.size) {
        return;
    }
    let p = vec2i(id.xy);
    let top = vec3f(f32(id.x) + 0.5, 0.0, f32(id.y) + 0.5) * pool.spacing;

    // Absorb waves over the last 16 cells along x using the speed after limiting.
    var material = pool.material;
    let edge_distance = f32(pool.size.x) * pool.spacing - top.x;
    let wave_speed = ripple_wave_speed(material.speed, pool.spacing, pool.dt);
    material.damping += ripple_edge_damping(edge_distance, 16.0 * pool.spacing, wave_speed);

    let i = flatten_2d(id.xy, pool.size);
    new_cells[i] = ripple_step(
        old_cells[i],
        vec2f(height(p - vec2i(1, 0)), height(p + vec2i(1, 0))),
        vec2f(height(p - vec2i(0, 1)), height(p + vec2i(0, 1))),
        filled_column(top),
        pool.spacing,
        material,
        pool.dt,
    );
}
