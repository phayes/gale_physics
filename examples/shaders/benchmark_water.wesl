//! Benchmark one update of a square water grid with a ball partly submerged at its centre.

import gale_physics::effects::ripples::{RippleCell, RippleMaterial, ripple_filled, ripple_step};
import nibe_gpu::memory::index::flatten_2d;
import nibe_gpu::sdf::primitives::sdf_sphere;

/// Settings shared by the water and sand benchmarks. Match this layout in `demo/benchmark.js`.
public struct BenchmarkGrid {
    /// Ball centre in metres. The grid starts at x = 0 and z = 0. The undisturbed surface
    /// is at y = 0.
    ball: vec3f,
    /// Number of cells along each side.
    size: u32,
    /// Seconds per step.
    dt: f32,
}

@group(0) @binding(0) var<uniform> grid: BenchmarkGrid;
@group(0) @binding(1) var<storage> old_cells: array<RippleCell>;
@group(0) @binding(2) var<storage, read_write> new_cells: array<RippleCell>;

const spacing = 0.025;
const depth = 0.25;
const ball_radius = 0.3;
const water = RippleMaterial(1.6, 0.5);

fn height(cell: vec2u) -> f32 {
    return old_cells[flatten_2d(cell, vec2u(grid.size))].height;
}

// Update one cell. Waves reflect off the edges.
@compute @workgroup_size(8, 8)
fn step_water(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(grid.size)) {
        return;
    }
    let low = select(id.xy - 1u, id.xy, id.xy == vec2u(0u));
    let high = min(id.xy + 1u, vec2u(grid.size - 1u));
    let column = vec3f((f32(id.x) + 0.5) * spacing, -0.5 * depth, (f32(id.y) + 0.5) * spacing);
    let filled = ripple_filled(sdf_sphere(column - grid.ball, ball_radius), depth, depth);
    let index = flatten_2d(id.xy, vec2u(grid.size));
    new_cells[index] = ripple_step(
        old_cells[index],
        vec2f(height(vec2u(low.x, id.y)), height(vec2u(high.x, id.y))),
        vec2f(height(vec2u(id.x, low.y)), height(vec2u(id.x, high.y))),
        filled,
        spacing,
        water,
        grid.dt,
    );
}
