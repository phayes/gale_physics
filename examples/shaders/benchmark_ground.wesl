//! Benchmark a ball pressing into sand on a square grid. Each update runs `press_ground`
//! once and `spread_ground` twice.

import gale_physics::effects::soft_ground::{
    GroundCell,
    GroundMaterial,
    ground_open,
    ground_press,
    ground_refill,
    ground_slump,
    ground_spread
};
import nibe_gpu::geom::sphere::sphere_ray_interval;
import nibe_gpu::memory::index::flatten_2d;
import package::benchmark_water::BenchmarkGrid;

@group(0) @binding(0) var<uniform> grid: BenchmarkGrid;
@group(0) @binding(1) var<storage> old_cells: array<GroundCell>;
@group(0) @binding(2) var<storage, read_write> new_cells: array<GroundCell>;

const spacing = 0.025;
const ball_radius = 0.3;
const sand = GroundMaterial(0.2, 0.3, 0.65, 10.0);

// Treat the edge of the grid as a wall.
fn neighbour(cell: vec2i, offset: vec2i) -> GroundCell {
    let other = clamp(cell + offset, vec2i(0), vec2i(i32(grid.size) - 1));
    return old_cells[flatten_2d(vec2u(select(cell, other, all(other == cell + offset))), vec2u(grid.size))];
}

fn underside(cell: vec2i) -> f32 {
    let bottom = vec3f((f32(cell.x) + 0.5) * spacing, -sand.depth, (f32(cell.y) + 0.5) * spacing);
    let hit = sphere_ray_interval(grid.ball, ball_radius, bottom, vec3f(0.0, 1.0, 0.0), 0.0, sand.depth + 0.5);
    return select(ground_open, bottom.y + hit.x, hit.x <= hit.y);
}

// Let sand slide down steep slopes and old marks fade before pressing the ball into the sand.
@compute @workgroup_size(8, 8)
fn press_ground(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(grid.size)) {
        return;
    }
    let p = vec2i(id.xy);
    let a = neighbour(p, vec2i(-1, 0));
    let b = neighbour(p, vec2i(1, 0));
    let c = neighbour(p, vec2i(0, -1));
    let d = neighbour(p, vec2i(0, 1));
    let e = neighbour(p, vec2i(-1, -1));
    let f = neighbour(p, vec2i(1, -1));
    let g = neighbour(p, vec2i(-1, 1));
    let h = neighbour(p, vec2i(1, 1));
    let index = flatten_2d(id.xy, vec2u(grid.size));
    var cell = ground_slump(
        old_cells[index],
        vec4f(a.height, b.height, c.height, d.height),
        vec4f(a.ceiling, b.ceiling, c.ceiling, d.ceiling),
        vec4f(e.height, f.height, g.height, h.height),
        vec4f(e.ceiling, f.ceiling, g.ceiling, h.ceiling),
        spacing,
        sand,
        grid.dt,
    );
    cell = ground_refill(cell, 0.01, grid.dt);
    new_cells[index] = ground_press(cell, underside(p), sand);
}

// Let some loose sand settle. The rest can travel at most one cell per pass.
@compute @workgroup_size(8, 8)
fn spread_ground(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(grid.size)) {
        return;
    }
    let p = vec2i(id.xy);
    let index = flatten_2d(id.xy, vec2u(grid.size));
    new_cells[index] = ground_spread(
        old_cells[index],
        neighbour(p, vec2i(-1, 0)),
        neighbour(p, vec2i(1, 0)),
        neighbour(p, vec2i(0, -1)),
        neighbour(p, vec2i(0, 1)),
    );
}
