// Roll a ball through soft ground: one entry point presses it in, the other spreads the
// displaced material.

import gale_physics::effects::soft_ground::{
    GroundCell,
    GroundMaterial,
    ground_open,
    ground_press,
    ground_refill,
    ground_slump,
    ground_spread
};
import nibe_gpu::memory::index::flatten_2d;
import nibe_gpu::sdf::primitives::sdf_sphere;

const size = vec2u(128u, 128u);
const spacing = 0.025;
const dt = 1.0 / 120.0;
const sand = GroundMaterial(0.2, 0.7, 0.5, 10.0);

// Centre and radius.
@group(0) @binding(0) var<uniform> ball: vec4f;
@group(0) @binding(1) var<storage> old_cells: array<GroundCell>;
@group(0) @binding(2) var<storage, read_write> new_cells: array<GroundCell>;

// At the edge of the grid, the cell itself takes the place of a missing neighbour.
fn neighbour(cell: vec2i, offset: vec2i) -> GroundCell {
    let other = cell + offset;
    let inside = all(other >= vec2i(0)) && all(other < vec2i(size));
    return old_cells[flatten_2d(vec2u(select(cell, other, inside)), size)];
}

// Walks up the column until it meets the ball.
fn ball_underside(column: vec3f) -> f32 {
    var y = -sand.depth;
    for (var i = 0u; i < 24u && y < 0.5; i++) {
        let distance = sdf_sphere(vec3f(column.x, y, column.z) - ball.xyz, ball.w);
        if distance < 0.001 {
            return y;
        }
        y += distance;
    }
    return ground_open;
}

@compute @workgroup_size(8, 8)
fn press_objects(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= size) {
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
    var cell = ground_slump(
        old_cells[flatten_2d(id.xy, size)],
        vec4f(a.height, b.height, c.height, d.height),
        vec4f(a.ceiling, b.ceiling, c.ceiling, d.ceiling),
        vec4f(e.height, f.height, g.height, h.height),
        vec4f(e.ceiling, f.ceiling, g.ceiling, h.ceiling),
        spacing,
        sand,
        dt,
    );
    cell = ground_refill(cell, 0.01, dt);
    let column = vec3f(f32(id.x) + 0.5, 0.0, f32(id.y) + 0.5) * spacing;
    new_cells[flatten_2d(id.xy, size)] = ground_press(cell, ball_underside(column), sand);
}

@compute @workgroup_size(8, 8)
fn spread_material(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= size) {
        return;
    }
    let p = vec2i(id.xy);
    new_cells[flatten_2d(id.xy, size)] = ground_spread(
        old_cells[flatten_2d(id.xy, size)],
        neighbour(p, vec2i(-1, 0)),
        neighbour(p, vec2i(1, 0)),
        neighbour(p, vec2i(0, -1)),
        neighbour(p, vec2i(0, 1)),
    );
}
