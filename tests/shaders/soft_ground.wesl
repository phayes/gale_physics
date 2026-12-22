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
import nibe_gpu::geom::sphere::sphere_ray_interval;
import nibe_gpu::memory::index::flatten_2d;
import nibe_gpu::sdf::primitives::sdf_capsule_3d;

const size = vec2u(128u, 128u);
const spacing = 0.025;
const dt = 1.0 / 120.0;
const sand = GroundMaterial(0.2, 0.3, 0.65, 10.0);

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

// Look straight up from the lowest depth of the sand to 0.5 above the untouched surface.
fn underside(cell: vec2i) -> f32 {
    let bottom = vec3f((f32(cell.x) + 0.5) * spacing, -sand.depth, (f32(cell.y) + 0.5) * spacing);
    let hit = sphere_ray_interval(ball.xyz, ball.w, bottom, vec3f(0.0, 1.0, 0.0), 0.0, sand.depth + 0.5);
    return select(ground_open, bottom.y + hit.x, hit.x <= hit.y);
}

// Walk up the column to a capsule between the lowest depth of the ground and 0.5 above its
// untouched surface.
fn capsule_underside(column: vec3f, a: vec3f, b: vec3f, radius: f32, depth: f32) -> f32 {
    var y = -depth;
    for (var i = 0u; i < 32u && y < 0.5; i++) {
        let distance = sdf_capsule_3d(vec3f(column.x, y, column.z), a, b, radius);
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

    // Press whichever object is lower: the ball or a log that lies across the sand.
    let column = vec3f(f32(id.x) + 0.5, 0.0, f32(id.y) + 0.5) * spacing;
    let log = capsule_underside(column, vec3f(0.5, 0.05, 0.5), vec3f(2.5, 0.05, 0.5), 0.1, sand.depth);
    new_cells[flatten_2d(id.xy, size)] = ground_press(cell, min(underside(p), log), sand);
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
