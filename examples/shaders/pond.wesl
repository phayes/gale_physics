//! A shallow raised pool that the capsule wades through.
//!
//! The water keeps two copies of its cells. Each step reads one and writes the other. Start
//! with zeroed buffers for still water.

import gale_physics::effects::water::{WaterCell, WaterMaterial, water_filled, water_step};
import nibe_gpu::memory::index::flatten_2d;
import package::scene::{GridStep, Scene, past_capsule_surface, random};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<uniform> step: GridStep;
@group(0) @binding(2) var<storage> old_cells: array<WaterCell>;
@group(0) @binding(3) var<storage, read_write> new_cells: array<WaterCell>;

/// Number of cells along x and z.
public const pond_size = vec2u(128u, 128u);
/// Distance between the centres of neighbouring cells, in metres.
public const pond_spacing = 0.025;
/// Lowest x and z of the pool, in metres.
public const pond_low = vec2f(-2.4, -0.2);
/// Height of the still water, in metres. The bottom lies at 0.
public const pond_level = 0.25;
/// Furthest that waves rise above or sink below the still water, in metres.
public const pond_highest_wave = 0.1;
/// Thickness of the walls around the pool, in metres.
public const pond_wall_thickness = 0.08;

/// Returns whether the pool is switched on and covers a place, given as x and z in metres.
/// `margin` widens the pool on all sides, in metres. Pass 0 for the water alone, or
/// `pond_wall_thickness` to include the walls.
@must_use
public fn pond_covers(scene: Scene, place: vec2f, margin: f32) -> bool {
    let low = pond_low - margin;
    let high = pond_low + vec2f(pond_size) * pond_spacing + margin;
    return scene.has_pond != 0u && all(place >= low) && all(place < high);
}

/// Returns where a place lies on the grid, in cells from the centre of the first cell along
/// x and z. Places outside the outermost centres move to the nearest of them.
@must_use
public fn pond_grid_place(place: vec2f) -> vec2f {
    return clamp((place - pond_low) / pond_spacing - 0.5, vec2f(0.0), vec2f(pond_size - 1u));
}

// Real waves in water this shallow travel at sqrt(9.8 * 0.25), or about 1.6 m/s.
const water = WaterMaterial(1.6, 0.5);

// Add up the parts of the column that the capsule fills. Two samples, each for one half of
// the depth, follow its rounded lower end. Count only a quarter of the result. The capsule
// stands on the bottom, and the whole of it would leave a hole through the pool behind it.
fn filled(centre: vec2f, seconds_ago: f32) -> f32 {
    const part = 0.5 * pond_level;
    var total = 0.0;
    for (var i = 0u; i < 2u; i++) {
        let point = vec3f(centre.x, (f32(i) + 0.5) * part, centre.y);
        total += water_filled(past_capsule_surface(scene, point, seconds_ago).distance, part, part);
    }
    return 0.25 * total;
}

// Update one cell. Walls surround the pool, so a missing neighbour has the cell's own
// height.
@compute @workgroup_size(8, 8)
fn step_pond(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= pond_size) {
        return;
    }
    let index = flatten_2d(id.xy, pond_size);
    let low = select(id.xy - 1u, id.xy, id.xy == vec2u(0u));
    let high = min(id.xy + 1u, pond_size - 1u);
    let centre = pond_low + (vec2f(id.xy) + 0.5) * pond_spacing;
    let filled_now = filled(centre, step.seconds_ago);

    // A capsule that already stands in a new pool must not splash.
    var old = old_cells[index];
    if step.is_new_pond != 0u {
        old.filled = filled_now;
    }
    var cell = water_step(
        old,
        vec2f(old_cells[flatten_2d(vec2u(low.x, id.y), pond_size)].height, old_cells[flatten_2d(vec2u(high.x, id.y), pond_size)].height),
        vec2f(old_cells[flatten_2d(vec2u(id.x, low.y), pond_size)].height, old_cells[flatten_2d(vec2u(id.x, high.y), pond_size)].height),
        filled_now,
        pond_spacing,
        water,
        step.dt,
    );

    // While it rains, about 400 drops per second each push one random cell down by 2 cm.
    if step.raining != 0u && random(index, step.index, 19u).x < 0.0002 {
        cell.height -= 0.02;
    }

    // Water piles up without limit around a capsule that moves as fast as the waves. Keep
    // crests below the rim, and troughs just as shallow so the average level stays the same.
    let limited = clamp(cell.height, -pond_highest_wave, pond_highest_wave);
    if limited != cell.height {
        cell.height = limited;
        cell.velocity = 0.0;
    }
    new_cells[index] = cell;
}
