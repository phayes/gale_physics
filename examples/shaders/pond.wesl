//! Make ripples as rain falls and the capsule wades through a shallow raised pool.
//!
//! Start with two zeroed buffers for still water. Read cells from one buffer, write the updated
//! cells to the other and swap them after each step.

import gale_physics::effects::ripples::{RippleCell, RippleMaterial, ripple_filled, ripple_step};
import nibe_gpu::memory::index::flatten_2d;
import package::scene::{GridStep, Scene, past_capsule_surface, random};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<uniform> step: GridStep;
@group(0) @binding(2) var<storage> old_cells: array<RippleCell>;
@group(0) @binding(3) var<storage, read_write> new_cells: array<RippleCell>;

/// Number of cells along x and z.
public const pond_size = vec2u(128u, 128u);
/// Distance between the centres of neighbouring cells, in metres.
public const pond_spacing = 0.025;
/// Lowest x and z of the pool, in metres.
public const pond_low = vec2f(-2.4, -0.2);
/// Height of the still water, in metres. The bottom lies at 0.
public const pond_level = 0.25;
/// Maximum height above or depth below the resting surface, in metres.
public const pond_highest_wave = 0.1;
/// Thickness of the walls around the pool, in metres.
public const pond_wall_thickness = 0.08;

/// An upright box used both to draw a pool wall and to check for collisions.
public struct PondWall {
    /// Centre in world space, in metres.
    centre: vec3f,
    /// Half the size along x, y and z, in metres.
    half_size: vec3f,
}

/// Returns a pool wall with its top 2 cm above the highest allowed wave. Use `side` 0 or 1
/// for the low or high x edge, and 2 or 3 for the low or high z edge.
@must_use
public fn pond_wall(side: u32) -> PondWall {
    // Extend the first two walls past the water to fill the corners.
    const thickness = pond_wall_thickness;
    const half_height = 0.5 * (pond_level + pond_highest_wave + 0.02);
    let extent = vec2f(pond_size) * pond_spacing;
    let along_z = side < 2u;
    let far = f32(side % 2u);
    let centre = pond_low + select(vec2f(0.5, far), vec2f(far, 0.5), along_z) * extent
        + select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), along_z) * (far - 0.5) * thickness;
    let half_size = select(
        vec2f(0.5 * extent.x, 0.5 * thickness),
        vec2f(0.5 * thickness, 0.5 * extent.y + thickness),
        along_z,
    );
    return PondWall(vec3f(centre.x, half_height, centre.y), vec3f(half_size.x, half_height, half_size.y));
}

/// Returns whether the enabled pool covers `place`, given as (x, z) in metres. Extend each side
/// by `margin` metres. Use 0 for water alone or `pond_wall_thickness` to include the walls.
@must_use
public fn pond_covers(scene: Scene, place: vec2f, margin: f32) -> bool {
    let low = pond_low - margin;
    let high = pond_low + vec2f(pond_size) * pond_spacing + margin;
    return scene.has_pond != 0u && all(place >= low) && all(place < high);
}

/// Returns grid coordinates for a world position (x, z) in metres. The first cell centre is (0,
/// 0). Each axis counts cells and stops at the outermost centres.
@must_use
public fn pond_grid_place(place: vec2f) -> vec2f {
    return clamp((place - pond_low) / pond_spacing - 0.5, vec2f(0.0), vec2f(pond_size - 1u));
}

// Estimate the shallow-water wave speed as sqrt(9.8 * 0.25), about 1.6 m/s.
const water = RippleMaterial(1.6, 0.5);

// Sample the middle of each half of the water column to estimate how much the rounded capsule
// displaces. Use a quarter of that length to keep the wake shallow as the capsule walks along
// the bottom.
fn filled(centre: vec2f, seconds_ago: f32) -> f32 {
    const part = 0.5 * pond_level;
    var total = 0.0;
    for (var i = 0u; i < 2u; i++) {
        let point = vec3f(centre.x, (f32(i) + 0.5) * part, centre.y);
        total += ripple_filled(past_capsule_surface(scene, point, seconds_ago).distance, part, part);
    }
    return 0.25 * total;
}

// Update one cell. Repeat its height for missing neighbours so waves reflect off the walls.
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

    // On the first step, count the capsule as already submerged to avoid an initial wave.
    var old = old_cells[index];
    if step.is_new_pond != 0u {
        old.filled = filled_now;
    }
    var cell = ripple_step(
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

    // A capsule moving near wave speed can keep pushing the same crest higher. Limit crests to
    // below the rim, apply the same limit to dips and stop vertical motion at either limit.
    let limited = clamp(cell.height, -pond_highest_wave, pond_highest_wave);
    if limited != cell.height {
        cell.height = limited;
        cell.velocity = 0.0;
    }
    new_cells[index] = cell;
}
