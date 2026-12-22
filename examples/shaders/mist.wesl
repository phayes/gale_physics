//! Drift low mist across the field and push it aside where the capsule walks.
//!
//! Start with two zeroed buffers for an even layer. Read cells from one buffer, write the updated
//! cells to the other and swap them after each step.

import gale_physics::effects::mist::{Mist, MistCell, mist_flow, mist_push, mist_step};
import nibe_gpu::memory::index::flatten_2d;
import package::scene::{GridStep, Scene, field_size, past_capsule_surface};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<uniform> step: GridStep;
@group(0) @binding(2) var<storage> old_cells: array<MistCell>;
@group(0) @binding(3) var<storage, read_write> new_cells: array<MistCell>;

/// Number of cells along x and z.
public const mist_size = vec2u(160u, 160u);
/// Distance between the centres of neighbouring cells, in metres.
public const mist_spacing = field_size / f32(mist_size.x);

/// Speed of the mist as a share of the wind speed, because the ground slows the air above it. Match
/// `MIST_SPEED` in `demo/main.js`.
public const mist_speed = 0.35;

/// The look of the mist. Patches are 4 m wide and 1 m high.
public const mist_layer = Mist(0.45, 0.8, 5u, vec3f(64.0), vec3i(16, 64, 16));

/// Returns grid coordinates for a world position (x, z) in metres. The first cell centre is (0,
/// 0). Each axis counts cells and stops at the outermost centres.
@must_use
public fn mist_grid_place(place: vec2f) -> vec2f {
    return clamp((place + 0.5 * field_size) / mist_spacing - 0.5, vec2f(0.0), vec2f(mist_size - 1u));
}

// Return an old cell, or an even layer beyond the edge of the field.
fn mist_at(cell: vec2i) -> MistCell {
    if any(cell < vec2i(0)) || any(cell >= vec2i(mist_size)) {
        return MistCell();
    }
    return old_cells[flatten_2d(vec2u(cell), mist_size)];
}

// Update one cell.
@compute @workgroup_size(8, 8)
fn step_mist(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= mist_size) {
        return;
    }
    let cell = vec2i(id.xy);
    let here = mist_at(cell);

    // Add what flows in from one side and take away what flows out on the other, along x and z.
    let wind = mist_speed * scene.wind.velocity.xz;
    var gain = 0.0;
    for (var axis = 0u; axis < 2u; axis++) {
        let next = vec2i(vec2u(1u - axis, axis));
        gain += mist_flow(mist_at(cell - next), here, wind, vec2f(next), mist_spacing, step.dt);
        gain -= mist_flow(here, mist_at(cell + next), wind, vec2f(next), mist_spacing, step.dt);
    }
    let moved = mist_step(here, gain, 10.0, 0.6, step.dt);

    // Push the mist aside, as seen from half a metre above the ground.
    let place = (vec2f(id.xy) + 0.5) * mist_spacing - 0.5 * field_size;
    let surface = past_capsule_surface(scene, vec3f(place.x, 0.5, place.y), step.seconds_ago);
    new_cells[flatten_2d(id.xy, mist_size)] = mist_push(moved, surface, 0.8);
}
