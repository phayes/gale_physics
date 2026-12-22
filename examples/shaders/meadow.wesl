//! Bend the distant grass with one coarse grid instead of simulating every blade.
//!
//! Each cell simulates one sample plant, and drawing blends the four samples around a blade.
//! Close to the camera, blades keep their own motion. Start with a zeroed buffer for upright,
//! still plants.

import gale_physics::effects::grass::{GrassContactLimits, grass_contact, grass_curve};
import gale_physics::effects::vegetation::{VegetationCell, vegetation_shape, vegetation_step, vegetation_trample};
import gale_physics::fields::wind::wind_velocity;
import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;
import nibe_gpu::memory::index::unflatten_2d;
import package::grass::{grass_spring, wind_drag_rate};
import package::scene::{Scene, capsule_surface, field_size};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> cells: array<VegetationCell>;

/// Number of cells along x and z.
public const meadow_size = vec2u(96u, 96u);
/// Length of the sample plants in metres, the average of the real blades.
public const meadow_length = 0.5;

// Distance between the centres of neighbouring cells, in metres.
const spacing = field_size / f32(meadow_size.x);

/// Returns where a place lies on the grid, in cells from the centre of the first cell along
/// x and z. Places outside the outermost centres move to the nearest of them.
@must_use
public fn meadow_grid_place(place: vec2f) -> vec2f {
    return clamp((place + 0.5 * field_size) / spacing - 0.5, vec2f(0.0), vec2f(meadow_size - 1u));
}

/// Returns how much a blade with its root at `root` follows the grid: 0 for blades that only
/// have their own motion, 1 for distant ones and a value between where the two blend.
@must_use
public fn meadow_share(scene: Scene, root: vec3f) -> f32 {
    return select(0.0, smoothstep(7.0, 9.0, distance(root, scene.camera)), scene.has_meadow != 0u);
}

// Update one cell. The capsule leaves a path that lasts for a few seconds.
@compute @workgroup_size(64)
fn step_meadow(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&cells) {
        return;
    }
    let place = (vec2f(unflatten_2d(id.x, meadow_size)) + 0.5) * spacing - 0.5 * field_size;
    let shape = vegetation_shape(vec3f(place.x, 0.0, place.y), meadow_length);

    // Sample the wind halfway up, as for single blades.
    let wind = wind_velocity(shape.root + vec3f(0.0, 0.5 * meadow_length, 0.0), scene.wind);
    var cell = vegetation_step(shape, cells[id.x], wind_drag_rate * wind, grass_spring(), 0.3, scene.dt);

    // Widen the capsule by half the diagonal of a cell, so it cannot slip between two upright
    // plants. It stands upright and is taller than the grass, so it never passes overhead.
    const radius = 0.71 * spacing;
    let limits = GrassContactLimits(0.2 * meadow_length, 8.0);
    let tip = quadratic_bezier_point_vec3f(grass_curve(shape, cell.sway.position), 1.0);
    cell.sway = grass_contact(shape, cell.sway, 1.0, radius, capsule_surface(scene, tip), limits);
    let rest = quadratic_bezier_point_vec3f(grass_curve(shape, cell.lean), 1.0);
    cells[id.x] = vegetation_trample(shape, cell, 1.0, radius, capsule_surface(scene, rest), 4.0, scene.dt);
}
