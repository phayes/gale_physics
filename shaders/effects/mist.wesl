//! Lay low mist over the ground that drifts with the wind and parts around moving objects.
//!
//! Divide the ground into square cells. Each stores how much mist stands above it and how it is being
//! pushed. An object that moves through pushes the mist aside, so it piles up in front and leaves a
//! gap behind. The wind carries piles and gaps along until they level out again.
//!
//! To draw the mist, step along each view ray through the lowest metres of air and add up
//! `mist_density`. The y axis points up.
//!
//! Allocate two buffers, each with one `MistCell` (16 bytes) per cell. Start with zeros for an even
//! layer. Read from one buffer and write to the other, then swap them after every step.
//!
//! ```wesl
//! import gale_physics::collision::surface::surface_from_grad_3d;
//! import gale_physics::effects::mist::{MistCell, mist_flow, mist_push, mist_step};
//! import nibe_gpu::memory::index::flatten_2d;
//! import nibe_gpu::sdf::gradient::sdf_sphere_grad;
//!
//! const size = vec2u(128u, 128u);
//! const spacing = 0.2;
//! const dt = 1.0 / 120.0;
//! const wind = vec2f(1.0, 0.0);
//!
//! // Centre and radius of a ball, then its velocity.
//! @group(0) @binding(0) var<uniform> ball: array<vec4f, 2>;
//! @group(0) @binding(1) var<storage> old_cells: array<MistCell>;
//! @group(0) @binding(2) var<storage, read_write> new_cells: array<MistCell>;
//!
//! // Beyond the edge of the grid lies an even layer.
//! fn cell(p: vec2i) -> MistCell {
//!     if any(p < vec2i(0)) || any(p >= vec2i(size)) {
//!         return MistCell();
//!     }
//!     return old_cells[flatten_2d(vec2u(p), size)];
//! }
//!
//! @compute @workgroup_size(8, 8)
//! fn step_mist(@builtin(global_invocation_id) id: vec3u) {
//!     let p = vec2i(id.xy);
//!     let here = cell(p);
//!     let west = cell(p - vec2i(1, 0));
//!     let east = cell(p + vec2i(1, 0));
//!     let north = cell(p - vec2i(0, 1));
//!     let south = cell(p + vec2i(0, 1));
//!
//!     // Add what flows in on two sides and take away what flows out on the others.
//!     let gain = mist_flow(west, here, wind, vec2f(1.0, 0.0), spacing, dt)
//!         - mist_flow(here, east, wind, vec2f(1.0, 0.0), spacing, dt)
//!         + mist_flow(north, here, wind, vec2f(0.0, 1.0), spacing, dt)
//!         - mist_flow(here, south, wind, vec2f(0.0, 1.0), spacing, dt);
//!     let next = mist_step(here, gain, 8.0, 0.5, dt);
//!
//!     // Push the mist aside where the ball passes.
//!     let point = vec3f((f32(p.x) + 0.5) * spacing, 0.3, (f32(p.y) + 0.5) * spacing);
//!     let surface = surface_from_grad_3d(sdf_sphere_grad(point - ball[0].xyz, ball[0].w), ball[1].xyz);
//!     new_cells[flatten_2d(id.xy, size)] = mist_push(next, surface, 0.4);
//! }
//! ```
//!
//! ### Choose the step
//!
//! In one step, mist moves by at most a quarter of a cell. To keep up with the wind, choose a step of
//! at most `0.25 * spacing / speed` seconds. Faster mist lags behind, but none is lost and the grid
//! stays stable.
//!
//! Small piles and gaps blur as they drift. Use smaller cells to keep them sharp for longer.
//!
//! ### Follow the player
//!
//! If the grid moves with the player, start cells that enter it with zeros. They match the even layer
//! beyond the edge.

import gale_physics::collision::surface::SurfaceSample_3d;
import nibe_gpu::noise::gradient::gradient_noise_periodic_3d;

/// The mist above one square of ground. Zeros mean an even layer at rest.
public struct MistCell {
    /// Velocity (x, z) that passing objects gave the mist, in length units per second. Add the wind
    /// to get its full velocity.
    push: vec2f,
    /// How much more mist than usual stands here, as a share of the usual amount. It is 0 in an even
    /// layer, -1 where all mist is gone and 1 where there is twice as much.
    excess: f32,
}

/// The look of a layer of mist.
public struct Mist {
    /// Height in length units at which the mist is 37% as dense as at the ground. Must be positive.
    height: f32,
    /// How patchy the mist is, from 0 for an even layer to 1 for patches with clear air between.
    patchiness: f32,
    /// Selects the pattern of patches.
    seed: u32,
    /// Distance in length units after which the patches repeat along each axis. Must be positive.
    period: vec3f,
    /// Number of patches per period along each axis, from 1 to 2048. Patches 2 to 5 m wide and about
    /// 1 m high look natural.
    cells: vec3i,
}

/// Returns how much mist moves from the `first` cell to its neighbour, the `second`, in one step, as a
/// share of the usual amount in a cell. Negative values move the other way.
///
/// `wind` is the air velocity (x, z) at the edge between the cells, in length units per second.
/// `direction` is the unit vector that points from the first to the second. `spacing` is the distance
/// between their centres and must be positive. `dt` is the length of the step in seconds and must
/// be nonnegative.
///
/// Add the result to one cell and take it from the other, so the total stays the same. Call it with
/// the same arguments for both cells. A cell can lose at most a quarter of its mist through each
/// side.
@must_use
public fn mist_flow(first: MistCell, second: MistCell, wind: vec2f, direction: vec2f, spacing: f32, dt: f32) -> f32 {
    // Move the mist of the cell that the air comes from.
    let speed = dot(wind + 0.5 * (first.push + second.push), direction);
    let share = clamp(speed * dt / spacing, -0.25, 0.25);
    return share * (1.0 + select(second.excess, first.excess, share > 0.0));
}

/// Returns the cell after `dt` seconds in which it gained `gain`, the sum of `mist_flow` over its four
/// sides. Count flows out of the cell as negative.
///
/// Piles and gaps level out over about `refill_time` seconds, and mist that was pushed comes to rest
/// over about `calm_time` seconds. Both must be positive. Use about 10 and 0.5. `dt` must be
/// nonnegative.
@must_use
public fn mist_step(cell: MistCell, gain: f32, refill_time: f32, calm_time: f32, dt: f32) -> MistCell {
    return MistCell(cell.push * exp(-dt / calm_time), (cell.excess + gain) * exp(-dt / refill_time));
}

/// Returns the cell after an object moved the mist aside.
///
/// `surface` is the object's surface as seen from a point in the mist above the middle of the cell.
/// The object pushes mist out of its way where it moves towards it, within `reach` length units of
/// the surface. `reach` must be positive. Use at least the spacing of the cells. An object at rest
/// does nothing.
@must_use
public fn mist_push(cell: MistCell, surface: SurfaceSample_3d, reach: f32) -> MistCell {
    // Bring the mist up to the speed at which the surface approaches, fading with distance.
    let normal = surface.normal.xz;
    let approach = max(dot(surface.velocity.xz - cell.push, normal), 0.0);
    let share = clamp(1.0 - surface.distance / reach, 0.0, 1.0);
    return MistCell(cell.push + normal * (approach * share), cell.excess);
}

/// Returns the density of the mist at a point, from 0 for clear air to at most 2. In an even layer
/// without patches it is 1 at the ground. Multiply it by an extinction per length unit to draw it.
/// About 0.3 per metre gives light mist and 1.5 thick fog.
///
/// `height` is the height of the point above the ground and `excess` the value of `MistCell` there.
/// Blend it between the four nearest cells to avoid visible squares. Mist gets higher where it piles
/// up and lower where it was pushed away.
///
/// `drift` is how far the wind has carried the patches, in length units. Use the `drift` of a
/// `gale_physics::fields::wind::Wind` and give the mist the same `period`, so that the patches repeat
/// without a jump.
@must_use
public fn mist_density(point: vec3f, height: f32, excess: f32, mist: Mist, drift: vec3f) -> f32 {
    let top = mist.height * (1.0 + excess);
    if top <= 0.0 {
        return 0.0;
    }
    let layer = exp(-pow(max(height, 0.0) / top, 2.0));

    // Break up the layer with large patches that have finer edges.
    let place = (point - drift) / mist.period * vec3f(mist.cells);
    let patches = 3.2 * gradient_noise_periodic_3d(place, mist.cells, mist.seed)
        + 1.6 * gradient_noise_periodic_3d(2.0 * place, 2 * mist.cells, mist.seed + 1u);
    return layer * clamp(1.0 + mist.patchiness * patches, 0.0, 2.0);
}
