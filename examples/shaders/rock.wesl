//! Draw a half-buried rock and test for contact using the same grid of signed distances.
//!
//! Run `bake_rock` once before the first frame. Each sample then blends the distances at
//! eight grid points instead of repeating all the cuts that shape the rock.

import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d};
import nibe_gpu::math::interpolation::trilinear_grad;
import nibe_gpu::memory::index::flatten_3d;
import nibe_gpu::sdf::gradient::sdf_extend_grad_3d;
import package::scene::Scene;

/// Signed distance from each grid point to the rock in metres, negative inside. x changes
/// fastest, then y, then z.
@group(0) @binding(13) var<storage> rock_distances: array<f32>;

/// Number of stored distances along x, y and z.
public const rock_grid_size = vec3u(33u, 33u, 33u);
/// Distance between neighbouring grid points, in metres.
public const rock_spacing = 0.0625;
/// Centre of the rock and its grid, in metres.
public const rock_centre = vec3f(0.0, 0.1, 4.4);

/// Position of the first grid point, in metres.
public const rock_low = rock_centre - 0.5 * rock_spacing * vec3f(rock_grid_size - 1u);

/// Returns a contact sample for the stationary rock at world position `point`, in metres.
/// The estimated distance is negative inside the rock and can fall short of the true
/// distance far from the surface. The normal points outwards or is zero if the sample
/// gives no usable direction.
@must_use
public fn rock_surface(point: vec3f) -> SurfaceSample_3d {
    // Clamp the sample to the grid. At the last grid point, use the cell just before it
    // so all eight corners are available.
    let place = (point - rock_low) / rock_spacing;
    let nearest = clamp(place, vec3f(0.0), vec3f(rock_grid_size - 1u));
    let low = min(vec3u(nearest), rock_grid_size - 2u);

    // Blend the eight corner distances and find the direction of increasing distance.
    let sample = trilinear_grad(
        stored(low, vec3u(0u, 0u, 0u)),
        stored(low, vec3u(1u, 0u, 0u)),
        stored(low, vec3u(0u, 1u, 0u)),
        stored(low, vec3u(1u, 1u, 0u)),
        stored(low, vec3u(0u, 0u, 1u)),
        stored(low, vec3u(1u, 0u, 1u)),
        stored(low, vec3u(0u, 1u, 1u)),
        stored(low, vec3u(1u, 1u, 1u)),
        nearest - vec3f(low),
        vec3f(rock_spacing),
    );

    // Outside the grid, combine the boundary sample with the offset from the boundary.
    return surface_from_grad_3d(sdf_extend_grad_3d(sample, (place - nearest) * rock_spacing), vec3f(0.0));
}

fn stored(low: vec3u, corner: vec3u) -> f32 {
    return rock_distances[flatten_3d(low + corner, rock_grid_size)];
}

/// Returns whether the rock is enabled and the ground point at `place` lies inside it.
/// Pass the x and z coordinates in metres. A point exactly on the surface counts as outside.
@must_use
public fn rock_covers(scene: Scene, place: vec2f) -> bool {
    // The whole rock lies inside the grid, so skip the samples for places outside it.
    let half_size = 0.5 * rock_spacing * vec2f(rock_grid_size.xz - 1u);
    if scene.has_rock == 0u || any(abs(place - rock_centre.xz) > half_size) {
        return false;
    }
    return rock_surface(vec3f(place.x, 0.0, place.y)).distance < 0.0;
}
