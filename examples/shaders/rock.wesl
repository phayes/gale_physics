//! A half-buried rock whose shape is stored as a grid of distances.
//!
//! Collisions with a complicated shape are cheaper when its distances are calculated once and
//! stored. `bake_rock` fills the grid before the first frame. Effects then blend the eight
//! stored distances around a point, however complicated the shape is.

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

/// Returns the signed distance and outward direction from the rock at `point`, in metres. The
/// rock is stationary. Away from the surface the distance is an estimate, usually too short.
@must_use
public fn rock_surface(point: vec3f) -> SurfaceSample_3d {
    // Find the nearest place inside the grid, counted in grid points from the first.
    let place = (point - rock_low) / rock_spacing;
    let nearest = clamp(place, vec3f(0.0), vec3f(rock_grid_size - 1u));
    let low = min(vec3u(nearest), rock_grid_size - 2u);

    // Blend the eight distances around it.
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

    // Add the way to the grid for points outside it.
    return surface_from_grad_3d(sdf_extend_grad_3d(sample, (place - nearest) * rock_spacing), vec3f(0.0));
}

fn stored(low: vec3u, corner: vec3u) -> f32 {
    return rock_distances[flatten_3d(low + corner, rock_grid_size)];
}

/// Returns whether the rock is switched on and covers a place on the ground, given as x and z
/// in metres.
@must_use
public fn rock_covers(scene: Scene, place: vec2f) -> bool {
    return scene.has_rock != 0u && rock_surface(vec3f(place.x, 0.0, place.y)).distance < 0.0;
}
