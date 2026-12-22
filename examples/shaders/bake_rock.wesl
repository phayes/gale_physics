//! Fill the rock's grid before the first frame, one signed distance per invocation.

import nibe_gpu::memory::index::unflatten_3d;
import nibe_gpu::rand::sample::sphere_direction;
import nibe_gpu::sdf::operators::sdf_smooth_intersection;
import nibe_gpu::sdf::primitives::{sdf_plane, sdf_sphere};
import package::rock::{rock_grid_size, rock_spacing};
import package::scene::random;

@group(0) @binding(0) var<storage, read_write> distances: array<f32>;

// Number of randomly oriented cuts before the final cut across the top.
const cuts = 18u;

// Estimate the signed distance at a point measured in metres from the rock's centre.
// Slice faces off a ball and round the edges over a few centimetres. Reuse the same
// random cuts at every grid point so all samples describe the same rock.
fn rock_distance(point: vec3f) -> f32 {
    var distance = sdf_sphere(point, 0.8);
    for (var i = 0u; i < cuts; i++) {
        let direction = sphere_direction(random(i, 0u, 20u).xy);
        let depth = mix(0.45, 0.72, random(i, 0u, 21u).x);
        distance = sdf_smooth_intersection(distance, sdf_plane(point, direction, -depth), 0.06);
    }

    // Flatten the top a little.
    return sdf_smooth_intersection(distance, sdf_plane(point, vec3f(0.0, 1.0, 0.0), -0.5), 0.1);
}

@compute @workgroup_size(64)
fn bake_rock(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&distances) {
        return;
    }
    let from_centre = vec3f(unflatten_3d(id.x, rock_grid_size)) - 0.5 * vec3f(rock_grid_size - 1u);
    distances[id.x] = rock_distance(from_centre * rock_spacing);
}
