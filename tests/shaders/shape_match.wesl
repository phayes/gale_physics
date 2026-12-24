// Drop jelly cubes on the ground, one per invocation.

import gale_physics::collision::contact::contact_project_3d;
import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::constraints::shape_match::{
    ShapeSums_3d,
    shape_match_add_3d,
    shape_match_goal_3d,
    shape_match_merge_3d,
    shape_match_pull_3d,
    shape_match_rest_inverse_3d,
    shape_match_rigid_3d,
    shape_match_stretchy_3d
};
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};

const corner_count = 8u;

struct Cube {
    corners: array<ParticleState_3d, corner_count>,
    // Point to draw at the centre of the upper face.
    top: vec3f,
}

@group(0) @binding(0) var<uniform> stretch: f32;
@group(0) @binding(1) var<storage, read_write> cubes: array<Cube>;

fn corner(i: u32) -> vec3f {
    return 0.1 * (vec3f(vec3u(i, i >> 1u, i >> 2u) & vec3u(1u)) - 0.5);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&cubes) {
        return;
    }
    let dt = 1.0 / 240.0;

    // Add the lower and upper corners separately, then merge them.
    var moved = array<vec3f, corner_count>();
    var halves = array<ShapeSums_3d, 2>();
    var rest_sums = ShapeSums_3d();
    for (var i = 0u; i < corner_count; i++) {
        let point = cubes[id.x].corners[i];
        let falling = particle_step_3d(point, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.2, dt);
        moved[i] = point.position + falling.velocity * dt;
        halves[i / 4u] = shape_match_add_3d(halves[i / 4u], moved[i], corner(i), 0.01);
        rest_sums = shape_match_add_3d(rest_sums, corner(i), corner(i), 0.01);
    }
    let sums = shape_match_merge_3d(halves[0], halves[1]);

    // Use a firm cube when no stretch is set.
    var pose = shape_match_rigid_3d(sums);
    if stretch > 0.0 {
        pose = shape_match_stretchy_3d(sums, shape_match_rest_inverse_3d(rest_sums), stretch);
    }

    for (var i = 0u; i < corner_count; i++) {
        let pulled = shape_match_pull_3d(moved[i], pose, corner(i), 0.02, dt);
        let ground = SurfaceSample_3d(pulled.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
        let previous = cubes[id.x].corners[i].position;
        cubes[id.x].corners[i] = contact_project_3d(pulled, previous, 0.01, ground, 0.6, 0.02, dt);
    }
    cubes[id.x].top = shape_match_goal_3d(pose, vec3f(0.0, 0.05, 0.0));
}
