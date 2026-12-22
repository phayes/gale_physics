// Sample spinning objects and a floor in both dimensions to exercise every public
// surface function.

import gale_physics::collision::surface::{
    SurfaceSample_2d,
    SurfaceSample_3d,
    rigid_point_velocity_2d,
    rigid_point_velocity_3d,
    surface_from_grad_2d,
    surface_from_grad_3d,
    surface_from_height_2d,
    surface_from_height_3d,
    surface_nearest_2d,
    surface_nearest_3d
};
import nibe_gpu::sdf::gradient::{sdf_circle_grad, sdf_sphere_grad};

@group(0) @binding(0) var<storage> points: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> flat_surfaces: array<SurfaceSample_2d>;
@group(0) @binding(2) var<storage, read_write> surfaces: array<SurfaceSample_3d>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&points), min(arrayLength(&flat_surfaces), arrayLength(&surfaces))) {
        return;
    }
    let point = points[id.x].xyz;

    // The disc touches the floor at y = -1. Its radius is 1, so wherever the gradient
    // is defined it also gives the offset to the closest point for computing spin
    // velocity.
    let disc_grad = sdf_circle_grad(point.xy, 1.0);
    let disc = surface_from_grad_2d(disc_grad, rigid_point_velocity_2d(vec2f(1.0, 0.0), 2.0, disc_grad.yz));
    let floor_2d = surface_from_height_2d(point.y + 1.0, 0.0, vec2f(0.0));
    flat_surfaces[id.x] = surface_nearest_2d(disc, floor_2d);

    // Repeat in 3D with a unit ball spinning around the y axis.
    let ball_grad = sdf_sphere_grad(point, 1.0);
    let ball = surface_from_grad_3d(
        ball_grad,
        rigid_point_velocity_3d(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 2.0, 0.0), ball_grad.yzw),
    );
    // The ground rises gently along x and passes through y = -1 at the origin.
    let ground = surface_from_height_3d(point.y + 1.0 - 0.1 * point.x, vec2f(0.1, 0.0), vec3f(0.0));
    surfaces[id.x] = surface_nearest_3d(ball, ground);
}
