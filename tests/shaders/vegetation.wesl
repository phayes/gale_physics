// Bend and trample sample plants with a moving ball, then apply each cell's bend to one blade.

import gale_physics::collision::surface::surface_from_grad_3d;
import gale_physics::dynamics::spring::SpringParams;
import gale_physics::effects::grass::{GrassContactLimits, GrassShape, grass_contact, grass_curve};
import gale_physics::effects::vegetation::{
    VegetationCell,
    vegetation_bend,
    vegetation_shape,
    vegetation_step,
    vegetation_trample
};
import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;
import nibe_gpu::memory::index::unflatten_2d;
import nibe_gpu::sdf::gradient::sdf_sphere_grad;

const size = vec2u(64u, 64u);
const spacing = 0.25;
const grid_length = 0.5;

@group(0) @binding(0) var<uniform> ball: vec4f;
@group(0) @binding(1) var<storage, read_write> cells: array<VegetationCell>;
@group(0) @binding(2) var<storage> blades: array<GrassShape>;
@group(0) @binding(3) var<storage, read_write> tips: array<vec4f>;

// Use the outward normal to widen the ball sideways and reduce gaps between samples. Leave the
// radius unchanged when the ball passes overhead.
fn contact_radius(point: vec3f, normal: vec3f) -> f32 {
    let beside = max(length(normal.xz) + min(normal.y, 0.0), 0.0);
    return select(0.0, 0.71 * spacing * beside, ball.y - ball.w < point.y);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&cells), size.x * size.y) {
        return;
    }
    let place = (vec2f(unflatten_2d(id.x, size)) + 0.5) * spacing;
    let shape = vegetation_shape(vec3f(place.x, 0.0, place.y), grid_length);
    var cell = vegetation_step(shape, cells[id.x], vec3f(3.0, 0.0, 1.0), SpringParams(5.0, 0.3), 0.05, 0.016);

    // Bend the plants away from the ball.
    let tip = quadratic_bezier_point_vec3f(grass_curve(shape, cell.sway.position), 1.0);
    let surface = surface_from_grad_3d(sdf_sphere_grad(tip - ball.xyz, ball.w), vec3f(1.0, 0.0, 0.0));
    let radius = contact_radius(tip, surface.normal);
    cell.sway = grass_contact(shape, cell.sway, 1.0, radius, surface, GrassContactLimits(0.1, 5.0));

    // Test the resting tip separately to find the lean the ball leaves behind.
    let rest = quadratic_bezier_point_vec3f(grass_curve(shape, cell.lean), 1.0);
    let rest_surface = surface_from_grad_3d(sdf_sphere_grad(rest - ball.xyz, ball.w), vec3f(1.0, 0.0, 0.0));
    let rest_radius = contact_radius(rest, rest_surface.normal);
    cell = vegetation_trample(shape, cell, 1.0, rest_radius, rest_surface, 4.0, 0.016);
    cells[id.x] = cell;

    // Convert the cell's bend to the blade's own axes and length before finding its tip.
    if id.x < min(arrayLength(&blades), arrayLength(&tips)) {
        let blade = blades[id.x];
        let offset = vegetation_bend(blade, cell.sway.position, grid_length);
        tips[id.x] = vec4f(quadratic_bezier_point_vec3f(grass_curve(blade, offset), 1.0), 0.0);
    }
}
