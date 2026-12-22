// Link every public blade function by stepping grass beside a wall.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::spring::SpringParams;
import gale_physics::strands::blade::{
    BladeContactLimits,
    BladeShape,
    blade_contact,
    blade_curve,
    blade_limit,
    blade_step
};
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;

@group(0) @binding(0) var<storage> shapes: array<BladeShape>;
@group(0) @binding(1) var<storage, read_write> states: array<SpringState_vec2f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&shapes), arrayLength(&states)) {
        return;
    }
    let shape = shapes[id.x];
    var state = states[id.x];

    // Give the tip a sideways impulse and enforce the bend limit. Apply wind before
    // checking the updated tip against the wall at x = 0.
    state.velocity += vec2f(0.1, 0.0);
    state = blade_limit(shape, state);
    state = blade_step(shape, state, vec3f(4.0, 0.0, 0.0), SpringParams(5.0, 0.25), 0.016);

    let tip = quadratic_bezier_point_vec3f(blade_curve(shape, state.position), 1.0);
    let wall = SurfaceSample_3d(tip.x, vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    states[id.x] = blade_contact(shape, state, 1.0, 0.01, wall, BladeContactLimits(0.1, 5.0));
}
