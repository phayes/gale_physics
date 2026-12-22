// Calls every public function of `dynamics::spring` from an application shader.

import gale_physics::dynamics::spring::{SpringParams, spring_from_stiffness};

@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;

@compute @workgroup_size(1)
fn main() {
    let spring: SpringParams = spring_from_stiffness(results[0].x, results[0].y, results[0].z);
    results[0] = vec4f(spring.omega, spring.damping_ratio, 0.0, 0.0);
}
