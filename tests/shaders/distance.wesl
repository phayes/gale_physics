// Correct each link towards its rest length of 0.1 and record the remaining
// length error and stored energy.

import gale_physics::constraints::distance::{
    PointPair_3d,
    distance_energy_3d,
    distance_error_3d,
    distance_xpbd_3d
};

struct Link {
    points: PointPair_3d,
    inverse_masses: vec2f,
    error: f32,
    energy: f32,
}

@group(0) @binding(0) var<storage, read_write> links: array<Link>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&links) {
        return;
    }
    var link = links[id.x];
    link.points = distance_xpbd_3d(link.points, link.inverse_masses, 0.1, 0.001, 1.0 / 600.0);
    link.error = distance_error_3d(link.points, 0.1).value;
    link.energy = distance_energy_3d(link.points, 0.1, 0.001);
    links[id.x] = link;
}
