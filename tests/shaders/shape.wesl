// Restore each twig's shape after its branches turn, then record the remaining
// error and energy.

import gale_physics::constraints::bend::PointTriple_3d;
import gale_physics::constraints::shape::{
    ShapeRest_3d,
    shape_energy_3d,
    shape_error_3d,
    shape_xpbd_3d
};

struct Twig {
    points: PointTriple_3d,
    rest: ShapeRest_3d,
    error: vec3f,
    energy: f32,
}

@group(0) @binding(0) var<storage, read_write> twigs: array<Twig>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&twigs) {
        return;
    }
    var twig = twigs[id.x];
    twig.points = shape_xpbd_3d(twig.points, vec3f(100.0), twig.rest, 0.001, 1.0 / 600.0);
    twig.error = shape_error_3d(twig.points, twig.rest);
    twig.energy = shape_energy_3d(twig.points, twig.rest, 0.001);
    twigs[id.x] = twig;
}
