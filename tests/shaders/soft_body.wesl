// Advance one soft object per workgroup, with one point per invocation.

import gale_physics::constraints::shape_match::{
    ShapeSums_3d,
    shape_match_add_3d,
    shape_match_pull_3d,
    shape_match_rigid_3d
};
import gale_physics::effects::soft_body::soft_body_total;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_report_exhaustion;

struct SoftPoint {
    position: vec3f,
    mass: f32,
    velocity: vec3f,
    rest: vec3f,
}

@group(0) @binding(0) var<storage, read_write> points: array<SoftPoint>;
@group(0) @binding(1) var<storage, read_write> missing: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let slot = group.x * WORKGROUP_SIZE + ctx.index;
    var point = points[slot];
    let dt = 1.0 / 240.0;
    for (var step = 0u; step < 4u; step++) {
        let moved = point.position + (point.velocity + vec3f(0.0, -9.8, 0.0) * dt) * dt;
        let part = shape_match_add_3d(ShapeSums_3d(), moved, point.rest, point.mass);
        let pose = shape_match_rigid_3d(soft_body_total(part, ctx));
        let pulled = shape_match_pull_3d(moved, pose, point.rest, 0.02, dt);
        point.velocity = (pulled - point.position) / dt;
        point.position = pulled;
    }
    points[slot] = point;
    scratch_report_exhaustion(&missing, ctx);
}
