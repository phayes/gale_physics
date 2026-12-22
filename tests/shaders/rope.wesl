// Advance one rope per workgroup by one frame of 10 steps.

import gale_physics::effects::rope::{
    RopeMaterial,
    rope_begin,
    rope_end,
    rope_load,
    rope_ok,
    rope_relax_xpbd,
    rope_share_masses,
    rope_store
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_report_exhaustion;

struct RopePoint {
    position: vec3f,
    inverse_mass: f32,
    velocity: vec3f,
}

@group(0) @binding(0) var<storage, read_write> points: array<RopePoint>;
@group(0) @binding(1) var<storage, read_write> missing: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let slot = group.x * WORKGROUP_SIZE + ctx.index;
    var point = points[slot];
    let material = RopeMaterial(0.1, 1e-6, 1e-3);
    let dt = 1.0 / 600.0;

    let rope = rope_begin(WORKGROUP_SIZE, ctx);
    let masses = rope_share_masses(rope, point.inverse_mass, ctx);
    for (var step = 0u; step < 10u; step++) {
        let velocity = point.velocity + vec3f(0.0, -9.8, 0.0) * dt;
        let predicted = select(point.position, point.position + velocity * dt, point.inverse_mass > 0.0);
        rope_store(rope, ctx.index, predicted);
        rope_relax_xpbd(rope, masses, material, dt, ctx);
        let solved = rope_load(rope, ctx.index);
        point.velocity = (solved - point.position) / dt;
        point.position = solved;
    }
    if rope_ok(rope) {
        points[slot] = point;
    }
    rope_end(rope, ctx);
    scratch_report_exhaustion(&missing, ctx);
}
