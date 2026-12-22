// Advance one flag per workgroup by one frame of 10 steps, in wind and above the ground.

import gale_physics::collision::contact::contact_project_3d;
import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d, plate_step};
import gale_physics::effects::cloth::{
    ClothMaterial,
    cloth_advance,
    cloth_begin,
    cloth_count,
    cloth_end,
    cloth_finish,
    cloth_load,
    cloth_normal,
    cloth_ok,
    cloth_pinned,
    cloth_predict,
    cloth_relax_xpbd,
    cloth_share_pins,
    cloth_solved,
    cloth_store
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_report_exhaustion;

const flag_columns = 32u;
const flag_rows = 16u;
const flag_points = flag_columns * flag_rows;

@group(0) @binding(0) var<storage, read_write> flag_states: array<ParticleState_3d>;
@group(0) @binding(1) var<storage, read_write> flag_missing: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let base = group.x * flag_points;
    let material = ClothMaterial(vec2f(0.05), 500.0, 1e-6, 1e-4, 1e-2);
    let dt = 1.0 / 600.0;

    // Hold the first column.
    var cloth = cloth_begin(flag_columns, flag_rows, ctx);
    for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
        cloth_store(cloth, point, flag_states[base + point], point % flag_columns == 0u);
    }
    cloth_share_pins(cloth, ctx);

    for (var step = 0u; step < 10u; step++) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let state = cloth_load(cloth, point);
            let gravity = vec3f(0.0, -9.8, 0.0);
            let wind = vec3f(6.0, 0.0, 1.0);

            // Use plain drag where the cloth is folded too sharply to face any direction.
            let normal = cloth_normal(cloth, point);
            var moved = plate_step(state, gravity, wind, normal, 20.0, 1.0, dt);
            if all(normal == vec3f(0.0)) {
                moved = particle_step_3d(state, gravity, wind, 1.0, dt);
            }
            let free = state.position + moved.velocity * dt;
            cloth_predict(cloth, point, select(free, state.position, cloth_pinned(cloth, point)));
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let solved = cloth_solved(cloth, point);
            let previous = cloth_load(cloth, point).position;
            if cloth_pinned(cloth, point) {
                cloth_finish(cloth, point, ParticleState_3d(solved, (solved - previous) / dt));
                continue;
            }
            let ground = SurfaceSample_3d(solved.y + 1.0, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
            cloth_finish(cloth, point, contact_project_3d(solved, previous, 0.01, ground, 0.4, 0.1, dt));
        }
        cloth = cloth_advance(cloth);
    }

    if cloth_ok(cloth) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            flag_states[base + point] = cloth_load(cloth, point);
        }
    }
    cloth_end(cloth, ctx);
    scratch_report_exhaustion(&flag_missing, ctx);
}
