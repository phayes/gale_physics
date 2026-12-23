// Each workgroup simulates one sheet in the wind above the ground, taking 10 steps per
// frame. The first sheet is a rectangular flag. The others are pennants that taper towards
// the free end and carry a weight at the last point.

import gale_physics::collision::contact::contact_project_3d;
import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d, plate_step};
import gale_physics::effects::cloth::{
    ClothMaterial,
    cloth_advance,
    cloth_begin,
    cloth_begin_with_pull,
    cloth_count,
    cloth_cut,
    cloth_end,
    cloth_finish,
    cloth_flat_position,
    cloth_load,
    cloth_mass,
    cloth_move_pin,
    cloth_normal,
    cloth_ok,
    cloth_pinned,
    cloth_predict,
    cloth_pull,
    cloth_pull_ok,
    cloth_rectangle,
    cloth_relax_xpbd,
    cloth_restart_pull,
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
@group(0) @binding(2) var<storage, read> pole_velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> flag_pulls: array<vec4f>;

// Reset every sheet to a flat rectangle at rest without recording forces.
@compute @workgroup_size(WORKGROUP_SIZE)
fn lay_flat(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let cloth = cloth_begin(flag_columns, flag_rows, cloth_rectangle(vec2f(1.55, 0.75)), ctx);
    for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
        let place = vec3f(cloth_flat_position(cloth, point), 0.0);
        flag_states[group.x * flag_points + point] = ParticleState_3d(place, vec3f(0.0));
    }
    cloth_end(cloth, ctx);
    scratch_report_exhaustion(&flag_missing, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let base = group.x * flag_points;
    let material = ClothMaterial(0.8, 1e-6, 1e-4, 1e-2);
    let dt = 1.0 / 600.0;

    var cut = cloth_rectangle(vec2f(1.55, 0.75));
    if group.x > 0u {
        cut = cloth_cut(vec2f(0.0), vec2f(3.0, 0.25), vec2f(0.0, 0.75), vec2f(3.0, 0.5));
        cut.last_column_bulge = vec2f(0.1, 0.0);
    }

    // Pin the first column. A zero position tells the shader to start that point on the
    // flat sheet.
    var cloth = cloth_begin_with_pull(flag_columns, flag_rows, cut, flag_rows, ctx);
    for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
        var state = flag_states[base + point];
        if all(state.position == vec3f(0.0)) {
            state.position = vec3f(cloth_flat_position(cloth, point), 0.0);
        }
        cloth_store(cloth, point, state, point % flag_columns == 0u);
    }
    cloth_share_pins(cloth, ctx);

    for (var step = 0u; step < 10u; step++) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let state = cloth_load(cloth, point);
            var gravity = vec3f(0.0, -9.8, 0.0);
            if group.x > 0u && point + 1u == cloth_count(cloth) {
                gravity.y -= 0.01 / cloth_mass(cloth, material, point);
            }
            let wind = vec3f(6.0, 0.0, 1.0);

            // If a fold leaves no clear surface direction, apply drag alone.
            let normal = cloth_normal(cloth, point);
            var moved = plate_step(state, gravity, wind, normal, 20.0, 1.0, dt);
            if all(normal == vec3f(0.0)) {
                moved = particle_step_3d(state, gravity, wind, 1.0, dt);
            }
            cloth_predict(cloth, point, moved.velocity, dt);

            // Move each pin by the distance the pole travels this step.
            cloth_move_pin(cloth, point, state.position + dt * pole_velocities[group.x].xyz, dt);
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

        // Restart halfway through the frame so only the last half affects the average.
        if step == 4u {
            cloth_restart_pull(cloth, ctx);
        }
    }

    // Write one force per pin in the first column for the pole shader to read.
    if cloth_ok(cloth) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            flag_states[base + point] = cloth_load(cloth, point);
            if cloth_pull_ok(cloth) && cloth_pinned(cloth, point) {
                flag_pulls[group.x * flag_rows + point / flag_columns] = vec4f(cloth_pull(cloth, material, point), 0.0);
            }
        }
    }
    cloth_end(cloth, ctx);
    scratch_report_exhaustion(&flag_missing, ctx);
}
