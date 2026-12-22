//! Fly a flag from a pole and let the capsule push through it.
//!
//! One workgroup simulates the whole flag. Allocate 32 bytes per point and start the buffer at
//! zero. The flag then starts out flat.
//!
//! When you create the pipeline, set `WORKGROUP_SIZE` to any size that your device allows, and
//! `SCRATCH_SIZE` to 6 words per point plus 1 for every 32 points. The browser or other WebGPU
//! implementation must support the WGSL language feature `unrestricted_pointer_parameters`.

import gale_physics::collision::contact::contact_project_3d;
import gale_physics::collision::surface::{SurfaceSample_3d, surface_nearest_3d};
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
import gale_physics::fields::wind::wind_velocity;
import package::scene::{Scene, gravity, past_capsule_surface};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> flag_points: array<ParticleState_3d>;

/// Number of points from the pole to the free edge. Match both sizes in `demo/main.js` and
/// `examples/link_demo.rs`.
public const flag_columns = 32u;
/// Number of points from the upper edge to the lower one.
public const flag_rows = 16u;

/// Upper end of the flag at the pole in world space, in metres. Positions in the buffer are
/// relative to it.
public const flag_corner = vec3f(3.2, 2.3, 0.5);

const spacing = 0.05;
const cloth_radius = 0.015;
const steps_per_frame = 10u;

// Returns where a point belongs when the flag is flat.
fn flat_position(point: u32) -> vec3f {
    return vec3f(f32(point % flag_columns), -f32(point / flag_columns), 0.0) * spacing;
}

// Update the whole flag. Each invocation looks after every point whose number leaves its own
// when divided by the workgroup size.
@compute @workgroup_size(WORKGROUP_SIZE)
fn step_flag(ctx: WorkgroupContext) {
    let material = ClothMaterial(vec2f(spacing), 500.0, 1e-6, 1e-4, 3e-2);
    let dt = scene.dt / f32(steps_per_frame);

    // Hold the first column. A new flag has every point at zero, where only the first belongs.
    var cloth = cloth_begin(flag_columns, flag_rows, ctx);
    for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
        var state = flag_points[point];
        if all(state.position == vec3f(0.0)) {
            state.position = flat_position(point);
        }
        cloth_store(cloth, point, state, point % flag_columns == 0u);
    }
    cloth_share_pins(cloth, ctx);

    for (var step = 1u; step <= steps_per_frame; step++) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            // The cloth catches the wind broadside. Where it is folded too sharply to face any
            // direction, use plain drag.
            let state = cloth_load(cloth, point);
            let wind = wind_velocity(flag_corner + state.position, scene.wind);
            let normal = cloth_normal(cloth, point);
            var moved = plate_step(state, gravity, wind, normal, 12.0, 0.5, dt);
            if all(normal == vec3f(0.0)) {
                moved = particle_step_3d(state, gravity, wind, 0.5, dt);
            }
            let free = state.position + moved.velocity * dt;
            cloth_predict(cloth, point, select(free, state.position, cloth_pinned(cloth, point)));
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);

        // Keep free points out of the capsule and the ground.
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let solved = cloth_solved(cloth, point);
            if cloth_pinned(cloth, point) {
                cloth_finish(cloth, point, ParticleState_3d(solved, vec3f(0.0)));
                continue;
            }
            let place = flag_corner + solved;
            let ground = SurfaceSample_3d(place.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
            let capsule = past_capsule_surface(scene, place, scene.dt - f32(step) * dt);
            let surface = surface_nearest_3d(ground, capsule);
            let previous = cloth_load(cloth, point).position;
            cloth_finish(cloth, point, contact_project_3d(solved, previous, cloth_radius, surface, 0.3, 0.05, dt));
        }
        cloth = cloth_advance(cloth);
    }

    if cloth_ok(cloth) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            flag_points[point] = cloth_load(cloth, point);
        }
    }
    cloth_end(cloth, ctx);
}
