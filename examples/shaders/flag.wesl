//! Fly a flag from a pole and let the capsule push through it.
//!
//! Dispatch one workgroup per flag. Allocate 32 bytes per point and zero the buffer to
//! start with flat cloth. The demo flies one flag. The benchmark updates many flags at
//! the same pole.
//!
//! When you create the pipeline, set `WORKGROUP_SIZE` to at least 128 so each
//! invocation handles at most four of the flag's 512 points. Set `SCRATCH_SIZE`
//! to at least 3088 shared 32-bit words. Each point needs six words for motion
//! and one bit to mark whether it stays pinned to the pole.
//!
//! Your WebGPU implementation must support the WGSL feature
//! `unrestricted_pointer_parameters`.

import gale_physics::collision::contact::contact_project_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d, plate_step};
import gale_physics::effects::cloth::{
    ClothMaterial,
    cloth_advance,
    cloth_begin,
    cloth_count,
    cloth_end,
    cloth_finish,
    cloth_flat_position,
    cloth_load,
    cloth_normal,
    cloth_ok,
    cloth_pinned,
    cloth_predict,
    cloth_rectangle,
    cloth_relax_xpbd,
    cloth_share_pins,
    cloth_solved,
    cloth_store
};
import gale_physics::fields::wind::wind_velocity;
import package::scene::{Scene, gravity, past_scene_surface};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> flag_points: array<ParticleState_3d>;

/// Number of points from the pole to the free edge. Keep the row and column counts in
/// sync with `demo/main.js` and `examples/link_demo.rs`.
public const flag_columns = 32u;
/// Number of points from the upper edge to the lower one.
public const flag_rows = 16u;

/// World position of the top corner at the pole, in metres. The buffer stores each
/// point's offset from this corner.
public const flag_corner = vec3f(-1.8, 2.3, -1.4);

// The flat flag measures 1.55 by 0.75 metres, with 5 cm between neighbouring points.
const flag_size = vec2f(1.55, 0.75);
const cloth_radius = 0.015;
const steps_per_frame = 10u;

// Size each invocation's wind array for the smallest supported workgroup.
// Divide the points among the invocations and round up to fit any extra point.
const smallest_workgroup = 128u;
const points_per_invocation = (flag_columns * flag_rows + smallest_workgroup - 1u) / smallest_workgroup;

// A smaller workgroup could overrun the wind array. The zero divisor in
// that case makes pipeline creation fail before the shader runs.
override has_enough_invocations: u32 = 1u / u32(WORKGROUP_SIZE >= smallest_workgroup);

// Each invocation starts at its own index and advances by `WORKGROUP_SIZE` points at a
// time. This lets one workgroup update a flag with more points than invocations.
@compute @workgroup_size(WORKGROUP_SIZE)
fn step_flag(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    _ = has_enough_invocations;
    let material = ClothMaterial(0.8, 1e-6, 1e-4, 3e-2);
    let dt = scene.dt / f32(steps_per_frame);
    let first = group.x * flag_columns * flag_rows;

    // Start with a flat flag when the buffer is zeroed and pin the first
    // column to the pole. Save the air velocity at each point's world
    // position so all ten substeps can reuse that point's sample.
    var winds: array<vec3f, points_per_invocation>;
    var cloth = cloth_begin(flag_columns, flag_rows, cloth_rectangle(flag_size), ctx);
    for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
        var state = flag_points[first + point];
        if all(state.position == vec3f(0.0)) {
            // Negate y so the first row forms the top edge and later rows hang below it.
            let flat = cloth_flat_position(cloth, point);
            state.position = vec3f(flat.x, -flat.y, 0.0);
        }
        winds[point / WORKGROUP_SIZE] = wind_velocity(flag_corner + state.position, scene.wind);
        cloth_store(cloth, point, state, point % flag_columns == 0u);
    }
    cloth_share_pins(cloth, ctx);

    for (var step = 1u; step <= steps_per_frame; step++) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            // Wind pushes hardest when it hits the cloth head-on. If a fold leaves no
            // clear surface direction, apply drag alone.
            let state = cloth_load(cloth, point);
            let wind = winds[point / WORKGROUP_SIZE];
            let normal = cloth_normal(cloth, point);
            var moved = plate_step(state, gravity, wind, normal, 12.0, 0.5, dt);
            if all(normal == vec3f(0.0)) {
                moved = particle_step_3d(state, gravity, wind, 0.5, dt);
            }
            cloth_predict(cloth, point, moved.velocity, dt);
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);

        // Keep free points out of the capsule and the ground.
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let solved = cloth_solved(cloth, point);
            if cloth_pinned(cloth, point) {
                // Pins on the fixed pole have zero velocity.
                cloth_finish(cloth, point, ParticleState_3d(solved, vec3f(0.0)));
                continue;
            }
            let surface = past_scene_surface(scene, flag_corner + solved, scene.dt - f32(step) * dt);
            let previous = cloth_load(cloth, point).position;
            cloth_finish(cloth, point, contact_project_3d(solved, previous, cloth_radius, surface, 0.3, 0.05, dt));
        }
        cloth = cloth_advance(cloth);
    }

    if cloth_ok(cloth) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            flag_points[first + point] = cloth_load(cloth, point);
        }
    }
    cloth_end(cloth, ctx);
}
