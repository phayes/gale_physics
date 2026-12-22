//! Swing a row of ropes that hang from a beam, in the wind and around the capsule.
//!
//! Each workgroup simulates one rope. Allocate 32 bytes per point and start the buffer at
//! zero. The ropes then start out straight.
//!
//! When you create the pipeline, set `WORKGROUP_SIZE` to at least the number of points per
//! rope, and `SCRATCH_SIZE` to 3 words per point. The browser or other WebGPU implementation
//! must support the WGSL language feature `unrestricted_pointer_parameters`.

import gale_physics::collision::contact::contact_project_3d;
import gale_physics::collision::surface::{SurfaceSample_3d, surface_nearest_3d};
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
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
import gale_physics::fields::wind::wind_velocity;
import package::scene::{Scene, gravity, past_capsule_surface};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> rope_points: array<ParticleState_3d>;

/// Number of points in each rope. The first is fixed to the beam. Match this value in
/// `demo/main.js` and `examples/link_demo.rs`.
public const points_per_rope = 32u;

/// Radius of a rope in metres.
public const rope_radius = 0.02;

const spacing = 0.075;
const inverse_mass = 50.0;
const wind_drag_rate = 1.2;
const steps_per_frame = 10u;

/// Returns the fixed end of a rope in world space, in metres. Positions in the buffer are
/// relative to it, which keeps small movements accurate.
@must_use
public fn rope_anchor(rope: u32) -> vec3f {
    return vec3f(0.45 * f32(rope) - 3.6, 2.6, -2.5);
}

// Update one rope per workgroup, with one point per invocation.
@compute @workgroup_size(WORKGROUP_SIZE)
fn step_ropes(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let anchor = rope_anchor(group.x);
    let slot = group.x * points_per_rope + ctx.index;
    let has_point = ctx.index < points_per_rope && slot < arrayLength(&rope_points);
    let pinned = ctx.index == 0u;

    // Hang a new rope straight down. Only its fixed end belongs at zero.
    var state = ParticleState_3d(vec3f(0.0), vec3f(0.0));
    if has_point {
        state = rope_points[slot];
    }
    if all(state.position == vec3f(0.0)) {
        state.position = vec3f(0.0, -spacing * f32(ctx.index), 0.0);
    }

    // The wind changes little within a frame, so sample it once.
    let wind = wind_velocity(anchor + state.position, scene.wind);
    let material = RopeMaterial(spacing, 0.0, 0.02);
    let dt = scene.dt / f32(steps_per_frame);

    let rope = rope_begin(points_per_rope, ctx);
    let masses = rope_share_masses(rope, select(inverse_mass, 0.0, pinned), ctx);
    for (var step = 1u; step <= steps_per_frame; step++) {
        // Predict with the velocity at the end of the step, then solve.
        let velocity = particle_step_3d(state, gravity, wind, wind_drag_rate, dt).velocity;
        rope_store(rope, ctx.index, select(state.position + velocity * dt, state.position, pinned));
        rope_relax_xpbd(rope, masses, material, dt, ctx);

        // Keep the point out of the capsule and the ground.
        if has_point && !pinned {
            let solved = rope_load(rope, ctx.index);
            let point = anchor + solved;
            let ground = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
            let capsule = past_capsule_surface(scene, point, scene.dt - f32(step) * dt);
            let surface = surface_nearest_3d(ground, capsule);
            state = contact_project_3d(solved, state.position, rope_radius, surface, 0.3, 0.05, dt);
        }
    }
    if rope_ok(rope) && has_point {
        rope_points[slot] = state;
    }
    rope_end(rope, ctx);
}
