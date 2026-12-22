//! Hang a knotted rope from a tree limb and let the moving capsule push it aside.
//!
//! Update the tree first, then dispatch one workgroup per swing. Allocate 32 bytes per
//! rope point and zero the buffer to start the swing pulled to one side. All swings read
//! the same attachment point from the tree at binding 2.
//!
//! Set `WORKGROUP_SIZE` to at least `points_per_swing`. For `SCRATCH_SIZE`, reserve three
//! 32-bit words of shared memory per point. The shader requires the WGSL language feature
//! `unrestricted_pointer_parameters`.

import gale_physics::collision::contact::contact_project_3d;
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
import package::scene::{Scene, gravity, past_scene_surface};
import package::tree::{TreePoint, swing_limb_point};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> swing_points: array<ParticleState_3d>;
@group(0) @binding(2) var<storage> tree_points: array<TreePoint>;

/// Number of points in the rope. The first is tied to the limb and the last is the bottom
/// knot. Match this value in `demo/main.js`, `demo/benchmark.js` and `examples/link_demo.rs`.
public const points_per_swing = 32u;

/// World position in metres from which rope offsets are measured. Add `swing_origin`
/// to a stored position to get the point's world position.
public const swing_origin = vec3f(4.0, 2.6, -2.5);

const spacing = 0.07;
// At 0.5 per second in still air, the swing shrinks to about a third of its
// size every 4 seconds. Raise the rate up to about 5 to settle sooner.
// More drag also makes the rope lean farther in the wind.
const drag_rate = 0.5;
const steps_per_frame = 16u;

/// Returns whether `point` is one of the two knots, halfway down the rope or at the end.
@must_use
public fn swing_has_knot(point: u32) -> bool {
    return point == points_per_swing / 2u || point == points_per_swing - 1u;
}

/// Returns the radius of the rope or knot at a point, in metres.
@must_use
public fn swing_radius(point: u32) -> f32 {
    return select(0.03, 0.14, swing_has_knot(point));
}

// Update one swing per workgroup, with one point per invocation.
@compute @workgroup_size(WORKGROUP_SIZE)
fn step_swing(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let slot = group.x * points_per_swing + ctx.index;
    let has_point = ctx.index < points_per_swing && slot < arrayLength(&swing_points);
    let is_tied = ctx.index == 0u;
    let limb = tree_points[swing_limb_point].pose.translation - swing_origin;

    // A zero position marks an uninitialised point. Start the rope about 30 degrees
    // to the left of vertical.
    var state = ParticleState_3d(vec3f(0.0), vec3f(0.0));
    if has_point {
        state = swing_points[slot];
    }
    if all(state.position == vec3f(0.0)) {
        state.position = limb + spacing * f32(ctx.index) * vec3f(-0.5, -0.866, 0.0);
    }

    // Reuse the wind at each point's starting position for all substeps in this frame.
    let wind = wind_velocity(swing_origin + state.position, scene.wind);
    let material = RopeMaterial(spacing, 0.0, 0.02);
    let dt = scene.dt / f32(steps_per_frame);
    let radius = swing_radius(ctx.index);

    // Each knot weighs ten times as much as a rope point. Zero inverse mass pins the top.
    let rope = rope_begin(points_per_swing, ctx);
    let inverse_mass = select(10.0, 1.0, swing_has_knot(ctx.index));
    let masses = rope_share_masses(rope, select(inverse_mass, 0.0, is_tied), ctx);
    let tied_before = state.position;
    for (var step = 1u; step <= steps_per_frame; step++) {
        // Move the tied end partway towards the updated limb position on each substep.
        // Advance the free points with their new velocities, then correct the link lengths.
        let velocity = particle_step_3d(state, gravity, wind, drag_rate, dt).velocity;
        let tied = mix(tied_before, limb, f32(step) / f32(steps_per_frame));
        rope_store(rope, ctx.index, select(state.position + velocity * dt, tied, is_tied));
        rope_relax_xpbd(rope, masses, material, dt, ctx);

        // Only free points respond to contact with the capsule or ground.
        if is_tied {
            state.position = tied;
        } else if has_point {
            let solved = rope_load(rope, ctx.index);
            let surface = past_scene_surface(scene, swing_origin + solved, scene.dt - f32(step) * dt);
            state = contact_project_3d(solved, state.position, radius, surface, 0.3, 0.05, dt);
        }
    }
    if rope_ok(rope) && has_point {
        swing_points[slot] = state;
    }
    rope_end(rope, ctx);
}
