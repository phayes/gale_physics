//! Launch sparks in a cone, slow them with air resistance and bounce them off the
//! scene.
//!
//! Start with a zeroed buffer. Each expired spark launches again on its next update.

import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_physics::dynamics::drag::quadratic_drag_rate_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
import gale_physics::fields::wind::wind_velocity;
import nibe_gpu::rand::sample::cone_direction;
import package::obstacles::obstacle_surface;
import package::scene::{Scene, gravity, random};

/// One spark in the fountain. Each array element occupies 32 bytes.
public struct Spark {
    /// Centre in world space, in metres.
    position: vec3f,
    /// Remaining lifetime in seconds before the spark goes dark.
    time_left: f32,
    /// World velocity in metres per second.
    velocity: vec3f,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> sparks: array<Spark>;

// Check for collisions four times per frame so fast sparks are less likely to skip a pond wall.
const substeps = 4u;
// Approximate the spark as a sphere of this radius in metres for contact.
const spark_radius = 0.01;
// Launch point in metres, 30 cm above the ground.
const fountain = vec3f(-3.0, 0.3, 0.0);

// Vary launch direction, lifetime and speed each time a spark starts.
fn new_spark(index: u32) -> Spark {
    let aim = random(index, scene.frame, 6u);
    let start = random(index, scene.frame, 7u);

    // A cosine of 0.85 gives a cone half-angle of about 32 degrees. Swap y and z to aim
    // the cone up the y axis.
    let direction = cone_direction(aim.xy, 0.85).xzy;
    return Spark(fountain, mix(0.5, 3.0, start.x), direction * mix(5.0, 11.0, start.y));
}

// Advance one spark and store the result for drawing and the next frame.
@compute @workgroup_size(64)
fn step_sparks(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&sparks) {
        return;
    }
    var spark = sparks[id.x];
    if spark.time_left <= 0.0 {
        sparks[id.x] = new_spark(id.x);
        return;
    }

    let wind = wind_velocity(spark.position, scene.wind);
    let dt = scene.dt / f32(substeps);
    var state = ParticleState_3d(spark.position, spark.velocity);
    for (var i = 0u; i < substeps; i++) {
        // Doubling the spark's speed relative to the air quadruples the drag force.
        let rate = quadratic_drag_rate_3d(state.velocity - wind, 0.08);
        state = particle_step_3d(state, gravity, wind, rate, dt);

        // Check for impacts after each move. At 30 frames per second, gravity adds about
        // 0.082 m/s per substep. With half the approach speed retained, a bounce threshold
        // above 0.082 / (1 - 0.5) ≈ 0.16 m/s lets small bounces die out.
        let surface = obstacle_surface(scene, state.position, scene.dt - f32(i + 1u) * dt);
        let material = ContactMaterial(
            0.5, // Keep half the approach speed (restitution).
            0.2, // Friction coefficient for sliding.
            0.2, // Suppress bounces at or below this speed in m/s.
            0.2, // Maximum push out of the surface in metres.
        );
        state = contact_resolve_3d(state, spark_radius, surface, material);
    }

    sparks[id.x] = Spark(state.position, spark.time_left - scene.dt, state.velocity);
}
