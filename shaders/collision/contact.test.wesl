// Compute the expected response by hand. For a bounce with restitution e and approach
// speed s, normal velocity changes from -s to e s. Friction removes at most its
// coefficient times that change from sliding speed. Most cases use axis-aligned normals
// and simple binary fractions.

import gale_physics::collision::contact::{
    ContactMaterial,
    RigidContact_3d,
    contact_correction_2d,
    contact_correction_3d,
    contact_project_3d,
    contact_project_rigid_3d,
    contact_resolve_2d,
    contact_resolve_3d
};
import gale_physics::collision::surface::{SurfaceSample_2d, SurfaceSample_3d};
import gale_physics::dynamics::particle::{ParticleState_2d, ParticleState_3d, particle_step_3d};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_point_position_3d,
    rigid_step_3d
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec2f, approx_eq_abs_vec3f};
import nibe_gpu::transforms::quaternion::quat_from_mat3;

// For results between 4 and 8 this absolute tolerance allows about 8 ULP near 4.
const tolerance = 4e-6;

const radius = 0.5;

fn material(restitution: f32, friction: f32) -> ContactMaterial {
    return ContactMaterial(restitution, friction, 0.125, 10.0);
}

// Use stationary ground with the y axis pointing up.
fn ground_2d(distance: f32) -> SurfaceSample_2d {
    return SurfaceSample_2d(distance, vec2f(0.0, 1.0), vec2f(0.0));
}

fn ground_3d(distance: f32) -> SurfaceSample_3d {
    return SurfaceSample_3d(distance, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
}

fn same_2d(state: ParticleState_2d, position: vec2f, velocity: vec2f) -> bool {
    return approx_eq_abs_vec2f(state.position, position, tolerance)
        && approx_eq_abs_vec2f(state.velocity, velocity, tolerance);
}

fn same_3d(state: ParticleState_3d, position: vec3f, velocity: vec3f) -> bool {
    return approx_eq_abs_vec3f(state.position, position, tolerance)
        && approx_eq_abs_vec3f(state.velocity, velocity, tolerance);
}

// Along (0.6, 0.8) the depths are 0.5 - 0.25 = 0.25 and 0.5 + 1 = 1.5, capped at 1.
// Distance 0.75 leaves a gap. A missing normal also gives zero correction.
@expects(vec4(true))
fn test_contact_correction_2d() -> vec4<bool> {
    let normal = vec2f(0.6, 0.8);
    let still = vec2f(0.0);
    return vec4(
        approx_eq_abs_vec2f(contact_correction_2d(radius, SurfaceSample_2d(0.25, normal, still), 1.0), vec2f(0.15, 0.2), tolerance),
        approx_eq_abs_vec2f(contact_correction_2d(radius, SurfaceSample_2d(-1.0, normal, still), 1.0), normal, tolerance),
        all(contact_correction_2d(radius, SurfaceSample_2d(0.75, normal, still), 1.0) == vec2f(0.0)),
        all(contact_correction_2d(radius, SurfaceSample_2d(-1.0, vec2f(0.0), still), 1.0) == vec2f(0.0)),
    );
}

@expects(vec4(true))
fn test_contact_correction_3d() -> vec4<bool> {
    let normal = vec3f(0.0, 0.6, 0.8);
    let still = vec3f(0.0);
    return vec4(
        approx_eq_abs_vec3f(contact_correction_3d(radius, SurfaceSample_3d(0.25, normal, still), 1.0), vec3f(0.0, 0.15, 0.2), tolerance),
        approx_eq_abs_vec3f(contact_correction_3d(radius, SurfaceSample_3d(-1.0, normal, still), 1.0), normal, tolerance),
        all(contact_correction_3d(radius, SurfaceSample_3d(0.75, normal, still), 1.0) == vec3f(0.0)),
        all(contact_correction_3d(radius, SurfaceSample_3d(-1.0, vec3f(0.0), still), 1.0) == vec3f(0.0)),
    );
}

// With restitution 0.5, normal velocity goes from -4 to 2, a change of 6. Friction 0.25
// removes 1.5 from sliding speed 3. Friction 1 could remove 6, so sliding stops.
@expects(vec2(true))
fn test_contact_resolve_bounce_and_friction_2d() -> vec2<bool> {
    let state = ParticleState_2d(vec2f(1.0, 0.25), vec2f(3.0, -4.0));
    return vec2(
        same_2d(contact_resolve_2d(state, radius, ground_2d(0.25), material(0.5, 0.25)), vec2f(1.0, 0.5), vec2f(1.5, 2.0)),
        same_2d(contact_resolve_2d(state, radius, ground_2d(0.25), material(0.5, 1.0)), vec2f(1.0, 0.5), vec2f(0.0, 2.0)),
    );
}

// The slide (3, 0, -4) has speed 5. Friction removes 0.25 * 6 = 1.5, leaving 3.5 / 5 =
// 0.7 times the original vector.
@expects(vec2(true))
fn test_contact_resolve_bounce_and_friction_3d() -> vec2<bool> {
    let state = ParticleState_3d(vec3f(1.0, 0.25, 2.0), vec3f(3.0, -4.0, -4.0));
    return vec2(
        same_3d(
            contact_resolve_3d(state, radius, ground_3d(0.25), material(0.5, 0.25)),
            vec3f(1.0, 0.5, 2.0),
            vec3f(2.1, 2.0, -2.8),
        ),
        same_3d(
            contact_resolve_3d(state, radius, ground_3d(0.25), material(0.5, 1.0)),
            vec3f(1.0, 0.5, 2.0),
            vec3f(0.0, 2.0, 0.0),
        ),
    );
}

// On a slope with normal (0.6, 0.8), velocity (0, -5) gives approach speed 4 and slide
// (2.4, -1.8) of length 3. Restitution 0.5 gives a normal change of 6. Friction removes
// 0.25 * 6 = 1.5, leaving 2 (0.6, 0.8) + (1.2, -0.9).
@expects(true)
fn test_contact_resolve_on_slope() -> bool {
    let state = ParticleState_2d(vec2f(0.0), vec2f(0.0, -5.0));
    let slope = SurfaceSample_2d(0.0, vec2f(0.6, 0.8), vec2f(0.0));
    let end = contact_resolve_2d(state, radius, slope, material(0.5, 0.25));
    return same_2d(end, vec2f(0.3, 0.4), vec2f(2.4, 0.7));
}

// The first two particles stay unchanged because one has a gap and the other has no
// normal. Exact contact gives a bounce without displacement. A separating particle
// moves out of overlap with its velocity intact.
@expects(vec4(true))
fn test_contact_resolve_when_it_acts_2d() -> vec4<bool> {
    let fall = ParticleState_2d(vec2f(1.0, 2.0), vec2f(3.0, -4.0));
    let rise = ParticleState_2d(vec2f(1.0, 2.0), vec2f(3.0, 4.0));
    let rubber = material(1.0, 0.0);
    return vec4(
        same_2d(contact_resolve_2d(fall, radius, ground_2d(0.501), rubber), fall.position, vec2f(3.0, -4.0)),
        same_2d(
            contact_resolve_2d(fall, radius, SurfaceSample_2d(-1.0, vec2f(0.0), vec2f(9.0)), rubber),
            fall.position,
            vec2f(3.0, -4.0),
        ),
        same_2d(contact_resolve_2d(fall, radius, ground_2d(0.5), rubber), fall.position, vec2f(3.0, 4.0)),
        same_2d(contact_resolve_2d(rise, radius, ground_2d(0.25), material(1.0, 1.0)), vec2f(1.0, 2.25), vec2f(3.0, 4.0)),
    );
}

@expects(vec4(true))
fn test_contact_resolve_when_it_acts_3d() -> vec4<bool> {
    let fall = ParticleState_3d(vec3f(1.0, 2.0, 3.0), vec3f(3.0, -4.0, 1.0));
    let rise = ParticleState_3d(vec3f(1.0, 2.0, 3.0), vec3f(3.0, 4.0, 1.0));
    let rubber = material(1.0, 0.0);
    return vec4(
        same_3d(contact_resolve_3d(fall, radius, ground_3d(0.501), rubber), fall.position, vec3f(3.0, -4.0, 1.0)),
        same_3d(
            contact_resolve_3d(fall, radius, SurfaceSample_3d(-1.0, vec3f(0.0), vec3f(9.0)), rubber),
            fall.position,
            vec3f(3.0, -4.0, 1.0),
        ),
        same_3d(contact_resolve_3d(fall, radius, ground_3d(0.5), rubber), fall.position, vec3f(3.0, 4.0, 1.0)),
        same_3d(contact_resolve_3d(rise, radius, ground_3d(0.25), material(1.0, 1.0)), vec3f(1.0, 2.25, 3.0), vec3f(3.0, 4.0, 1.0)),
    );
}

// At the threshold of 0.125 the particle stops approaching. At 0.25 it bounces.
@expects(vec4f(0.0, 0.25, 0.0, 0.25))
fn test_contact_resolve_rest_speed() -> vec4f {
    let rubber = material(1.0, 0.0);
    return vec4f(
        contact_resolve_2d(ParticleState_2d(vec2f(0.0), vec2f(0.0, -0.125)), radius, ground_2d(0.5), rubber).velocity.y,
        contact_resolve_2d(ParticleState_2d(vec2f(0.0), vec2f(0.0, -0.25)), radius, ground_2d(0.5), rubber).velocity.y,
        contact_resolve_3d(ParticleState_3d(vec3f(0.0), vec3f(0.0, -0.125, 0.0)), radius, ground_3d(0.5), rubber).velocity.y,
        contact_resolve_3d(ParticleState_3d(vec3f(0.0), vec3f(0.0, -0.25, 0.0)), radius, ground_3d(0.5), rubber).velocity.y,
    );
}

// At the threshold, normal velocity changes by just 0.125 regardless of restitution.
// Friction 1 therefore removes 0.125 from sliding speed.
@expects(vec2(true))
fn test_contact_resolve_friction_at_rest_speed() -> vec2<bool> {
    let flat = ParticleState_2d(vec2f(0.0), vec2f(1.0, -0.125));
    let solid = ParticleState_3d(vec3f(0.0), vec3f(0.0, -0.125, 1.0));
    return vec2(
        same_2d(contact_resolve_2d(flat, radius, ground_2d(0.5), material(1.0, 1.0)), vec2f(0.0), vec2f(0.875, 0.0)),
        same_3d(contact_resolve_3d(solid, radius, ground_3d(0.5), material(1.0, 1.0)), vec3f(0.0), vec3f(0.0, 0.0, 0.875)),
    );
}

// Ground rising at 0.125 carries a stationary particle upwards at 0.125 without a
// bounce. A particle falling at 0.125 approaches at 0.25 relative to the ground and
// rebounds at 0.125 + 0.25 = 0.375.
@expects(vec2f(0.125, 0.375))
fn test_contact_resolve_rest_speed_on_moving_surface() -> vec2f {
    let rising = SurfaceSample_2d(0.5, vec2f(0.0, 1.0), vec2f(0.0, 0.125));
    let rubber = material(1.0, 0.0);
    return vec2f(
        contact_resolve_2d(ParticleState_2d(vec2f(0.0), vec2f(0.0)), radius, rising, rubber).velocity.y,
        contact_resolve_2d(ParticleState_2d(vec2f(0.0), vec2f(0.0, -0.125)), radius, rising, rubber).velocity.y,
    );
}

// A correction capped at 1 leaves 2.5 - 1 = 1.5 of overlap.
@expects(vec2f(1.0))
fn test_contact_resolve_limits_correction() -> vec2f {
    let slow = ContactMaterial(0.0, 0.0, 0.0, 1.0);
    return vec2f(
        contact_resolve_2d(ParticleState_2d(vec2f(0.0), vec2f(0.0)), radius, ground_2d(-2.0), slow).position.y,
        contact_resolve_3d(ParticleState_3d(vec3f(0.0), vec3f(0.0)), radius, ground_3d(-2.0), slow).position.y,
    );
}

// Ground moving sideways at 6 and up at 2 meets a stationary particle. The relative
// slide is -6 and approach speed is 2. Restitution 0.5 changes normal velocity by 3, so
// the particle rises at 3. Friction 1 adds 3 sideways.
@expects(vec2(true))
fn test_contact_resolve_moving_surface() -> vec2<bool> {
    let flat = SurfaceSample_2d(0.5, vec2f(0.0, 1.0), vec2f(6.0, 2.0));
    let solid = SurfaceSample_3d(0.5, vec3f(0.0, 1.0, 0.0), vec3f(0.0, 2.0, 6.0));
    return vec2(
        same_2d(
            contact_resolve_2d(ParticleState_2d(vec2f(0.0), vec2f(0.0)), radius, flat, material(0.5, 1.0)),
            vec2f(0.0),
            vec2f(3.0, 3.0),
        ),
        same_3d(
            contact_resolve_3d(ParticleState_3d(vec3f(0.0), vec3f(0.0)), radius, solid, material(0.5, 1.0)),
            vec3f(0.0),
            vec3f(0.0, 3.0, 3.0),
        ),
    );
}

// For normal n = (0, 0.6, 0.8), relative velocity (3, -2.4, -3.2) equals (3, 0, 0) - 4
// n. Restitution 0.5 gives 2 n = (0, 1.2, 1.6). Friction removes 0.25 * 6 = 1.5 from
// sliding speed. Add the surface velocity (1, 2, 3) to get (2.5, 3.2, 4.6). Overlap
// 0.25 gives displacement 0.25 n.
@expects(true)
fn test_contact_resolve_on_moving_slope_3d() -> bool {
    let state = ParticleState_3d(vec3f(0.0), vec3f(4.0, -0.4, -0.2));
    let slope = SurfaceSample_3d(0.25, vec3f(0.0, 0.6, 0.8), vec3f(1.0, 2.0, 3.0));
    let end = contact_resolve_3d(state, radius, slope, material(0.5, 0.25));
    return same_3d(end, vec3f(0.0, 0.15, 0.2), vec3f(2.5, 3.2, 4.6));
}

// A zero correction cap leaves the overlap intact. The bounce still follows
// `test_contact_resolve_bounce_and_friction_2d`.
@expects(vec2(true))
fn test_contact_resolve_without_correction() -> vec2<bool> {
    let fixed = ContactMaterial(0.5, 0.25, 0.125, 0.0);
    let flat = ParticleState_2d(vec2f(1.0, 0.25), vec2f(3.0, -4.0));
    let solid = ParticleState_3d(vec3f(1.0, 0.25, 2.0), vec3f(3.0, -4.0, 0.0));
    return vec2(
        same_2d(contact_resolve_2d(flat, radius, ground_2d(0.25), fixed), flat.position, vec2f(1.5, 2.0)),
        same_3d(contact_resolve_3d(solid, radius, ground_3d(0.25), fixed), solid.position, vec3f(1.5, 2.0, 0.0)),
    );
}

// At 2^26 the next larger f32 is 8 away. Stopping a fast slide must recover the surface
// velocity exactly. A separate impact with restitution 2^-26 gives rebound speed 2^26 *
// 2^-26 = 1.
@expects(vec4(true))
fn test_contact_resolve_high_speed() -> vec4<bool> {
    let fast = 67108864.0;
    let moving2 = SurfaceSample_2d(0.5, vec2f(0.0, 1.0), vec2f(1.0, 0.0));
    let moving3 = SurfaceSample_3d(0.5, vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0));
    let sticky = ContactMaterial(0.0, 2.0, 0.0, 1.0);
    let dull = ContactMaterial(1.0 / fast, 0.0, 0.0, 1.0);
    let flat = ParticleState_2d(vec2f(0.0), vec2f(fast, -fast));
    let solid = ParticleState_3d(vec3f(0.0), vec3f(fast, -fast, 0.0));
    return vec4(
        all(contact_resolve_2d(flat, radius, moving2, sticky).velocity == vec2f(1.0, 0.0)),
        all(contact_resolve_3d(solid, radius, moving3, sticky).velocity == vec3f(1.0, 0.0, 0.0)),
        all(contact_resolve_2d(flat, radius, ground_2d(0.5), dull).velocity == vec2f(fast, 1.0)),
        all(contact_resolve_3d(solid, radius, ground_3d(0.5), dull).velocity == vec3f(fast, 1.0, 0.0)),
    );
}

// With gravity 10, a drop of 1.25 m takes 0.5 s and gives speed 5 m/s. Restitution 0.5
// gives a rebound at 2.5 m/s to height 2.5^2 / 20 = 0.3125 m. Check for rest on the
// ground after 5 s.
@expects(vec3(true))
fn test_ball_drops_bounces_and_settles() -> vec3<bool> {
    let gravity = vec3f(0.0, -10.0, 0.0);
    let dt = 1.0 / 512.0;
    let ball = ContactMaterial(0.5, 0.5, 0.1, 1.0);
    var state = ParticleState_3d(vec3f(0.0, 1.25 + radius, 0.0), vec3f(0.0));
    var landed = false;
    var highest = 0.0;
    var fastest_fall = 0.0;
    for (var i = 0u; i < 2560u; i++) {
        state = particle_step_3d(state, gravity, vec3f(0.0), 0.0, dt);
        fastest_fall = min(fastest_fall, state.velocity.y);
        state = contact_resolve_3d(state, radius, ground_3d(state.position.y), ball);
        landed = landed || state.velocity.y > 0.0;
        if landed {
            highest = max(highest, state.position.y - radius);
        }
    }
    // Gravity changes velocity by about 0.02 per step. Near impact the ball travels
    // about 0.01 per step.
    return vec3(
        abs(fastest_fall + 5.0) <= 0.03,
        abs(highest - 0.3125) <= 0.02,
        abs(state.position.y - radius) <= 1e-4 && length(state.velocity) <= 1e-4,
    );
}

// At 60 Hz with gravity 9.8 and restitution 0.7, the threshold estimate is 9.8 / 60 /
// 0.3 ≈ 0.5444. Use 0.55 and check that each drop bounces before coming to rest within
// 30 s.
@expects(vec2(true))
fn test_bouncy_ball_settles_with_documented_rest_speed() -> vec2<bool> {
    let gravity = vec3f(0.0, -9.8, 0.0);
    let ball = ContactMaterial(0.7, 0.5, 0.55, 1.0);
    var settled = true;
    var bounced = true;
    for (var k = 1u; k <= 8u; k++) {
        var state = ParticleState_3d(vec3f(0.0, radius + 0.37 * f32(k), 0.0), vec3f(0.0));
        var fastest_rise = 0.0;
        for (var i = 0u; i < 1800u; i++) {
            state = particle_step_3d(state, gravity, vec3f(0.0), 0.0, 1.0 / 60.0);
            state = contact_resolve_3d(state, radius, ground_3d(state.position.y), ball);
            fastest_rise = max(fastest_rise, state.velocity.y);
        }
        settled = settled && abs(state.position.y - radius) <= 1e-4 && length(state.velocity) <= 1e-4;
        bounced = bounced && fastest_rise >= 1.0;
    }
    return vec2(settled, bounced);
}

// Friction slows the slide by 0.5 * 10 = 5 per second. Starting at 2 gives a stopping
// time of 2 / 5 = 0.4 s and distance 2^2 / (2 * 5) = 0.4.
@expects(vec2(true))
fn test_sliding_particle_stops() -> vec2<bool> {
    let dt = 1.0 / 512.0;
    let block = ContactMaterial(0.0, 0.5, 0.1, 1.0);
    var state = ParticleState_3d(vec3f(0.0, radius, 0.0), vec3f(2.0, 0.0, 0.0));
    var halfway_speed = 0.0;
    for (var i = 0u; i < 512u; i++) {
        state = particle_step_3d(state, vec3f(0.0, -10.0, 0.0), vec3f(0.0), 0.0, dt);
        state = contact_resolve_3d(state, radius, ground_3d(state.position.y), block);
        if i == 101u {
            // At 102 / 512 ≈ 0.2 s the speed should be about 2 - 5 * 0.2 = 1.
            halfway_speed = state.velocity.x;
        }
    }
    return vec2(
        abs(halfway_speed - 1.0) <= 0.02,
        abs(state.position.x - 0.4) <= 0.01 && abs(state.velocity.x) <= 1e-4,
    );
}

// In 0.5 s the ball moves from (1, 1, 0) to (4, 0, 0), sliding 3 and dropping 1
// towards the ground at y = 0. Its radius is 0.5, so lifting it by 0.5 undoes
// half the drop. The final height is 0.5 and the vertical velocity is (0.5 - 1)
// / 0.5 = -1. Friction 0.25 removes 0.125 of the slide, leaving speed 2.875 /
// 0.5 = 5.75. Friction 6 can remove all 3 and stop the slide.
@expects(vec2(true))
fn test_contact_project_stops_approach_and_slows_sliding() -> vec2<bool> {
    let previous = vec3f(1.0, 1.0, 0.0);
    let position = vec3f(4.0, 0.0, 0.0);
    return vec2(
        same_3d(contact_project_3d(position, previous, radius, ground_3d(0.0), 0.25, 10.0, 0.5), vec3f(3.875, 0.5, 0.0), vec3f(5.75, -1.0, 0.0)),
        same_3d(contact_project_3d(position, previous, radius, ground_3d(0.0), 6.0, 10.0, 0.5), vec3f(1.0, 0.5, 0.0), vec3f(0.0, -1.0, 0.0)),
    );
}

// The ball already overlaps the floor by 0.25. Correcting that overlap must
// preserve its velocity when it slides sideways or rises 0.125, even with
// strong friction. If it sinks another 0.125, only 0.125 of the total push of
// 0.375 counters new motion. Friction 2 therefore
// removes 0.25 from a slide of 1.
@expects(vec3(true))
fn test_contact_project_older_overlap_adds_no_velocity() -> vec3<bool> {
    let previous = vec3f(0.0, 0.25, 0.0);
    return vec3(
        same_3d(contact_project_3d(vec3f(1.0, 0.25, 0.0), previous, radius, ground_3d(0.25), 2.0, 10.0, 0.5), vec3f(1.0, 0.5, 0.0), vec3f(2.0, 0.0, 0.0)),
        same_3d(contact_project_3d(vec3f(1.0, 0.375, 0.0), previous, radius, ground_3d(0.375), 2.0, 10.0, 0.5), vec3f(1.0, 0.5, 0.0), vec3f(2.0, 0.25, 0.0)),
        same_3d(contact_project_3d(vec3f(1.0, 0.125, 0.0), previous, radius, ground_3d(0.125), 2.0, 10.0, 0.5), vec3f(0.75, 0.5, 0.0), vec3f(1.5, 0.0, 0.0)),
    );
}

// With a gap or no surface normal, keep the solver's position. Moving 1 in 0.5
// s gives speed 2. Sliding level while just touching also needs no correction.
@expects(vec3(true))
fn test_contact_project_without_contact() -> vec3<bool> {
    let previous = vec3f(0.0, 1.0, 0.0);
    let deep = SurfaceSample_3d(-1.0, vec3f(0.0), vec3f(4.0));
    return vec3(
        same_3d(contact_project_3d(vec3f(0.0, 2.0, 0.0), previous, radius, ground_3d(0.75), 1.0, 10.0, 0.5), vec3f(0.0, 2.0, 0.0), vec3f(0.0, 2.0, 0.0)),
        same_3d(contact_project_3d(vec3f(0.0, 0.0, 0.0), previous, radius, deep, 1.0, 10.0, 0.5), vec3f(0.0), vec3f(0.0, -2.0, 0.0)),
        same_3d(contact_project_3d(vec3f(1.0, 1.0, 0.0), previous, radius, ground_3d(0.5), 1.0, 10.0, 0.5), vec3f(1.0, 1.0, 0.0), vec3f(2.0, 0.0, 0.0)),
    );
}

// The ball starts 0.25 deep and sinks another 0.125 while sliding 1 along z.
// Undo the full 0.125 first. Only the original overlap is subject to the cap of
// 0.0625, so y = 0.25 + 0.0625. Friction 2 removes 0.25 of the slide, leaving
// speed 0.75 / 0.5 = 1.5.
@expects(true)
fn test_contact_project_limits_only_older_overlap() -> bool {
    let state = contact_project_3d(vec3f(0.0, 0.125, 1.0), vec3f(0.0, 0.25, 0.0), radius, ground_3d(0.125), 2.0, 0.0625, 0.5);
    return same_3d(state, vec3f(0.0, 0.3125, 0.75), vec3f(0.0, 0.0, 1.5));
}

// The floor moves sideways by 2^25 per step. The next larger f32 is 4 away, so
// subtracting and adding the floor motion can erase a slide of 1. With zero
// friction the slide must survive.
@expects(true)
fn test_contact_project_fast_smooth_surface_keeps_sliding() -> bool {
    let floor = SurfaceSample_3d(0.25, vec3f(0.0, 1.0, 0.0), vec3f(33554432.0, 0.0, 0.0));
    let state = contact_project_3d(vec3f(1.0, 0.25, 0.0), vec3f(0.0, 0.25, 0.0), radius, floor, 0.0, 10.0, 1.0);
    return same_3d(state, vec3f(1.0, 0.5, 0.0), vec3f(1.0, 0.0, 0.0));
}

// The floor moves (2, 0.5, 0) in 0.5 s and reaches a stationary ball. Relative
// to the floor, the ball approaches by 0.5 and slides by -2. Friction 4 cancels
// all 2 of the slide, carrying the ball with the floor. Friction 1 removes 0.5,
// changing the sideways speed by 1.
@expects(vec2(true))
fn test_contact_project_moving_surface_carries_particle() -> vec2<bool> {
    let floor = SurfaceSample_3d(0.0, vec3f(0.0, 1.0, 0.0), vec3f(4.0, 1.0, 0.0));
    let start = vec3f(0.0, 0.5, 0.0);
    return vec2(
        same_3d(contact_project_3d(start, start, radius, floor, 4.0, 10.0, 0.5), vec3f(2.0, 1.0, 0.0), vec3f(4.0, 1.0, 0.0)),
        same_3d(contact_project_3d(start, start, radius, floor, 1.0, 10.0, 0.5), vec3f(0.5, 1.0, 0.0), vec3f(1.0, 1.0, 0.0)),
    );
}

// Release a ball on a slope with sine 0.6 and cosine 0.8. Offset the slope from
// the origin to expose rounding errors. For 600 steps of 1/600 s, predict the
// position using the end velocity, then correct for contact. The correction cap
// is much smaller than the first drop of 2.7e-5. Return downhill distance,
// downhill speed and the largest gap or overlap after any step.
fn slide_down(friction: f32) -> vec3f {
    let normal = vec3f(0.36, 0.8, 0.48);
    let downhill = vec3f(0.48, -0.6, 0.64);
    let base = vec3f(3.0, -2.0, 1.0);
    let dt = 1.0 / 600.0;
    let start = base + normal * radius;
    var state = ParticleState_3d(start, vec3f(0.0));
    var worst_gap = 0.0;
    for (var i = 0; i < 600; i++) {
        let position = state.position + (state.velocity + vec3f(0.0, -9.8, 0.0) * dt) * dt;
        let surface = SurfaceSample_3d(dot(position - base, normal), normal, vec3f(0.0));
        state = contact_project_3d(position, state.position, radius, surface, friction, 1e-6, dt);
        worst_gap = max(worst_gap, abs(dot(state.position - base, normal) - radius));
    }
    return vec3f(dot(state.position - start, downhill), dot(state.velocity, downhill), worst_gap);
}

// Friction above 0.6 / 0.8 = 0.75 holds the ball. At friction 0.5 the
// acceleration is 9.8 * (0.6 - 0.5 * 0.8) = 1.96. With no friction it is 5.88.
// After 1 s these are also the expected speeds. The ball must stay on the
// slope. Allow a few units in the last place (2.4e-7 each near 3) for position
// and that much per step for velocity.
@expects(vec4(true))
fn test_contact_project_on_slope() -> vec4<bool> {
    let held = slide_down(0.8);
    let slowed = slide_down(0.5);
    let free = slide_down(0.0);
    return vec4(
        abs(held.x) <= 2e-6 && abs(held.y) <= 5e-4,
        abs(slowed.y - 1.96) <= 5e-3,
        abs(free.y - 5.88) <= 5e-3,
        max(held.z, max(slowed.z, free.z)) <= 2e-6,
    );
}

// Release a 3 kg solid ball on the same slope as `slide_down`. After 600 steps (1 s), return
// downhill speed in m/s, spin about normal × downhill in rad/s and the largest gap or overlap
// in metres over all steps.
fn roll_down(friction: f32) -> vec3f {
    let normal = vec3f(0.36, 0.8, 0.48);
    let downhill = vec3f(0.48, -0.6, 0.64);
    let dt = 1.0 / 600.0;
    let ball = RigidBody_3d(vec3f(1.0 / (0.4 * 3.0 * radius * radius)), 1.0 / 3.0);
    var state = RigidState_3d(RigidPose_3d(normal * radius, vec4f(0.0, 0.0, 0.0, 1.0)), vec3f(0.0), vec3f(0.0));
    var worst_gap = 0.0;
    for (var i = 0; i < 600; i++) {
        state = rigid_step_3d(state, ball, RigidLoad_3d(), vec3f(0.0, -9.8, 0.0), dt);
        let surface = SurfaceSample_3d(dot(state.pose.position, normal), normal, vec3f(0.0));
        state = contact_project_rigid_3d(state, ball, vec3f(0.0), radius, surface, friction, 1e-6, dt).state;
        worst_gap = max(worst_gap, abs(dot(state.pose.position, normal) - radius));
    }
    return vec3f(dot(state.velocity, downhill), dot(state.spin, cross(normal, downhill)), worst_gap);
}

// Without friction the ball slides at 9.8 × 0.6 = 5.88 m/s after 1 s and never spins.
// For a solid ball, inertia is 0.4 × mass × radius². Rolling without slipping gives a speed of
// 5.88 / (1 + 0.4) = 4.2 m/s and a spin of 4.2 / 0.5 = 8.4 rad/s.
// At friction 0.1 the ball slips. Friction slows it by 0.1 × 9.8 × 0.8 = 0.784 m/s, leaving
// 5.096 m/s and a spin of 0.784 / (0.4 × 0.5) = 3.92 rad/s.
@expects(vec4(true))
fn test_contact_rigid_ball_rolls_or_slips() -> vec4<bool> {
    let rolling = roll_down(0.5);
    let slipping = roll_down(0.1);
    let sliding = roll_down(0.0);
    return vec4(
        abs(rolling.x - 4.2) <= 5e-3 && abs(rolling.y - 8.4) <= 1e-2,
        abs(slipping.x - 5.096) <= 5e-3 && abs(slipping.y - 3.92) <= 1e-2,
        abs(sliding.x - 5.88) <= 5e-3 && abs(sliding.y) <= 1e-3,
        max(rolling.z, max(slipping.z, sliding.z)) <= 1e-5,
    );
}

// The bar falls 3 × 0.5 = 1.5 m this step. At 1 m from the centre, a unit push corrects 0.5 m
// by lifting the 2 kg bar and 1 m by rotating it (inertia 1 kg m²). So a push of 1 kg m
// reduces the fall speed by 0.5 / 0.5 = 1 m/s and adds 1 / 0.5 = 2 rad/s of spin.
// Of the 0.25 m of earlier overlap, only 0.15 m is corrected. The centre rises another 0.15 /
// 3 = 0.05 m without gaining speed.
@expects(vec4(true))
fn test_contact_rigid_off_centre() -> vec4<bool> {
    let bar = RigidBody_3d(vec3f(1.0), 0.5);
    let start = RigidPose_3d(vec3f(0.0, 5.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0));
    let falling = RigidState_3d(start, vec3f(0.0, -3.0, 0.0), vec3f(0.0));
    let landed = contact_project_rigid_3d(falling, bar, vec3f(1.0, 0.0, 0.0), 0.0, ground_3d(-1.75), 0.5, 0.15, 0.5);
    return vec4(
        approx_eq_abs_vec3f(landed.push, vec3f(0.0, 1.0, 0.0), tolerance)
            && approx_eq_abs_vec3f(landed.offset, vec3f(1.0, 0.0, 0.0), tolerance),
        approx_eq_abs_vec3f(landed.state.velocity, vec3f(0.0, -2.0, 0.0), tolerance),
        approx_eq_abs_vec3f(landed.state.spin, vec3f(0.0, 0.0, 2.0), tolerance),
        approx_eq_abs_vec3f(landed.state.pose.position, vec3f(0.0, 5.55, 0.0), tolerance),
    );
}

// The block cannot turn. In 0.5 s the floor rises 0.5 m and moves sideways 2 m. Friction of 4
// carries the block all the way. Friction of 1 carries it only 0.5 m sideways.
@expects(vec2(true))
fn test_contact_rigid_moving_surface_carries_body() -> vec2<bool> {
    let block = RigidBody_3d(vec3f(0.0), 0.25);
    let floor = SurfaceSample_3d(0.0, vec3f(0.0, 1.0, 0.0), vec3f(4.0, 1.0, 0.0));
    let start = RigidState_3d(RigidPose_3d(vec3f(0.0, 0.5, 0.0), vec4f(0.0, 0.0, 0.0, 1.0)), vec3f(0.0), vec3f(0.0));
    let held = contact_project_rigid_3d(start, block, vec3f(0.0), radius, floor, 4.0, 10.0, 0.5);
    let slipping = contact_project_rigid_3d(start, block, vec3f(0.0), radius, floor, 1.0, 10.0, 0.5);
    return vec2(
        approx_eq_abs_vec3f(held.state.pose.position, vec3f(2.0, 1.0, 0.0), tolerance)
            && approx_eq_abs_vec3f(held.state.velocity, vec3f(4.0, 1.0, 0.0), tolerance),
        approx_eq_abs_vec3f(slipping.state.pose.position, vec3f(0.5, 1.0, 0.0), tolerance)
            && approx_eq_abs_vec3f(slipping.state.velocity, vec3f(1.0, 1.0, 0.0), tolerance),
    );
}

// Rest a log lengthwise down the slope on a sphere at each end. Return its downhill speed
// after 1 s. Friction above 0.6 / 0.8 holds it still. At 0.5 expect 9.8 × (0.6 - 0.5 × 0.8) =
// 1.96 m/s.
fn log_down(friction: f32) -> f32 {
    let normal = vec3f(0.36, 0.8, 0.48);
    let downhill = vec3f(0.48, -0.6, 0.64);
    let dt = 1.0 / 600.0;
    let log = RigidBody_3d(1.0 / vec3f(1.0, 0.05, 1.0), 1.0 / 3.0);
    let along = quat_from_mat3(mat3x3f(cross(downhill, normal), downhill, normal));
    var state = RigidState_3d(RigidPose_3d(normal * 0.125, along), vec3f(0.0), vec3f(0.0));
    for (var i = 0; i < 600; i++) {
        state = rigid_step_3d(state, log, RigidLoad_3d(), vec3f(0.0, -9.8, 0.0), dt);
        for (var end = -1.0; end < 2.0; end += 2.0) {
            let point = vec3f(0.0, end, 0.0);
            let distance = dot(rigid_point_position_3d(state.pose, point), normal);
            let surface = SurfaceSample_3d(distance, normal, vec3f(0.0));
            state = contact_project_rigid_3d(state, log, point, 0.125, surface, friction, 1e-4, dt).state;
        }
    }
    return dot(state.velocity, downhill);
}

@expects(vec2(true))
fn test_contact_rigid_log_on_slope() -> vec2<bool> {
    return vec2(abs(log_down(0.9)) <= 0.02, abs(log_down(0.5) - 1.96) <= 0.05);
}

// The contact point slides at 1 m/s along both x and z. The body rotates much more easily
// about x, so equal friction along both axes would spin it up and increase its energy.
// With a 1 m lever arm, translation and rotation change the point's speed by 1 + 1 along x and
// 1 + 64 along z per unit of impulse. Stopping it takes impulses of -1/2 and -1/65 N s.
// Scaling that pair to the friction limit of 0.4 N s gives -0.399811 and -0.012302 N s.
// For 1 kg these are also the changes in speed along x and z. The spin about x is 64 ×
// 0.012302 ≈ 0.7873 rad/s. Translation and rotation together leave about 0.753 J.
@expects(vec3(true))
fn test_contact_rigid_friction_never_adds_energy() -> vec3<bool> {
    let dt = 1.0 / 1024.0;
    let body = RigidBody_3d(vec3f(64.0, 1.0, 1.0), 1.0);
    let start = RigidPose_3d(vec3f(0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0));
    let striking = RigidState_3d(start, vec3f(1.0, -1.0, 1.0), vec3f(0.0));
    let after = contact_project_rigid_3d(striking, body, vec3f(0.0), 1.0, ground_3d(1.0 - dt), 0.4, 0.0, dt).state;
    let energy = 0.5 * (dot(after.velocity, after.velocity) + dot(after.spin, after.spin / body.inverse_inertia));
    return vec3(
        approx_eq_abs_vec3f(after.velocity, vec3f(0.600189, 0.0, 0.987698), 1e-3),
        approx_eq_abs_vec3f(after.spin, vec3f(0.787320, 0.0, -0.399811), 2e-3),
        abs(energy - 0.752654) <= 1e-3,
    );
}

// The contact point starts directly over its landing spot. An upward impulse turns the body
// and starts the point sliding sideways. With a 1 m offset on each axis, each N s changes the
// speed by 1.5 m/s along the impulse and 1 m/s on the other axis.
// Preventing slip needs friction of 1 / 1.5. At 0.5, an impulse of 1 N s up and 0.5 N s back
// stops the point's fall (1.5 - 0.5 = 1 m/s).
@expects(true)
fn test_contact_rigid_friction_without_sliding() -> bool {
    let dt = 1.0 / 1024.0;
    let falling = RigidState_3d(RigidPose_3d(vec3f(0.0), vec4f(0.0, 0.0, 0.0, 1.0)), vec3f(0.0, -1.0, 0.0), vec3f(0.0));
    let landed = contact_project_rigid_3d(falling, RigidBody_3d(vec3f(1.0), 0.5), vec3f(1.0, -1.0, 0.0), 0.0, ground_3d(-dt), 0.5, 0.0, dt);
    return approx_eq_abs_vec3f(landed.push / dt, vec3f(-0.5, 1.0, 0.0), 1e-5);
}

// Expect no push or change of state for a gap, a zero surface normal or a fixed body.
@expects(vec3(true))
fn test_contact_rigid_without_contact() -> vec3<bool> {
    let ball = RigidBody_3d(vec3f(1.0), 1.0);
    let state = RigidState_3d(RigidPose_3d(vec3f(1.0), vec4f(0.0, 0.0, 0.0, 1.0)), vec3f(0.0, -9.0, 2.0), vec3f(3.0));
    let above = contact_project_rigid_3d(state, ball, vec3f(1.0), radius, ground_3d(0.75), 1.0, 10.0, 0.5);
    let lost = contact_project_rigid_3d(state, ball, vec3f(1.0), radius, SurfaceSample_3d(-1.0, vec3f(0.0), vec3f(0.0)), 1.0, 10.0, 0.5);
    let fixed = contact_project_rigid_3d(state, RigidBody_3d(vec3f(0.0), 0.0), vec3f(1.0), radius, ground_3d(-1.0), 1.0, 10.0, 0.5);
    return vec3(is_untouched(above, state), is_untouched(lost, state), is_untouched(fixed, state));
}

fn is_untouched(contact: RigidContact_3d, state: RigidState_3d) -> bool {
    return all(contact.push == vec3f(0.0)) && all(contact.state.pose.position == state.pose.position)
        && all(contact.state.pose.orientation == state.pose.orientation) && all(contact.state.velocity == state.velocity) && all(contact.state.spin == state.spin);
}
