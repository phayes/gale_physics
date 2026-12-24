//! Let round particles bounce off surfaces and use friction to slow their slide.
//! For objects that can also turn, such as a rolling ball or a tipping crate, use
//! `contact_project_rigid_3d`. It handles friction without adding a bounce.
//!
//! Move the particle, sample the surface at its new centre, then resolve contact. Draw
//! the particle before moving it again to avoid introducing another overlap.
//!
//! ```wesl
//! import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
//! import gale_physics::collision::surface::SurfaceSample_3d;
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//!
//! // Bounce a ball of radius 0.1 on ground at y = 0. A rest speed of 0.6
//! // lets the ball settle for steps of 1/60 s or less.
//! fn bounce(ball: ParticleState_3d, dt: f32) -> ParticleState_3d {
//!     let rubber = ContactMaterial(0.7, 0.5, 0.6, 0.1);
//!     let moved = particle_step_3d(ball, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.1, dt);
//!     let ground = SurfaceSample_3d(moved.position.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
//!     return contact_resolve_3d(moved, 0.1, ground, rubber);
//! }
//! ```
//!
//! ### Step length
//!
//! Contact checks use only the particle's final position. They can miss a collision
//! or catch it after the particle has entered the surface. Shorter steps help with
//! three common problems.
//!
//! - A particle can pass through a thin object if it travels farther than its radius plus
//!   half the object's thickness in one step. `gale_physics::collision::sweep` prevents this
//!   without shorter steps.
//! - Bounces can grow higher over time when restitution is close to 1.
//! - A particle held on a slope by friction can creep downhill. `contact_project_3d`
//!   avoids this for particles that don't need to bounce.

import gale_physics::collision::surface::{SurfaceSample_2d, SurfaceSample_3d, rigid_point_velocity_3d};
import gale_physics::dynamics::particle::{ParticleState_2d, ParticleState_3d};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_inverse_mass_matrix_3d,
    rigid_push_3d,
    rigid_shift_3d
};
import nibe_gpu::linalg::matrix::positive_definite_solve_3x3;
import nibe_gpu::transforms::quaternion::quat_rotate;

/// Settings for bounce, sliding and overlap at a single contact.
public struct ContactMaterial {
    /// Fraction of the incoming speed perpendicular to the surface returned in a
    /// bounce. Use 0 for no bounce and 1 for a perfect bounce. Must be in [0, 1]. At
    /// exactly 1, bouncing generally never settles.
    restitution: f32,
    /// Nonnegative coefficient of friction. Use 0 for a frictionless surface like ideal
    /// ice or about 1 for rubber.
    friction: f32,
    /// Maximum approach speed that suppresses a bounce, in length units per second.
    /// Must be nonnegative. To let particles settle under gravity with restitution
    /// below 1, choose a little more than `gravity * dt / (1 - restitution)`.
    /// Use the magnitude of gravity and the longest expected step in seconds.
    rest_speed: f32,
    /// Maximum distance a single correction can move the particle, in length units.
    /// Must be nonnegative. A small cap spreads deep corrections over several steps.
    max_correction: f32,
}

/// Returns the displacement to add to the particle's position to reduce overlap. Sample
/// `surface` at the centre of the particle. Supply its `radius` and `max_correction` as
/// nonnegative lengths.
///
/// The displacement points along the outward normal and has length
/// `radius - surface.distance`, capped at `max_correction`. It is zero if there is no
/// overlap or the normal is zero.
@must_use
public fn contact_correction_2d(radius: f32, surface: SurfaceSample_2d, max_correction: f32) -> vec2f {
    return surface.normal * clamp(radius - surface.distance, 0.0, max_correction);
}

/// Returns the displacement to add to the particle's position to reduce overlap. Sample
/// `surface` at the centre of the particle. Supply its `radius` and `max_correction` as
/// nonnegative lengths.
///
/// The displacement points along the outward normal and has length
/// `radius - surface.distance`, capped at `max_correction`. It is zero if there is no
/// overlap or the normal is zero.
@must_use
public fn contact_correction_3d(radius: f32, surface: SurfaceSample_3d, max_correction: f32) -> vec3f {
    return surface.normal * clamp(radius - surface.distance, 0.0, max_correction);
}

// Returns the outward speed for a positive approach speed. At or below the threshold
// the particle has no outward speed.
fn rebound_speed(approach_speed: f32, material: ContactMaterial) -> f32 {
    if approach_speed <= material.rest_speed {
        return 0.0;
    }
    return material.restitution * approach_speed;
}

// Returns the fraction of sliding velocity left after friction, from 0 to 1. The change
// in normal velocity sets how much sliding speed friction can remove.
fn sliding_kept(sliding_speed: f32, normal_change: f32, friction: f32) -> f32 {
    let limit = friction * normal_change;
    if limit >= sliding_speed {
        return 0.0;
    }
    return 1.0 - limit / sliding_speed;
}

/// Returns the position and velocity of a round particle after contact. Supply a
/// nonnegative `radius` in length units and sample `surface` at `state.position`.
///
/// A gap of any size or a zero normal returns `state`, even if the particle is about
/// to hit. At contact or during overlap, the response depends on `material`.
///
/// - Push the particle out along the normal by at most `max_correction`. This
///   correction alone leaves velocity unchanged.
/// - If the particle is moving away or exactly parallel to the surface, keep its
///   velocity.
/// - For an incoming particle, stop motion into the surface at or below `rest_speed`.
///   Above it, reverse that motion and scale it by `restitution`.
/// - On impact, reduce sliding speed by at most `friction` times the change in the
///   normal component of velocity. Harder impacts give more grip. Friction never
///   reverses the slide.
///
/// All speeds here are relative to the surface. A moving surface can carry the particle
/// along. Relative speed never increases apart from rounding.
///
/// Allow a few units in the last place (ULP) of the larger of the particle and surface
/// velocities. To preserve small differences, keep both velocities small, for example
/// by measuring them relative to a moving vehicle. Friction is less accurate for
/// grazing impacts.
@must_use
public fn contact_resolve_2d(
    state: ParticleState_2d,
    radius: f32,
    surface: SurfaceSample_2d,
    material: ContactMaterial,
) -> ParticleState_2d {
    if surface.distance > radius || all(surface.normal == vec2f(0.0)) {
        return state;
    }
    let position = state.position + contact_correction_2d(radius, surface, material.max_correction);

    // Measure approach and sliding in the moving surface's frame.
    let relative = state.velocity - surface.velocity;
    let approach_speed = -dot(relative, surface.normal);
    if approach_speed <= 0.0 {
        return ParticleState_2d(position, state.velocity);
    }
    let sliding = relative + surface.normal * approach_speed;

    // Add the surface velocity last so a particle that stops relative to the surface
    // matches its velocity exactly.
    let rebound = rebound_speed(approach_speed, material);
    let kept = sliding_kept(length(sliding), approach_speed + rebound, material.friction);
    return ParticleState_2d(position, surface.velocity + (sliding * kept + surface.normal * rebound));
}

/// Returns the position and velocity of a round particle after contact. Supply a
/// nonnegative `radius` in length units and sample `surface` at `state.position`.
///
/// A gap of any size or a zero normal returns `state`, even if the particle is about
/// to hit. At contact or during overlap, the response depends on `material`.
///
/// - Push the particle out along the normal by at most `max_correction`. This
///   correction alone leaves velocity unchanged.
/// - If the particle is moving away or exactly parallel to the surface, keep its
///   velocity.
/// - For an incoming particle, stop motion into the surface at or below `rest_speed`.
///   Above it, reverse that motion and scale it by `restitution`.
/// - On impact, reduce sliding speed by at most `friction` times the change in the
///   normal component of velocity. Harder impacts give more grip. Friction never
///   reverses the slide.
///
/// All speeds here are relative to the surface. A moving surface can carry the particle
/// along. Relative speed never increases apart from rounding.
///
/// Allow a few units in the last place (ULP) of the larger of the particle and surface
/// velocities. To preserve small differences, keep both velocities small, for example
/// by measuring them relative to a moving vehicle. Friction is less accurate for
/// grazing impacts.
@must_use
public fn contact_resolve_3d(
    state: ParticleState_3d,
    radius: f32,
    surface: SurfaceSample_3d,
    material: ContactMaterial,
) -> ParticleState_3d {
    if surface.distance > radius || all(surface.normal == vec3f(0.0)) {
        return state;
    }
    let position = state.position + contact_correction_3d(radius, surface, material.max_correction);

    // Measure approach and sliding in the moving surface's frame.
    let relative = state.velocity - surface.velocity;
    let approach_speed = -dot(relative, surface.normal);
    if approach_speed <= 0.0 {
        return ParticleState_3d(position, state.velocity);
    }
    let sliding = relative + surface.normal * approach_speed;

    // Add the surface velocity last so a particle that stops relative to the surface
    // matches its velocity exactly.
    let rebound = rebound_speed(approach_speed, material);
    let kept = sliding_kept(length(sliding), approach_speed + rebound, material.friction);
    return ParticleState_3d(position, surface.velocity + (sliding * kept + surface.normal * rebound));
}

/// Returns a round particle's position and velocity after contact without a bounce.
/// Use this for particles held together by constraints, such as points on a rope. For
/// free particles that should bounce, use `contact_resolve_3d`.
///
/// Call this once per particle at the end of each step. The solver moves points
/// directly, so this function calculates velocity from the change in position. A
/// second call would count the first correction as motion. If several surfaces are
/// close, pick one with `surface_nearest_3d`.
///
/// - `position` is where the solver put the particle.
/// - `previous` is where it was at the start of the step.
/// - Sample `surface` at `position`. For a moving surface, use its location at the
///   end of the step.
/// - `radius` is a nonnegative length.
/// - `friction` is a nonnegative coefficient.
/// - `max_correction` is a nonnegative length. It limits how much overlap from
///   earlier steps you can remove in one step.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// If there is no overlap or the normal is zero, the result is `position` with
/// velocity `(position - previous) / dt`. When the particle overlaps the surface and
/// the normal is usable, the function takes these steps.
///
/// - Undo the part of this step's motion that went into the surface. There is no bounce.
/// - Reduce this step's sliding by at most `friction` times the distance undone. On a
///   slope that friction can hold, a resting particle stays in place apart from rounding.
/// - Divide the remaining motion by `dt` to get the velocity. If the particle crossed
///   a gap before landing, this velocity can still point into the surface. The next
///   step removes that inward motion.
/// - Push the particle out of any overlap left from before this step, by at most
///   `max_correction`. This does not change the velocity, so a particle that starts
///   inside an object is not launched out of it.
///
/// Sliding and approach are relative to the surface, so a moving surface carries the
/// particle along. The distance moved into the surface is measured along `normal`. This
/// is exact for a flat surface that moves without turning, and an estimate for others.
///
/// ### Precision
///
/// Motion smaller than the spacing of `f32` values at `position` is lost. At a coordinate
/// of 1000 and 600 steps per second, a particle released from rest never starts to fall.
/// Keep coordinates small by measuring them from a point near the object. The distances
/// that the particle and the surface move in one step must be zero or between 2^-60 and
/// 2^60. Friction may treat sliding of less than 2^-60 in one step as no sliding.
@must_use
public fn contact_project_3d(
    position: vec3f,
    previous: vec3f,
    radius: f32,
    surface: SurfaceSample_3d,
    friction: f32,
    max_correction: f32,
    dt: f32,
) -> ParticleState_3d {
    if surface.distance > radius || all(surface.normal == vec3f(0.0)) {
        return ParticleState_3d(position, (position - previous) / dt);
    }

    // Split this step's motion relative to the surface into approach and sliding.
    let carried = surface.velocity * dt;
    let relative = (position - previous) - carried;
    let approach = -dot(relative, surface.normal);
    let sliding = relative + surface.normal * approach;

    // Undoing this step's approach affects friction and velocity. Removing older overlap
    // only moves the particle.
    let overlap = max(radius - surface.distance, 0.0);
    let stopped = clamp(approach, 0.0, overlap);
    let older_overlap = surface.normal * min(overlap - stopped, max_correction);

    var correction = surface.normal * stopped;
    let limit = friction * stopped;
    if limit > 0.0 {
        let sliding_distance = length(sliding);
        if limit < sliding_distance {
            correction -= sliding * (limit / sliding_distance);
        } else if stopped < approach {
            correction -= sliding;
        } else {
            // The surface holds the particle completely. Start from `previous` so a
            // particle at rest on a still surface returns to it exactly.
            return ParticleState_3d(previous + (carried + older_overlap), surface.velocity);
        }
    }

    // Add only the corrections, so a fast surface does not round away the particle's own
    // motion.
    return ParticleState_3d(
        position + (correction + older_overlap),
        ((position - previous) + correction) / dt,
    );
}

/// Result of resolving one contact between a rigid body and a surface.
public struct RigidContact_3d {
    /// Updated pose, velocity and spin.
    state: RigidState_3d,
    /// Vector from the original centre of mass to the point of contact, in scene coordinates.
    offset: vec3f,
    /// Push on the body in scene coordinates, in units of mass times length. It is zero
    /// without contact and excludes corrections for earlier overlap. Divide by `dt * dt`
    /// for the force on the body. The surface feels the opposite force.
    push: vec3f,
}

/// Corrects a rigid body's motion where it meets a surface. Friction resists sliding and a
/// push off centre can turn the body. There is no bounce.
///
/// Place a small sphere wherever the body can touch the surface, for example at each end of a
/// log. Advance the body with `gale_physics::dynamics::rigid_body::rigid_step_3d`. Then call
/// this function once per sphere. Use the returned `state` to sample the surface for the next
/// sphere.
///
/// - `body` supplies the mass and resistance to rotation. Use the same properties as in the
///   motion step.
/// - Pass the latest `state`. Its velocity and spin must reflect earlier motion corrections
///   this step, as they do after `rigid_step_3d` and `rigid_shift_3d`.
/// - `point` is the offset from the centre of mass to the sphere's centre in the body's axes.
///   Use a nonnegative `radius` in the same length units.
/// - Sample `surface` at `rigid_point_position_3d(state.pose, point)`. For a moving surface,
///   use its position and velocity at the end of the step. Give a unit normal pointing
///   out of the surface, or zero if the direction is unknown.
/// - `friction` is a nonnegative coefficient. It limits the sideways push to this multiple of
///   the push perpendicular to the surface. Zero allows free sliding.
/// - `max_correction` is the maximum depth of earlier overlap to correct per call. Use a
///   nonnegative length.
/// - `dt` is the positive step duration in seconds.
///
/// The state stays unchanged if the sphere is clear of the surface, the surface normal is zero
/// or the body has zero inverse mass. Correcting earlier overlap changes only the pose, so a
/// body that starts inside the surface gains no speed from that correction. A body that lands
/// partway through a step may keep some inward speed until the next step.
///
/// One contact can disturb another, and several contacts may share the weight unevenly.
/// Shorter steps help. Only the body responds, so use this for surfaces whose motion the body
/// cannot change.
@must_use
public fn contact_project_rigid_3d(
    state: RigidState_3d,
    body: RigidBody_3d,
    point: vec3f,
    radius: f32,
    surface: SurfaceSample_3d,
    friction: f32,
    max_correction: f32,
    dt: f32,
) -> RigidContact_3d {
    // The surface pushes on the side of the sphere that faces it.
    let offset = quat_rotate(state.pose.orientation, point) - radius * surface.normal;
    let overlap = radius - surface.distance;
    if overlap < 0.0 || body.inverse_mass <= 0.0 || all(surface.normal == vec3f(0.0)) {
        return RigidContact_3d(state, offset, vec3f(0.0));
    }

    // Separate motion towards the surface from sliding along it. Stop only the part of the
    // approach that overlaps the surface.
    let relative = dt * (rigid_point_velocity_3d(state.velocity, state.spin, offset) - surface.velocity);
    let approach = -dot(relative, surface.normal);
    let sliding = relative + surface.normal * approach;
    let stopped = clamp(approach, 0.0, overlap);

    var push = vec3f(0.0);
    let response = rigid_inverse_mass_matrix_3d(state.pose, body, offset);
    if stopped > 0.0 {
        // First find the push that prevents sliding. If friction is too weak, keep its
        // sideways direction and reduce its strength. Pushing directly against the slide can
        // reverse it when the body turns.
        push = positive_definite_solve_3x3(response, stopped * surface.normal - sliding);
        let pressure = dot(push, surface.normal);
        let grip = push - pressure * surface.normal;
        if length(grip) > friction * pressure {
            let direction = surface.normal + friction * grip / max(length(grip), 1e-30);
            push = stopped / dot(surface.normal, response * direction) * direction;
        }
    }
    var after = rigid_shift_3d(state, body, rigid_force_at_3d(offset, push), dt);

    // Correct the remaining overlap without changing velocity or spin.
    let older_overlap = min(overlap - stopped, max_correction);
    let out = older_overlap / dot(surface.normal, response * surface.normal);
    after.pose = rigid_push_3d(after.pose, body, offset, out * surface.normal);
    return RigidContact_3d(after, offset, push);
}
