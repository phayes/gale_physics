//! Let round particles bounce off surfaces and slow their sliding with friction. Stop rigid
//! bodies at surfaces with `contact_project_rigid_3d`.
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
//! - A particle can pass through a thin object if it travels farther than its diameter
//!   plus the object's thickness in one step.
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

/// A rigid body after contact at one point, and the push that the surface gave it.
public struct RigidContact_3d {
    /// The body after contact.
    state: RigidState_3d,
    /// Where the push acts, measured from the centre of mass along the scene's axes.
    offset: vec3f,
    /// Push on the body along the scene's axes, in mass times length. It is zero without contact.
    /// Divide by the square of the step length for the force. The surface feels the opposite.
    push: vec3f,
}

/// Stops one point of a rigid body at a surface, with friction and without a bounce. The push
/// also turns the body, so a falling log lands on one end and then drops flat.
///
/// Give a body a small sphere at each place that can touch something: one at each end of a log,
/// or one at each corner of a crate. Move the body with
/// `gale_physics::dynamics::rigid_body::rigid_step_3d`, then call this for each sphere in turn.
/// Sample the surface again for each one, because the previous contact moved the body.
///
/// - `state` is the body after this step's motion and any earlier corrections. Its velocity must
///   include those corrections, as `rigid_step_3d` and `rigid_shift_3d` ensure.
/// - `point` is the centre of the sphere, measured from the centre of mass along the body's own
///   axes, and `radius` is its nonnegative radius.
/// - Sample `surface` at `rigid_point_position_3d(state.pose, point)`. For a moving surface, use
///   its location at the end of the step.
/// - `friction` is a nonnegative coefficient.
/// - `max_correction` is a nonnegative length. It limits how much overlap from earlier steps you
///   can remove in one step.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// The body stays as it is without overlap, with a zero normal or with a zero inverse mass.
/// Removing overlap from earlier steps moves the body without changing its velocity, so a body
/// that starts inside an object is not launched out of it. A body that reaches the surface partway
/// through a step keeps some of its speed towards it until the next step.
///
/// Friction acts against sliding, with at most `friction` times the push along the normal. It
/// holds a body still on a slope that isn't too steep for it.
///
/// Several contacts on one body share its weight only roughly within a step, and a contact
/// can move one that was already resolved. Shorter steps reduce both errors. Two moving bodies
/// can't push each other this way.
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

    // Split this step's motion relative to the surface into approach and sliding.
    let relative = dt * (rigid_point_velocity_3d(state.velocity, state.spin, offset) - surface.velocity);
    let approach = -dot(relative, surface.normal);
    let sliding = relative + surface.normal * approach;
    let stopped = clamp(approach, 0.0, overlap);

    var push = vec3f(0.0);
    let response = rigid_inverse_mass_matrix_3d(state.pose, body, offset);
    if stopped > 0.0 {
        // Try a push that also stops all sliding. If it needs more friction than there is, let the
        // point slide and push against its direction instead.
        push = positive_definite_solve_3x3(response, stopped * surface.normal - sliding);
        let pressure = dot(push, surface.normal);
        if length(push - pressure * surface.normal) > friction * pressure {
            let slide = length(sliding);
            let along = sliding / max(slide, 1e-30);
            let rise = dot(surface.normal, response * surface.normal);
            let mixed = dot(surface.normal, response * along);

            // Friction may stop the sliding along this direction, but never reverse it.
            var grip = friction;
            let slowing = slide * mixed + stopped * dot(along, response * along);
            let allowed = max(slide * rise + stopped * mixed, 0.0);
            if allowed < friction * slowing {
                grip = allowed / slowing;
            }
            if rise <= grip * mixed {
                grip = 0.0;
            }
            push = stopped / (rise - grip * mixed) * (surface.normal - grip * along);
        }
    }
    var after = rigid_shift_3d(state, body, rigid_force_at_3d(offset, push), dt);

    // Move out of older overlap without gaining speed.
    let older_overlap = min(overlap - stopped, max_correction);
    let out = older_overlap / dot(surface.normal, response * surface.normal);
    after.pose = rigid_push_3d(after.pose, body, offset, out * surface.normal);
    return RigidContact_3d(after, offset, push);
}
