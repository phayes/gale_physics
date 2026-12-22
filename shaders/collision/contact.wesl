//! Let round particles bounce off surfaces and slow their sliding with friction.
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
//! Only the end of a step counts for contact. By then a particle can already overlap
//! the surface. Shorter steps reduce three common errors.
//!
//! - A particle can pass through a thin object if it travels farther than its diameter
//!   plus the object's thickness in one step.
//! - Bounces can grow higher over time when restitution is close to 1.
//! - A particle held on a slope by friction can creep downhill.

import gale_physics::collision::surface::{SurfaceSample_2d, SurfaceSample_3d};
import gale_physics::dynamics::particle::{ParticleState_2d, ParticleState_3d};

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
