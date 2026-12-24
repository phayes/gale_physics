//! Stop fast particles from passing through thin objects.
//!
//! The contact functions only look at where a particle ends its step. A sweep follows the
//! straight path of the whole step and stops at the first surface in the way. Resolve the
//! contact there, then sweep the rest of the step with the new velocity.
//!
//! ```wesl
//! import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
//! import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d};
//! import gale_physics::collision::sweep::{sweep_begin_3d, sweep_done_3d, sweep_point_3d, sweep_step_3d};
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//! import nibe_gpu::sdf::gradient::sdf_box_grad_3d;
//!
//! // A fence 3 cm thick.
//! fn fence(point: vec3f) -> SurfaceSample_3d {
//!     return surface_from_grad_3d(sdf_box_grad_3d(point, vec3f(2.0, 1.0, 0.015)), vec3f(0.0));
//! }
//!
//! // Move a pebble through the air, as if nothing were in the way.
//! fn fly(pebble: ParticleState_3d, time: f32) -> ParticleState_3d {
//!     return particle_step_3d(pebble, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.1, time);
//! }
//!
//! // Move a pebble with a radius of 1 cm, however fast it flies.
//! fn throw_pebble(start: ParticleState_3d, dt: f32) -> ParticleState_3d {
//!     let stone = ContactMaterial(0.4, 0.5, 0.3, 0.01);
//!     var pebble = start;
//!     var time = dt;
//!
//!     // Follow the path. At each hit, bounce and carry on for the time that is left.
//!     var sweep = sweep_begin_3d(pebble.position, fly(pebble, time).position - pebble.position, 0.01, 0.01);
//!     for (var i = 0u; i < 24u && !sweep_done_3d(sweep); i++) {
//!         let surface = fence(sweep_point_3d(sweep));
//!         sweep = sweep_step_3d(sweep, surface);
//!         if sweep.hit {
//!             pebble.velocity = fly(pebble, sweep.t * time).velocity;
//!             pebble.position = sweep_point_3d(sweep);
//!             pebble = contact_resolve_3d(pebble, 0.01, surface, stone);
//!             time *= 1.0 - sweep.t;
//!             sweep = sweep_begin_3d(pebble.position, time * pebble.velocity, 0.01, 0.01);
//!         }
//!     }
//!
//!     // Finish the last path. Resolve a light touch at its end, which the sweep doesn't report.
//!     pebble.velocity = fly(pebble, time).velocity;
//!     pebble.position = sweep_point_3d(sweep);
//!     return contact_resolve_3d(pebble, 0.01, fence(pebble.position), stone);
//! }
//! ```
//!
//! Resolve each hit with the velocity the particle has when it gets there, as above. The velocity
//! at the end of the step already includes more gravity and makes bounces too high. A particle
//! with a restitution of exactly 1 can still bounce slightly higher over time.
//!
//! To react to the hit in another way, for example to make a spark vanish, use `sweep.hit` and
//! stop there.
//!
//! ### Choose the margin and the number of samples
//!
//! `margin` is how far the particle may sink into a surface before the sweep notices. Take the
//! particle's radius plus half the thickness of the thinnest object, and use at most half of
//! that. With a larger margin a particle can end up on the wrong side or skip the object.
//!
//! Each path needs at most `length(motion) / margin + 2` samples, and far fewer across open
//! space. A new path starts after each hit. If the loop runs out, the particle stops early at a
//! safe place and loses the rest of that step's motion. This mostly affects fast particles that
//! skim along a surface, which move by only one `margin` per sample.
//!
//! You can skip the sweep if the motion is shorter than the radius plus half the thickness. Flat
//! ground doesn't need one either, because nothing can come out on its other side.
//!
//! ### Moving objects
//!
//! Follow the particle as seen from the object. For an object that moves without turning:
//!
//! 1. For each path, subtract how far the object moves in the remaining time from `motion`.
//! 2. Sample the object where it was at the start of the step, but give its velocity.
//! 3. Add the object's whole movement to the final `sweep_point_3d`.
//! 4. Resolve the last contact with the object where it is at the end of the step.
//!
//! Use shorter steps for objects that turn far in one step, and where objects that move
//! differently are close together.
//!
//! ### Other ways to find the hit
//!
//! A sweep needs a signed distance and takes several samples. Other tests can take its place in
//! the same loop. Move the particle to the hit and pass
//! `SurfaceSample_3d(radius, normal, velocity)` to the contact function.
//!
//! - **Shorter steps** also handle curved paths and objects that turn quickly. Prefer them if
//!   two or three are enough.
//! - **`nibe_gpu::geom::box::box_sweep_3d`** finds the hit between two boxes whose sides follow
//!   the axes with a single test. Stop a little short of the surface, as its documentation
//!   explains, or rounding can let the box through.
//! - **A ray test**, such as `nibe_gpu::geom::triangle::triangle_segment_intersection`, suits
//!   particles much smaller than anything they hit. Stop a little short here too.

import gale_physics::collision::surface::{SurfaceSample_2d, SurfaceSample_3d};

/// A search for the first surface in the way of a moving disc. Create it with
/// `sweep_begin_2d`.
public struct Sweep_2d {
    /// Centre of the disc at the start of the path.
    start: vec2f,
    /// Movement of the disc along the whole path.
    motion: vec2f,
    /// Radius of the disc.
    radius: f32,
    /// How far the disc may sink into a surface before the sweep stops it.
    margin: f32,
    /// Fraction of the motion known to be free, from 0 to 1. It is 1 if nothing is in the way.
    t: f32,
    /// Whether a surface stops the disc at `t`.
    hit: bool,
}

/// A search for the first surface in the way of a moving sphere. Create it with
/// `sweep_begin_3d`.
public struct Sweep_3d {
    /// Centre of the sphere at the start of the path.
    start: vec3f,
    /// Movement of the sphere along the whole path.
    motion: vec3f,
    /// Radius of the sphere.
    radius: f32,
    /// How far the sphere may sink into a surface before the sweep stops it.
    margin: f32,
    /// Fraction of the motion known to be free, from 0 to 1. It is 1 if nothing is in the way.
    t: f32,
    /// Whether a surface stops the sphere at `t`.
    hit: bool,
}

/// Returns a sweep for a disc of the given `radius` that moves from `start` by `motion` in a
/// straight line. Use the same length unit throughout.
///
/// `radius` must be nonnegative. `margin` must be positive and at least a millionth of the
/// length of `motion`. The module introduction explains how to choose it. With zero `motion`
/// the sweep is already done.
@must_use
public fn sweep_begin_2d(start: vec2f, motion: vec2f, radius: f32, margin: f32) -> Sweep_2d {
    let t = select(0.0, 1.0, all(motion == vec2f(0.0)));
    return Sweep_2d(start, motion, radius, margin, t, false);
}

/// Returns a sweep for a sphere of the given `radius` that moves from `start` by `motion` in a
/// straight line. Use the same length unit throughout.
///
/// `radius` must be nonnegative. `margin` must be positive and at least a millionth of the
/// length of `motion`. The module introduction explains how to choose it. With zero `motion`
/// the sweep is already done.
@must_use
public fn sweep_begin_3d(start: vec3f, motion: vec3f, radius: f32, margin: f32) -> Sweep_3d {
    let t = select(0.0, 1.0, all(motion == vec3f(0.0)));
    return Sweep_3d(start, motion, radius, margin, t, false);
}

/// Returns `true` when the sweep has hit a surface or reached the end of the motion.
@must_use
public fn sweep_done_2d(sweep: Sweep_2d) -> bool {
    return sweep.hit || sweep.t >= 1.0;
}

/// Returns `true` when the sweep has hit a surface or reached the end of the motion.
@must_use
public fn sweep_done_3d(sweep: Sweep_3d) -> bool {
    return sweep.hit || sweep.t >= 1.0;
}

/// Returns the centre of the disc at `sweep.t`. Sample the surface here before each
/// `sweep_step_2d`. After the last one, this is the furthest point the disc can safely reach.
@must_use
public fn sweep_point_2d(sweep: Sweep_2d) -> vec2f {
    return sweep.start + sweep.t * sweep.motion;
}

/// Returns the centre of the sphere at `sweep.t`. Sample the surface here before each
/// `sweep_step_3d`. After the last one, this is the furthest point the sphere can safely reach.
@must_use
public fn sweep_point_3d(sweep: Sweep_3d) -> vec3f {
    return sweep.start + sweep.t * sweep.motion;
}

/// Returns the sweep after one sample. Call it until `sweep_done_2d` returns `true` or you reach
/// your own limit on samples.
///
/// Sample `surface` at `sweep_point_2d`. Its distance must never be greater than the true
/// distance to the nearest surface, or the sweep can step over an object. The sweep ignores
/// `surface.velocity`. See the module introduction for moving objects.
///
/// - A surface that is not touching the disc never stops it. The sweep moves on by the gap
///   plus `margin`.
/// - A touching surface stops the disc if the rest of the motion would take it more than
///   `margin` deep, as if the surface were flat. A disc that rests, slides or moves away
///   carries on. So does one that touches a surface with a zero normal.
///
/// A disc that starts no more than `margin` deep sinks no deeper than that into a box, capsule
/// or other shape without dents. Where two such shapes meet, it can sink twice as deep. It can
/// cut across a corner by less than this without a hit. Details thinner than `margin` may be
/// missed.
@must_use
public fn sweep_step_2d(sweep: Sweep_2d, surface: SurfaceSample_2d) -> Sweep_2d {
    var next = sweep;
    if sweep_done_2d(sweep) {
        return next;
    }

    // Stop if the rest of the motion presses too far into a touching surface.
    let overlap = sweep.radius - surface.distance;
    let sinking = -dot(sweep.motion, surface.normal) * (1.0 - sweep.t);
    if overlap >= 0.0 && sinking > 0.0 && overlap + sinking > sweep.margin {
        next.hit = true;
        return next;
    }

    // No surface is closer than the gap, so this far is free.
    let free = max(-overlap, 0.0) + sweep.margin;
    next.t = min(sweep.t + free / length(sweep.motion), 1.0);
    return next;
}

/// Returns the sweep after one sample. Call it until `sweep_done_3d` returns `true` or you reach
/// your own limit on samples.
///
/// Sample `surface` at `sweep_point_3d`. Its distance must never be greater than the true
/// distance to the nearest surface, or the sweep can step over an object. The sweep ignores
/// `surface.velocity`. See the module introduction for moving objects.
///
/// - A surface that is not touching the sphere never stops it. The sweep moves on by the gap
///   plus `margin`.
/// - A touching surface stops the sphere if the rest of the motion would take it more than
///   `margin` deep, as if the surface were flat. A sphere that rests, slides or moves away
///   carries on. So does one that touches a surface with a zero normal.
///
/// A sphere that starts no more than `margin` deep sinks no deeper than that into a box, capsule
/// or other shape without dents. Where two such shapes meet, it can sink twice as deep. It can
/// cut across a corner by less than this without a hit. Details thinner than `margin` may be
/// missed.
@must_use
public fn sweep_step_3d(sweep: Sweep_3d, surface: SurfaceSample_3d) -> Sweep_3d {
    var next = sweep;
    if sweep_done_3d(sweep) {
        return next;
    }

    // Stop if the rest of the motion presses too far into a touching surface.
    let overlap = sweep.radius - surface.distance;
    let sinking = -dot(sweep.motion, surface.normal) * (1.0 - sweep.t);
    if overlap >= 0.0 && sinking > 0.0 && overlap + sinking > sweep.margin {
        next.hit = true;
        return next;
    }

    // No surface is closer than the gap, so this far is free.
    let free = max(-overlap, 0.0) + sweep.margin;
    next.t = min(sweep.t + free / length(sweep.motion), 1.0);
    return next;
}
