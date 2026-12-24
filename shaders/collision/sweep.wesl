//! Stop fast particles from passing through thin objects.
//!
//! The contact functions only look at where a particle ends its step. A sweep follows the
//! straight path of the whole step and finds the first surface in the way. Use the usual
//! contact function at the end.
//!
//! ```wesl
//! import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
//! import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d};
//! import gale_physics::collision::sweep::{
//!     sweep_begin_3d, sweep_done_3d, sweep_point_3d, sweep_slide_3d, sweep_step_3d
//! };
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//! import nibe_gpu::sdf::gradient::sdf_box_grad_3d;
//!
//! // A fence 3 cm thick.
//! fn fence(point: vec3f) -> SurfaceSample_3d {
//!     return surface_from_grad_3d(sdf_box_grad_3d(point, vec3f(2.0, 1.0, 0.015)), vec3f(0.0));
//! }
//!
//! // Move a pebble with a radius of 1 cm, however fast it flies.
//! fn throw_pebble(pebble: ParticleState_3d, dt: f32) -> ParticleState_3d {
//!     var moved = particle_step_3d(pebble, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.1, dt);
//!
//!     // Look for the fence along the way. After a hit, slide along it for the rest of the step.
//!     var sweep = sweep_begin_3d(pebble.position, moved.position - pebble.position, 0.01, 0.01);
//!     for (var i = 0u; i < 24u && !sweep_done_3d(sweep); i++) {
//!         let surface = fence(sweep_point_3d(sweep));
//!         sweep = sweep_step_3d(sweep, surface);
//!         if sweep.hit {
//!             sweep = sweep_slide_3d(sweep, surface);
//!         }
//!     }
//!     moved.position = sweep_point_3d(sweep);
//!     return contact_resolve_3d(moved, 0.01, fence(moved.position), ContactMaterial(0.4, 0.5, 0.3, 0.01));
//! }
//! ```
//!
//! To stop at the hit instead, for example to make a spark vanish, leave out `sweep_slide_3d`.
//! Then `sweep.t` tells how much of the step was completed.
//!
//! ### Choose the margin and the number of samples
//!
//! `margin` is how far the particle may sink into a surface before the sweep notices. Take the
//! particle's radius plus half the thickness of the thinnest object, and use at most half of
//! that. With a larger margin a particle can end up on the wrong side or skip the object.
//!
//! A path needs at most `length(motion) / margin + 2` samples, and far fewer across open space.
//! If the loop runs out, the particle stops early at a safe place and loses the rest of that
//! step's motion. This mostly affects fast particles that skim along a surface, which move by
//! only one `margin` per sample.
//!
//! You can skip the sweep if the motion is shorter than the radius plus half the thickness. Flat
//! ground doesn't need one either, because nothing can come out on its other side.
//!
//! ### Moving objects
//!
//! Follow the particle as seen from the object. For an object that moves without turning:
//!
//! 1. Subtract the object's movement during the step from `motion`.
//! 2. Sample the object where it was at the start of the step.
//! 3. Add the object's whole movement to the final `sweep_point_3d`.
//! 4. Resolve the contact with the object where it is at the end of the step.
//!
//! For an object that turns, convert the start and end of the particle's path to the object's
//! own axes at those two times. Convert the final point back with the axes at the end. Use
//! shorter steps if it turns far in one step, or if objects that move differently are close
//! together.
//!
//! ### Other ways to find the hit
//!
//! A sweep needs a signed distance and takes several samples. Other tests can take its place.
//! Move the particle to the hit and pass `SurfaceSample_3d(radius, normal, velocity)` to the
//! contact function.
//!
//! - **Shorter steps** also handle curved paths and objects that turn quickly. Prefer them if
//!   two or three are enough.
//! - **`nibe_gpu::geom::box::box_sweep_3d`** finds the hit between two boxes whose sides follow
//!   the axes, without a loop. Its documentation explains how to stop a little short of the
//!   surface and sweep again along it. Do both. Otherwise boxes slip through or stick when they
//!   rest on something.
//! - **A ray test**, such as `nibe_gpu::geom::triangle::triangle_segment_intersection`, suits
//!   particles much smaller than anything they hit. Stop a little short here too.

import gale_physics::collision::surface::{SurfaceSample_2d, SurfaceSample_3d};

/// A search for the first surface in the way of a moving disc. Create it with
/// `sweep_begin_2d`.
public struct Sweep_2d {
    /// Centre of the disc at the start of the step.
    start: vec2f,
    /// Movement of the disc over the whole step.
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
    /// Centre of the sphere at the start of the step.
    start: vec3f,
    /// Movement of the sphere over the whole step.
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

/// Returns a new sweep that starts at the hit and follows the surface for the rest of the
/// motion. Call it after `sweep_step_2d` sets `hit`, with the same `surface`.
///
/// Motion along the surface is kept. Motion into it is replaced by a small push that leaves the
/// disc half a `margin` deep if it has room to get there, so the contact at the end of the step
/// still finds the surface. A disc deeper than one `margin` comes out by half a `margin` per
/// call. Friction is left to the contact function.
///
/// `t` starts again from 0 and now measures the remaining motion. With a zero normal the rest
/// of the motion doesn't change.
@must_use
public fn sweep_slide_2d(sweep: Sweep_2d, surface: SurfaceSample_2d) -> Sweep_2d {
    let rest = (1.0 - sweep.t) * sweep.motion;
    let sinking = -dot(rest, surface.normal);
    let overlap = sweep.radius - surface.distance;

    // Aim for half a margin, but never push out further than that in one go.
    let wanted = max(0.5 * sweep.margin - overlap, -0.5 * sweep.margin);
    let removed = max(sinking - wanted, 0.0);
    return sweep_begin_2d(sweep_point_2d(sweep), rest + removed * surface.normal, sweep.radius, sweep.margin);
}

/// Returns a new sweep that starts at the hit and follows the surface for the rest of the
/// motion. Call it after `sweep_step_3d` sets `hit`, with the same `surface`.
///
/// Motion along the surface is kept. Motion into it is replaced by a small push that leaves the
/// sphere half a `margin` deep if it has room to get there, so the contact at the end of the
/// step still finds the surface. A sphere deeper than one `margin` comes out by half a `margin`
/// per call. Friction is left to the contact function.
///
/// `t` starts again from 0 and now measures the remaining motion. With a zero normal the rest
/// of the motion doesn't change.
@must_use
public fn sweep_slide_3d(sweep: Sweep_3d, surface: SurfaceSample_3d) -> Sweep_3d {
    let rest = (1.0 - sweep.t) * sweep.motion;
    let sinking = -dot(rest, surface.normal);
    let overlap = sweep.radius - surface.distance;

    // Aim for half a margin, but never push out further than that in one go.
    let wanted = max(0.5 * sweep.margin - overlap, -0.5 * sweep.margin);
    let removed = max(sinking - wanted, 0.0);
    return sweep_begin_3d(sweep_point_3d(sweep), rest + removed * surface.normal, sweep.radius, sweep.margin);
}
