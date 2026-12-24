//! Stop fast particles from passing through thin objects.
//!
//! The contact functions only look at where a particle ends its step. A sweep follows the
//! straight path of the whole step and stops at the first surface that blocks it. Use the
//! usual contact function there.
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
//! // Move a pebble 2 cm across, however fast it flies.
//! fn throw_pebble(pebble: ParticleState_3d, dt: f32) -> ParticleState_3d {
//!     const radius = 0.01;
//!     var moved = particle_step_3d(pebble, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.1, dt);
//!
//!     // Look for the fence along the way.
//!     var sweep = sweep_begin_3d(pebble.position, moved.position - pebble.position, radius, 0.5 * radius);
//!     for (var i = 0u; i < 24u && !sweep_done_3d(sweep); i++) {
//!         sweep = sweep_step_3d(sweep, fence(sweep_point_3d(sweep)));
//!     }
//!     if sweep.t < 1.0 {
//!         moved.position = sweep_point_3d(sweep);
//!     }
//!     return contact_resolve_3d(moved, radius, fence(moved.position), ContactMaterial(0.4, 0.5, 0.3, radius));
//! }
//! ```
//!
//! A particle that hits something waits there until the next step. If the loop runs out of
//! samples, the particle also stops early, at a place it can reach safely. It carries on in
//! the next step. In both cases it loses a little time but never goes through.
//!
//! ### Other ways to find the hit
//!
//! A sweep needs a signed distance and takes several samples. You can replace it with anything
//! that gives the fraction of the step completed at first contact and a normal. Move the
//! particle to that point and pass `SurfaceSample_3d(radius, normal, velocity)` to the contact
//! function.
//!
//! - **Shorter steps** also handle curved paths and objects that turn quickly. Prefer them if
//!   two or three are enough.
//! - **`nibe_gpu::geom::box::box_sweep_3d`** finds the exact hit between two boxes whose sides
//!   follow the axes, without a loop. Use it for walls, floors and crates. Discard its hits with
//!   a zero normal. Stop a little short of the surface, as its documentation shows. Otherwise
//!   rounding can make the boxes overlap, and the next step goes through.
//! - **A ray test** suits particles much smaller than anything they hit, such as sparks.
//!
//! You can mix them. Find a hit with each and keep the one with the smallest fraction.
//!
//! ### Choose the margin
//!
//! `margin` is how far the particle may sink into a surface before the sweep stops it. A larger
//! margin needs fewer samples.
//!
//! - Use up to half the radius. The particle's centre then stays outside the object, so the
//!   normal still points back the way it came.
//! - A sweep takes at most `length(motion) / margin + 1` samples, and far fewer across open
//!   space. Paths that run close along a surface take the most.
//!
//! ### Save samples
//!
//! - Skip the sweep if the motion is shorter than the particle's diameter plus the thickness of
//!   the thinnest object. The contact at the end of the step can't miss it.
//! - Leave the ground and other thick objects out of the sweep. Handle them only at the end of
//!   the step.
//!
//! ### Moving objects
//!
//! Follow the particle as seen from the object. If the object moves without turning, subtract
//! its movement during the step from `motion` and sample it where it was at the start of the
//! step. `sweep.t` is then also the fraction of the particle's own motion. For an object that
//! turns, convert the particle's start and end positions to the object's own axes at those two
//! times. Sweep between them. The path should turn by only a small angle.
//!
//! Sweep once for each object that moves differently and keep the smallest `t`.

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
/// If the sweep starts no more than `margin` deep, the disc never sinks deeper than twice
/// `margin` into convex objects, such as boxes and capsules. It can cut through a corner by
/// less than that without a hit. Dents and bumps smaller than `margin` can let it sink deeper.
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
/// If the sweep starts no more than `margin` deep, the sphere never sinks deeper than twice
/// `margin` into convex objects, such as boxes and capsules. It can cut through a corner by
/// less than that without a hit. Dents and bumps smaller than `margin` can let it sink deeper.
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
