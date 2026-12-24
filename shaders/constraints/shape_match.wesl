//! Pull a loose group of points back into its original shape, wherever it has moved or turned.
//!
//! Use this for soft objects such as jelly, cushions, fruit and rubber toys. The points need no
//! links between them. Each step finds the position and rotation of the original shape that fits
//! the points best, then pulls every point towards its place in it. The object can be squashed
//! flat or turned inside out and still recover.
//!
//! ```wesl
//! import gale_physics::constraints::shape_match::{
//!     ShapeSums_3d, shape_match_add_3d, shape_match_pull_3d, shape_match_rigid_3d
//! };
//!
//! // Pull the eight corners of a jelly cube, 10 g each, back into shape after they have moved.
//! fn restore(moved: array<vec3f, 8>, rest: array<vec3f, 8>, dt: f32) -> array<vec3f, 8> {
//!     var points = moved;
//!     var corners = rest;
//!     var sums = ShapeSums_3d();
//!     for (var i = 0u; i < 8u; i++) {
//!         sums = shape_match_add_3d(sums, points[i], corners[i], 0.01);
//!     }
//!
//!     let pose = shape_match_rigid_3d(sums);
//!     for (var i = 0u; i < 8u; i++) {
//!         points[i] = shape_match_pull_3d(points[i], pose, corners[i], 0.02, dt);
//!     }
//!     return points;
//! }
//! ```
//!
//! See `gale_physics::solvers::xpbd` for where this fits in a time step. Collide each point with
//! `gale_physics::collision::contact::contact_project_3d` after the pull.
//!
//! ### Choose each part
//!
//! The work has four parts, and you can replace any of them.
//!
//! 1. **Add up the points.** Use `shape_match_add_3d` in one invocation. To share a large object
//!    among many, combine their sums with `shape_match_merge_3d`, or use
//!    `gale_physics::effects::soft_body` within a workgroup.
//! 2. **Fit the shape.** `shape_match_rigid_3d` keeps the original shape and suits most objects.
//!    `shape_match_stretchy_3d` resists squashing, stretching and shearing less than bending and
//!    twisting, so the object wobbles more as a whole. You can also fill in a `ShapePose_3d`
//!    yourself, for example to hold an object in a character's hand.
//! 3. **Find each point's place** with `shape_match_goal_3d`.
//! 4. **Pull the points there.** `shape_match_pull_3d` acts like a spring. You can instead move
//!    the points towards their places in any way you like.
//!
//! ### Choose the softness
//!
//! An object with a flat base sinks into itself by
//! `gravity * (softness * softness + dt * dt) / share`, where `share` is the part of its mass in
//! the points that touch the ground. A cube of eight points with gravity of 9.8, a softness of
//! 0.02 s and 240 steps per second sinks by 0.8 cm. Objects with many points inside have a
//! smaller share and sink further, so they need a lower softness. You can also give the points
//! at the surface more of the mass.
//!
//! Round objects flatten two to three times as much as this rule gives. Soft objects can also
//! roll down slopes that friction would hold a firm object on.
//!
//! For squashing and stretching, `shape_match_stretchy_3d` acts like a softness that is
//! `1 / sqrt(1 - stretch)` times as large, so reduce the softness when you use it.
//!
//! Keep the step no longer than the softness. Longer steps make the object softer than you
//! asked for.
//!
//! ### Hold a point
//!
//! To pin a point, skip its pull and give it about 100 times the mass of all other points
//! together in `shape_match_add_3d`. With an ordinary mass, the rest of the object hangs far
//! below the pinned point. With much more, rounding errors can stop the object from swinging.
//!
//! ### Bend long objects
//!
//! One shape can stretch and squash, but it can't bend. For a worm or a long cushion, make
//! several overlapping groups of points. Fit each one separately. Move every point to the
//! average of the positions its groups pull it to. More overlap makes the object stiffer.
//!
//! When you add a point to a group, divide its mass by the number of groups it belongs to.
//! Otherwise the object can start to drift on its own.
//!
//! A group can be any selection of the object's points. To let an object break, leave the points
//! that have come loose out of the sums and fit them as a group of their own.
//!
//! ### Limits
//!
//! - A group needs at least three points that are not in a line. Otherwise its rotation is
//!   partly unknown and can change suddenly.
//! - A mirrored group is pulled back to the original, not to its mirror image.
//! - Measure rest positions from a point inside the object. Measure positions in the scene from
//!   a point no further away than about 1000 times the object's size. Rounding errors grow with
//!   both distances multiplied together, and can make an object turn or shake on its own.
//! - Objects that spin fast slow down, more so with longer steps. At 10 radians per second,
//!   about a quarter of the spin is lost each second with 240 steps per second, and half with 60.
//! - Keep the total mass times the square of the object's size between 2^-40 and 2^40, and all
//!   inputs below 2^40. In kilograms and metres, ordinary objects are well within this range.

import gale_physics::solvers::xpbd::xpbd_multiplier_change_vec3f;
import nibe_gpu::linalg::decomposition::polar_mat3x3f;
import nibe_gpu::linalg::matrix::{inverse_mat3x3f, outer_product_mat3x3f};

/// Totals over a group of points. Start with `ShapeSums_3d()` and add each point with
/// `shape_match_add_3d`. You can store it in a buffer to finish the sum in a later dispatch.
public struct ShapeSums_3d {
    /// Sum of each point's position times its mass.
    position: vec3f,
    /// Total mass.
    mass: f32,
    /// Sum of each point's rest position times its mass.
    rest: vec3f,
    /// Sum of the outer product of each position and rest position, times the mass.
    spread: mat3x3f,
}

/// Where the original shape lies in the scene. Pass it to `shape_match_goal_3d` to find the
/// place of any point.
public struct ShapePose_3d {
    /// Position in the scene of the shape's centre of mass.
    centre: vec3f,
    /// Centre of mass of the same points in the original shape.
    rest_centre: vec3f,
    /// Turns directions of the original shape into scene directions. It is a rotation from
    /// `shape_match_rigid_3d`. From `shape_match_stretchy_3d` it can also stretch.
    axes: mat3x3f,
}

/// Returns `sums` with one more point.
///
/// - `position` is the point's position now.
/// - `rest` is its position in the original shape, measured from a point inside the shape. Use
///   the same coordinate system for all points of the group.
/// - `mass` is its mass. Use a nonnegative value. Heavier points hold the shape in place more
///   strongly.
@must_use
public fn shape_match_add_3d(sums: ShapeSums_3d, position: vec3f, rest: vec3f, mass: f32) -> ShapeSums_3d {
    return ShapeSums_3d(
        sums.position + mass * position,
        sums.mass + mass,
        sums.rest + mass * rest,
        sums.spread + outer_product_mat3x3f(mass * position, rest),
    );
}

/// Returns the totals of two separate parts of one group. Every point must be in only one of
/// them.
@must_use
public fn shape_match_merge_3d(a: ShapeSums_3d, b: ShapeSums_3d) -> ShapeSums_3d {
    return ShapeSums_3d(a.position + b.position, a.mass + b.mass, a.rest + b.rest, a.spread + b.spread);
}

/// Returns the position and rotation of the original shape that best fit the group. This keeps
/// the total squared distance from the points to their places as small as possible, with heavier
/// points counting more.
///
/// Pulling all points towards their places by the same share adds no momentum or spin to the
/// group.
///
/// Without any mass, the result maps every rest position to itself. Don't pull points with it.
@must_use
public fn shape_match_rigid_3d(sums: ShapeSums_3d) -> ShapePose_3d {
    if sums.mass <= 0.0 {
        return unmoved();
    }
    return ShapePose_3d(
        sums.position / sums.mass,
        sums.rest / sums.mass,
        polar_mat3x3f(centred_spread(sums)).rotation,
    );
}

/// Returns a pose that keeps part of the group's current squash, stretch and shear.
///
/// - `rest_inverse` describes the original shape. Get it from `shape_match_rest_inverse_3d`.
/// - `stretch` is the share of the current deformation to keep, from 0 to 1. Zero gives the same
///   result as `shape_match_rigid_3d`. At 1 the object never recovers from being squashed or
///   stretched. Try 0.5 for jelly.
///
/// The volume can change. A squashed object does not bulge at the sides.
///
/// Pulls towards this pose add no momentum or spin, as with `shape_match_rigid_3d`.
@must_use
public fn shape_match_stretchy_3d(sums: ShapeSums_3d, rest_inverse: mat3x3f, stretch: f32) -> ShapePose_3d {
    var pose = shape_match_rigid_3d(sums);
    if sums.mass <= 0.0 {
        return pose;
    }

    // Blend the rotation with the linear transform that fits best.
    let fit = centred_spread(sums) * rest_inverse;
    pose.axes = (1.0 - stretch) * pose.axes + stretch * fit;
    return pose;
}

/// Returns the value that `shape_match_stretchy_3d` needs to know the original shape.
///
/// Add every point of the group to `rest_sums`, passing its rest position both as `position` and
/// as `rest`. The result changes only if the group, its masses or its rest positions change, so
/// you can calculate it once and store it.
///
/// The points must not all lie in one plane. For a flat object use `shape_match_rigid_3d`.
@must_use
public fn shape_match_rest_inverse_3d(rest_sums: ShapeSums_3d) -> mat3x3f {
    return inverse_mat3x3f(centred_spread(rest_sums));
}

/// Returns the place in the scene of the point that has the position `rest` in the original
/// shape. This also works for points that are not in the group, such as the vertices of a mesh.
@must_use
public fn shape_match_goal_3d(pose: ShapePose_3d, rest: vec3f) -> vec3f {
    return pose.centre + pose.axes * (rest - pose.rest_centre);
}

/// Returns `position` after a springy pull towards its place in the shape. Call it once per
/// point and step.
///
/// - `rest` is the point's position in the original shape.
/// - `softness` is a time in seconds and must be nonnegative. The shape wobbles once every
///   `2 * pi * softness` seconds. Zero moves the point all the way to its place. The module
///   introduction explains how to choose it.
/// - `dt` is the length of the step in seconds and must be positive.
///
/// The pull is the same share of the way for every point, whatever its mass.
///
/// Wobbles fade over time, to about a third every `2 * softness * softness / dt` seconds.
/// Shorter steps therefore make an object wobble for longer.
@must_use
public fn shape_match_pull_3d(
    position: vec3f,
    pose: ShapePose_3d,
    rest: vec3f,
    softness: f32,
    dt: f32,
) -> vec3f {
    let error = position - shape_match_goal_3d(pose, rest);
    return position + xpbd_multiplier_change_vec3f(error, 1.0, softness * softness, vec3f(0.0), dt);
}

// Returns the pose that maps every rest position to itself.
fn unmoved() -> ShapePose_3d {
    return ShapePose_3d(vec3f(0.0), vec3f(0.0), mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0));
}

// Returns the spread measured from the two centres of mass instead of from the origins.
fn centred_spread(sums: ShapeSums_3d) -> mat3x3f {
    return sums.spread - outer_product_mat3x3f(sums.position / sums.mass, sums.rest);
}
