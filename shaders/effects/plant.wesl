//! Sway bushes, ferns, flowers and distant trees, with one spring for each stem.
//!
//! Each joint lets one stem turn at its base. A stem can be a trunk, branch, frond or
//! flower stalk. It stays straight or keeps the shape of its mesh as it turns. A
//! spring pulls it back towards its rest direction, and damping slows the sway.
//!
//! Turning a stem carries everything growing from it. Touching a twig turns that twig
//! without pulling on the branch that supports it.
//!
//! Store a `SpringState_vec3f` for each joint (32 bytes) and initialise it to zero.
//! Its `position` describes the bend from rest. The vector points along the rotation
//! axis and its length gives the angle in radians. Its `velocity` measures how fast
//! that vector changes in radians per second.
//!
//! A stem cannot twist about its own length. If you edit the state, keep both vectors
//! perpendicular to the stem's rest direction. The functions here maintain that
//! relationship.
//!
//! ```wesl
//! import gale_physics::collision::surface::surface_from_grad_3d;
//! import gale_physics::dynamics::spring::SpringParams;
//! import gale_physics::effects::plant::{PlantContactLimits, PlantStem, plant_contact, plant_step};
//! import nibe_gpu::animation::spring::SpringState_vec3f;
//! import nibe_gpu::sdf::gradient::sdf_sphere_grad;
//! import nibe_gpu::transforms::affine::{Similarity, similarity_compose, similarity_point};
//! import nibe_gpu::transforms::quaternion::quat_from_rotation_vector;
//!
//! // Apply wind with a drag rate of 2 per second, then test the tip against a stationary
//! // ball of radius 0.3. `parent` is the pose of the joint that carries this stem, and
//! // `base` is where the stem starts, relative to that joint at rest.
//! fn sway(stem: PlantStem, base: vec3f, state: SpringState_vec3f, parent: Similarity, wind: vec3f, ball: vec3f, dt: f32) -> SpringState_vec3f {
//!     let moved = plant_step(stem, state, parent.rotation, 2.0 * wind, SpringParams(8.0, 0.2), dt);
//!     let pose = similarity_compose(parent, Similarity(quat_from_rotation_vector(moved.position), base, 1.0));
//!     let tip = similarity_point(pose, stem.direction * stem.length);
//!     let surface = surface_from_grad_3d(sdf_sphere_grad(tip - ball, 0.3), vec3f(0.0));
//!     return plant_contact(stem, moved, parent.rotation, 1.0, 0.01, surface, PlantContactLimits(0.2, 10.0));
//! }
//! ```
//!
//! ### Pose the plant
//!
//! A joint's pose says where it is in the scene and how it is turned. Start from the pose of
//! the whole plant and combine it with each joint's own turn, parents before children, as in
//! the example. To find one joint's pose without the others, walk from it up to the root and
//! combine the turns on the way.
//!
//! To draw a vertex that belongs to a joint, pass its rest position relative to the joint to
//! `similarity_point`. This assumes that joints are not rotated at rest. If a vertex belongs
//! partly to the joint's parent, do the same for the parent and mix the two results.
//!
//! ### Choose the spring
//!
//! Give each stem its own spring. Use a high `omega` for a thick trunk that barely
//! moves. For trembling twigs, lower `omega` and use little damping. A steady
//! sideways acceleration `a` turns a stem of length `l` by about
//! `a / (l * omega * omega)` radians.
//!
//! ### Units
//!
//! Use one length unit throughout. Angles are in radians and time in seconds. The limits in
//! `gale_physics::dynamics::spring` apply.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::spring::{SpringParams, anchored_spring_step_vec3f};
import nibe_gpu::animation::spring::SpringState_vec3f;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::transforms::quaternion::{
    quat_conjugate,
    quat_from_rotation_vector,
    quat_from_to,
    quat_rotate,
    quat_to_rotation_vector
};

// Ignore pushes when the sine of the angle between the stem and the normal falls
// below this threshold. Turning the stem then barely moves the point along the
// normal.
const min_leverage = 0.0015;

// Treat the stem as aligned with the normal when the cosine of their angle is this
// close to 1. The corresponding sine is about 0.0014. Keep that below `min_leverage`
// so a stem starting this close ignores contact even if it overlaps the surface.
const furthest_tolerance = 1e-6;

/// The rest direction, length and bend limit of a stem.
public struct PlantStem {
    /// Unit vector from the base to the tip at rest, relative to the joint that carries the
    /// stem.
    direction: vec3f,
    /// Distance from the base to the tip. Must be positive, so skip joints without a stem.
    length: f32,
    /// Largest angle between the stem and its rest direction, in radians. Must be positive
    /// and at most 1.5, just under a right angle. Try 1.2 for a soft stalk and less for
    /// wood.
    max_angle: f32,
}

/// Limits on how much one contact can change the bend and its velocity. A small
/// overlap near the base can require a large turn. Use these limits to soften it.
/// Changes from multiple calls in one frame add up.
public struct PlantContactLimits {
    /// Maximum turn in radians. Must be from 0 to 1.5. Try 0.2.
    angle: f32,
    /// Maximum change of `velocity`, in radians per second. Must be nonnegative. Reaching
    /// `max_angle` can remove more velocity than this.
    velocity: f32,
}

/// Returns the state with its angle capped at `stem.max_angle`. At or beyond the cap, the
/// stem also loses the part of its velocity that would bend it further. Below the cap the
/// state stays unchanged.
///
/// Call this after editing the state yourself. `plant_step` and `plant_contact` already
/// apply it.
@must_use
public fn plant_limit(stem: PlantStem, state: SpringState_vec3f) -> SpringState_vec3f {
    let angle = length(state.position);
    if angle < stem.max_angle {
        return state;
    }
    let outward = state.position / angle;
    let outward_speed = max(dot(state.velocity, outward), 0.0);
    return SpringState_vec3f(outward * stem.max_angle, state.velocity - outward * outward_speed);
}

/// Returns the stem's bend and its velocity after `dt` seconds.
///
/// - `parent_rotation` is the rotation of the joint that carries the stem, as a unit
///   quaternion. For a stem on the ground, pass the rotation of the whole plant.
/// - Pass `acceleration` in scene coordinates, in length units per second squared. It
///   acts as if all the mass were at the tip. For wind, multiply the local wind
///   velocity by a drag rate. Sample at each stem so they can sway independently.
///   Leave out gravity because the rest direction already accounts for it.
/// - `spring` pulls the stem back to rest. See the module introduction. Without
///   `max_angle`, the spring and the push must turn the stem by at most 2^60 radians.
/// - `dt` must be nonnegative. Zero applies only `plant_limit` to `state`.
///
/// Only acceleration perpendicular to the rest direction affects the bend, even when
/// the stem leans far over. This keeps motion stable for any wind and step length.
/// Very strong wind bends the stem to its limit instead of aligning it with the wind.
@must_use
public fn plant_step(
    stem: PlantStem,
    state: SpringState_vec3f,
    parent_rotation: vec4f,
    acceleration: vec3f,
    spring: SpringParams,
    dt: f32,
) -> SpringState_vec3f {
    // The cross product gives the axis that turns the stem towards the push.
    let push = quat_rotate(quat_conjugate(parent_rotation), acceleration);
    let angular = cross(stem.direction, push) / stem.length;
    return plant_limit(stem, anchored_spring_step_vec3f(state, angular, spring, dt));
}

/// Returns the state after testing one point of the stem for contact. Start with an angle
/// within `stem.max_angle`.
///
/// - `parent_rotation` is the same as for `plant_step`.
/// - `t` selects a point from 0 at the base to 1 at the tip. Avoid points extremely
///   close to the base. For any nonzero `t`, the surface speed divided by the point's
///   distance from the base must be at most 2^40 per second.
/// - `radius` is half the thickness of the stem there, a nonnegative length.
/// - `surface` is the surface sampled at that point, in scene coordinates.
/// - `limits` caps the response.
///
/// There is no contact if `surface.distance` exceeds `radius`. Otherwise the stem
/// turns to clear the overlap along the normal, as far as the limits allow. If the
/// point moves into the surface, the response matches the surface velocity along the
/// normal subject to those limits. It ignores motion of the stem's base and applies
/// neither bounce nor friction.
///
/// The angle is accurate to about 0.002 radians.
///
/// A zero normal has no effect, and neither has contact at the base. A push along the stem,
/// within about 0.1 degrees, cannot turn it either. A foot pressing straight down can
/// therefore pass through a perfectly upright stem. Give it a small steady sideways
/// acceleration in `plant_step` to prevent this.
///
/// Every call applies `plant_limit`, even without contact. At its largest angle the stem may
/// still overlap the surface, and the point can keep moving into it when the push is almost
/// straight outward.
@must_use
public fn plant_contact(
    stem: PlantStem,
    state: SpringState_vec3f,
    parent_rotation: vec4f,
    t: f32,
    radius: f32,
    surface: SurfaceSample_3d,
    limits: PlantContactLimits,
) -> SpringState_vec3f {
    let depth = radius - surface.distance;
    let reach = t * stem.length;
    if depth < 0.0 || reach <= 0.0 {
        return plant_limit(stem, state);
    }

    // Use the parent's coordinates so the rest direction stays fixed. Normalize both
    // directions to undo rounding from combined rotations. Split the normal into
    // components along the stem and along `side`, the direction the stem can turn.
    let normal = normalize_or_zero_vec3f(quat_rotate(quat_conjugate(parent_rotation), surface.normal));
    let current = normalize(quat_rotate(quat_from_rotation_vector(state.position), stem.direction));
    let axis = cross(current, normal);
    let old_sine = length(axis);
    if old_sine < min_leverage {
        return plant_limit(stem, state);
    }
    let side = cross(axis, current) / old_sine;
    let old_cosine = dot(current, normal);

    // The point's height along the normal is `reach` times the cosine of the angle between
    // stem and normal. Raise it by the depth. At a cosine of 1 it can go no further.
    var bend = state.position;
    var at_furthest = false;
    if depth > 0.0 {
        var most = 1.0 - old_cosine;
        if old_cosine > 0.0 {
            most = old_sine * old_sine / (1.0 + old_cosine);
        }
        at_furthest = depth / reach >= most - furthest_tolerance;
        let rise = min(depth / reach, most);
        let square_drop = rise * (2.0 * old_cosine + rise);
        let sine = sqrt(max(old_sine * old_sine - square_drop, 0.0));

        // Compute the difference between the old and new angles from the rise to
        // preserve precision for small turns.
        var turn_cosine = old_cosine * (old_cosine + rise) + old_sine * sine;
        var turn_sine = old_sine * rise + old_cosine * square_drop / (old_sine + sine);
        if turn_cosine <= 0.0 || turn_sine > sin(limits.angle) {
            turn_cosine = cos(limits.angle);
            turn_sine = sin(limits.angle);
            at_furthest = false;
        }
        let turned = normalize(current * turn_cosine + side * turn_sine);
        bend = quat_to_rotation_vector(quat_from_to(stem.direction, turned));
    }
    let moved = plant_limit(stem, SpringState_vec3f(bend, state.velocity));

    // A stem that points along the normal cannot move the point any further along it.
    // Rounding could suggest otherwise and cause a large kick.
    let angle = length(bend);
    let at_limit = angle >= stem.max_angle;
    let leverage = contact_leverage(stem, moved.position, normal);
    let slope = length(leverage);
    let aligned = at_furthest && !at_limit;
    if aligned || slope < min_leverage {
        return moved;
    }

    // Find the smallest velocity change that stops the point moving into the surface.
    let approach_speed = max(dot(surface.normal, surface.velocity) - reach * dot(leverage, moved.velocity), 0.0);
    var change = leverage * (approach_speed / (reach * slope * slope));

    // At the bend limit, cancel motion back towards rest only as far as needed. Use
    // sideways motion for any remaining correction so the stem cannot bend further.
    if at_limit {
        let outward = bend / angle;
        let outward_speed = dot(moved.velocity, outward);
        if outward_speed + dot(change, outward) > 0.0 {
            let outward_change = max(-outward_speed, 0.0);
            let outward_leverage = dot(leverage, outward);
            let remaining_speed = max(approach_speed - reach * outward_leverage * outward_change, 0.0);
            change = outward * outward_change;

            let sideways = leverage - outward * outward_leverage;
            let sideways_slope = length(sideways);
            if sideways_slope >= min_leverage {
                change += sideways * (remaining_speed / (reach * sideways_slope * sideways_slope));
            }
        }
    }

    // Cap the change.
    let change_size = length(change);
    if change_size > limits.velocity {
        change *= limits.velocity / change_size;
    }

    // Apply the limit again to the original bend. The capped one can round just inside the
    // limit and let outward velocity survive.
    return plant_limit(stem, SpringState_vec3f(bend, moved.velocity + change));
}

// Returns the change in the stem direction along `normal` per unit change in each
// bend component.
fn contact_leverage(stem: PlantStem, bend: vec3f, normal: vec3f) -> vec3f {
    // For rest direction `d`, angle `a` and unit axis `u`, the stem points along
    // `cos(a) d + sin(a) cross(u, d)`. Differentiate its projection onto the normal
    // with respect to `a * u`.
    let across = cross(stem.direction, normal);
    let along = dot(stem.direction, normal);
    let angle = length(bend);
    if angle < 1e-4 {
        return across - bend * along;
    }
    let axis = bend / angle;

    // Get the sine and cosine from the half angle in the quaternion, which is more accurate
    // for small angles than `sin` and `cos` have to be.
    let half_turn = quat_from_rotation_vector(bend);
    let half_sine = length(half_turn.xyz);
    let sine = 2.0 * half_sine * half_turn.w;
    let cosine = 1.0 - 2.0 * half_sine * half_sine;
    let ratio = sine / angle;
    return across * ratio + axis * ((cosine - ratio) * dot(axis, across) - sine * along);
}
