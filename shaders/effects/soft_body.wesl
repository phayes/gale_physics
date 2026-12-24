//! Simulate a soft object, such as a jelly or a cushion, with one workgroup per object.
//!
//! Each invocation moves its own points. Together they find where the object is and which way it
//! faces, then each pulls its points back into shape. `gale_physics::constraints::shape_match`
//! explains the method and its settings. For objects of about eight points, use that module
//! alone and let each invocation handle a whole object.
//!
//! ```wesl
//! import gale_physics::collision::contact::contact_project_3d;
//! import gale_physics::collision::surface::SurfaceSample_3d;
//! import gale_physics::constraints::shape_match::{
//!     ShapeSums_3d, shape_match_add_3d, shape_match_pull_3d, shape_match_rigid_3d
//! };
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//! import gale_physics::effects::soft_body::soft_body_total;
//! import workgroup::context::WorkgroupContext;
//!
//! // Drop a jelly on ground at y = 0. Each invocation moves one point of 10 g and radius 2 cm.
//! fn step_jelly(point: ParticleState_3d, rest: vec3f, dt: f32, ctx: WorkgroupContext) -> ParticleState_3d {
//!     let falling = particle_step_3d(point, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.2, dt);
//!     let moved = point.position + falling.velocity * dt;
//!
//!     // Find the pose of the whole object.
//!     let part = shape_match_add_3d(ShapeSums_3d(), moved, rest, 0.01);
//!     let pose = shape_match_rigid_3d(soft_body_total(part, ctx));
//!
//!     // Pull this point into shape, then keep it above the ground.
//!     let pulled = shape_match_pull_3d(moved, pose, rest, 0.02, dt);
//!     let ground = SurfaceSample_3d(pulled.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
//!     return contact_project_3d(pulled, point.position, 0.02, ground, 0.6, 0.02, dt);
//! }
//! ```
//!
//! ### More or fewer points than invocations
//!
//! - **More:** let each invocation add several points to its part before the call.
//! - **Fewer:** pass `ShapeSums_3d()` from invocations without a point. They must still call.
//! - **Too many for one workgroup:** have each workgroup write its total to a buffer. Combine
//!   the totals with `shape_match_merge_3d` in a second dispatch and pull the points in a third.
//!
//! ### Several groups in one object
//!
//! Call `soft_body_total` once per group, always in the same order in every invocation. Pass
//! `ShapeSums_3d()` for groups that your points don't belong to.
//!
//! These functions need the WGSL language feature `unrestricted_pointer_parameters`.

import gale_physics::constraints::shape_match::ShapeSums_3d;
import nibe_gpu::collectives::reduce::reduce_sum_vec4f;
import workgroup::context::WorkgroupContext;

/// Adds up the parts of a group from all invocations and returns the total to each of them.
///
/// Every invocation of the workgroup must call this in the same order, outside any condition
/// that differs between them. Pass `ShapeSums_3d()` from an invocation that has no points. The
/// result is the same everywhere, so it can also decide which other shared functions to call.
///
/// This borrows 4 words of `workgroup::scratch` per invocation. If they don't fit,
/// `workgroup::scratch::scratch_max_missing` is nonzero and the result is unusable.
@must_use
public fn soft_body_total(part: ShapeSums_3d, ctx: WorkgroupContext) -> ShapeSums_3d {
    // Pack the 16 numbers into four sums, with one part of the rest position in each of the
    // last three.
    let position = reduce_sum_vec4f(vec4f(part.position, part.mass), ctx);
    let x = reduce_sum_vec4f(vec4f(part.spread[0], part.rest.x), ctx);
    let y = reduce_sum_vec4f(vec4f(part.spread[1], part.rest.y), ctx);
    let z = reduce_sum_vec4f(vec4f(part.spread[2], part.rest.z), ctx);
    return ShapeSums_3d(position.xyz, position.w, vec3f(x.w, y.w, z.w), mat3x3f(x.xyz, y.xyz, z.xyz));
}
