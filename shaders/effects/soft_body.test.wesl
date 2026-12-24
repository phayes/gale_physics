// Fit a shape whose points are spread over the workgroup and check the pose against the motion
// that placed them.

import gale_physics::constraints::shape_match::{
    ShapeSums_3d,
    shape_match_add_3d,
    shape_match_goal_3d,
    shape_match_rigid_3d
};
import gale_physics::effects::soft_body::soft_body_total;
import nibe_gpu::math::float::comparison::{approx_eq_abs_f32, approx_eq_abs_vec3f};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;

// A spiral of points, so that no four neighbours lie in a plane.
fn spiral(point: u32) -> vec3f {
    let i = f32(point);
    return vec3f((1.0 + 0.01 * i) * cos(0.7 * i), 0.02 * i, sin(0.7 * i));
}

// A quarter turn takes x to y and y to -x, then the shape moves away.
fn placed(rest: vec3f) -> vec3f {
    return vec3f(-rest.y, rest.x, rest.z) + vec3f(3.0, -2.0, 1.0);
}

// Each invocation adds four points of mass 0.25, 0.5, 0.75 and 1, 2.5 in all. Every invocation
// must receive the full mass and a pose that puts any point in its place.
@expects(vec3(true))
fn test_soft_body_total(ctx: WorkgroupContext) -> vec3<bool> {
    var part = ShapeSums_3d();
    for (var i = 0u; i < 4u; i++) {
        let rest = spiral(4u * ctx.index + i);
        part = shape_match_add_3d(part, placed(rest), rest, 0.25 * f32(i + 1u));
    }
    let total = soft_body_total(part, ctx);
    let pose = shape_match_rigid_3d(total);
    let other = spiral((ctx.index * 7u + 5u) % (4u * WORKGROUP_SIZE));
    return vec3(
        approx_eq_abs_f32(total.mass, 2.5 * f32(WORKGROUP_SIZE), 1e-3),
        approx_eq_abs_vec3f(shape_match_goal_3d(pose, other), placed(other), 1e-3),
        scratch_max_missing(ctx) == 0u,
    );
}

// Only the first invocation has points. The others pass empty sums and must get the same pose.
@expects(true)
fn test_soft_body_total_with_idle_invocations(ctx: WorkgroupContext) -> bool {
    var part = ShapeSums_3d();
    if ctx.index == 0u {
        for (var i = 0u; i < 5u; i++) {
            part = shape_match_add_3d(part, placed(spiral(i)), spiral(i), 1.0);
        }
    }
    let pose = shape_match_rigid_3d(soft_body_total(part, ctx));
    return approx_eq_abs_vec3f(shape_match_goal_3d(pose, spiral(9u)), placed(spiral(9u)), 1e-4);
}
