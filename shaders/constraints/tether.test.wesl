// Paths use 3-4-5 triangles so lengths and directions are known by hand.

import gale_physics::constraints::tether::{TetherPath_3d, tether_pull_3d, tether_tension_xpbd};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_inverse_mass_at_3d,
    rigid_shift_3d,
    rigid_step_3d
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_f32, approx_eq_abs_vec3f};

fn bent_path(count: u32) -> TetherPath_3d {
    return TetherPath_3d(
        array(
            vec3f(0.0, 0.0, 0.0),
            vec3f(3.0, 4.0, 0.0),
            vec3f(3.0, 4.0, 2.0),
            vec3f(3.0, 0.0, 5.0),
            vec3f(3.0, 0.0, 6.0)
        ),
        count,
    );
}

// The first two parts are 5 and 2 long. Against a rest length of 6.5 the rope is stretched by
// 0.5. The first end is pulled along (0.6, 0.8, 0), the pulley back along that direction and
// on along +z, and the last end along -z. The other points are not used.
@expects(vec4(true))
fn test_tether_pull_over_a_pulley() -> vec4<bool> {
    let pull = tether_pull_3d(bent_path(3u), 6.5);
    var directions = pull.directions;
    return vec4(
        approx_eq_abs_f32(pull.stretch, 0.5, 1e-6),
        approx_eq_abs_vec3f(directions[0], vec3f(0.6, 0.8, 0.0), 1e-6)
            && approx_eq_abs_vec3f(directions[1], vec3f(-0.6, -0.8, 1.0), 1e-6),
        approx_eq_abs_vec3f(directions[2], vec3f(0.0, 0.0, -1.0), 1e-6),
        all(directions[3] == vec3f(0.0)) && all(directions[4] == vec3f(0.0)),
    );
}

// All five points give a length of 5 + 2 + 5 + 1 = 13. A larger count means the same. The
// fourth point is pulled back along (0, 0.8, -0.6) and on along +z.
@expects(vec3(true))
fn test_tether_pull_longest_path() -> vec3<bool> {
    let all_points = tether_pull_3d(bent_path(5u), 10.0);
    let too_many = tether_pull_3d(bent_path(9u), 10.0);
    var directions = all_points.directions;
    return vec3(
        approx_eq_abs_f32(all_points.stretch, 3.0, 1e-5) && too_many.stretch == all_points.stretch,
        approx_eq_abs_vec3f(directions[3], vec3f(0.0, 0.8, 0.4), 1e-6),
        approx_eq_abs_vec3f(directions[4], vec3f(0.0, 0.0, -1.0), 1e-6),
    );
}

// One point or none can't pull. Two points in the same place have no direction, but the path
// can still go on from there: from (3, 4, 0) through itself to the origin.
@expects(vec3(true))
fn test_tether_pull_without_direction() -> vec3<bool> {
    let single = tether_pull_3d(bent_path(1u), -1.0);
    var path = TetherPath_3d();
    path.count = 3u;
    path.points[0] = vec3f(3.0, 4.0, 0.0);
    path.points[1] = vec3f(3.0, 4.0, 0.0);
    let pull = tether_pull_3d(path, 4.0);
    var directions = pull.directions;
    return vec3(
        single.stretch == 0.0,
        approx_eq_abs_f32(pull.stretch, 1.0, 1e-6) && all(directions[0] == vec3f(0.0)),
        approx_eq_abs_vec3f(directions[1], vec3f(-0.6, -0.8, 0.0), 1e-6),
    );
}

// Compliance 0.25 and dt 0.5 add 0.25 / 0.25 = 1 to a weight of 3, so a stretch of 2 gives
// 2 / 4 = 0.5. Slack ropes and immovable ends give zero.
@expects(vec3(true))
fn test_tether_tension() -> vec3<bool> {
    return vec3(
        approx_eq_abs_f32(tether_tension_xpbd(2.0, 3.0, 0.25, 0.5), 0.5, 1e-6),
        tether_tension_xpbd(-2.0, 3.0, 0.25, 0.5) == 0.0,
        tether_tension_xpbd(2.0, 0.0, 0.0, 0.5) == 0.0,
    );
}

// Two weights of 3 and 1 kg hang from a rope over a fixed pulley. The heavy one pulls the
// other up with an acceleration of g (3 - 1) / (3 + 1) = 4.905 m/s². After 0.5 s it has fallen
// by 4.905 × 0.5² / 2 = 0.613 m. The tension is 2 × 3 × 1 × g / (3 + 1) = 14.715 N.
//
// The pulley is 2 m above both, and 0.01 m to the side of each to keep the path from folding.
@expects(vec3(true))
fn test_tether_two_weights_over_a_pulley() -> vec3<bool> {
    let bodies = array(RigidBody_3d(vec3f(1.0), 1.0 / 3.0), RigidBody_3d(vec3f(1.0), 1.0));
    let still = RigidState_3d(RigidPose_3d(vec3f(0.0), vec4f(0.0, 0.0, 0.0, 1.0)), vec3f(0.0), vec3f(0.0));
    var states = array(still, still);
    states[0].pose.position.x = -0.01;
    states[1].pose.position.x = 0.01;
    let dt = 1.0 / 400.0;
    var tension = 0.0;
    for (var step = 0u; step < 200u; step++) {
        for (var i = 0u; i < 2u; i++) {
            states[i] = rigid_step_3d(states[i], bodies[i], RigidLoad_3d(), vec3f(0.0, -9.81, 0.0), dt);
        }
        var path = TetherPath_3d();
        path.count = 3u;
        path.points[0] = states[0].pose.position;
        path.points[1] = vec3f(0.0, 2.0, 0.0);
        path.points[2] = states[1].pose.position;
        let pull = tether_pull_3d(path, 4.0);
        let directions = pull.directions;
        let weight = rigid_inverse_mass_at_3d(states[0].pose, bodies[0], vec3f(0.0), directions[0])
            + rigid_inverse_mass_at_3d(states[1].pose, bodies[1], vec3f(0.0), directions[2]);
        tension = tether_tension_xpbd(pull.stretch, weight, 0.0, dt);
        states[0] = rigid_shift_3d(states[0], bodies[0], rigid_force_at_3d(vec3f(0.0), tension * directions[0]), dt);
        states[1] = rigid_shift_3d(states[1], bodies[1], rigid_force_at_3d(vec3f(0.0), tension * directions[2]), dt);
    }
    return vec3(
        approx_eq_abs_f32(states[0].pose.position.y, -0.613, 0.006),
        approx_eq_abs_f32(states[1].pose.position.y, 0.613, 0.006),
        approx_eq_abs_f32(tension / (dt * dt), 14.715, 0.15),
    );
}
