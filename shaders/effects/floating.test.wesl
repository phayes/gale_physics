// The comments show the hand calculations where available. Other expected loads come from an
// independent calculation in double precision.

import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_load_add_3d,
    rigid_step_3d
};
import gale_physics::effects::floating::{FloatingPart, FloatingWater, floating_part_load};
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec3f, approx_eq_rel_f32};
import nibe_gpu::transforms::quaternion::quat_rotate;

const upright = vec4f(0.0, 0.0, 0.0, 1.0);
const still = FloatingWater(0.0, vec3f(0.0));
const gravity = vec3f(0.0, -9.81, 0.0);

fn at_rest(position: vec3f, orientation: vec4f) -> RigidState_3d {
    return RigidState_3d(RigidPose_3d(position, orientation), vec3f(0.0), vec3f(0.0));
}

fn tilted(angle: f32) -> vec4f {
    return vec4f(0.0, 0.0, sin(0.5 * angle), cos(0.5 * angle));
}

// The 2 by 1 by 3 m box has its centre 0.2 m below the surface. With 70% submerged, it
// displaces 4.2 tonnes of water for 41,202 N of lift. The offsets of 0.5 m along x and 0.3 m
// along z give a torque of (-0.3, 0, 0.5) times the lift. The dry box has no lift. Fully
// submerged, it displaces 6 tonnes.
@expects(vec4(true))
fn test_floating_upright_box() -> vec4<bool> {
    let part = FloatingPart(vec3f(0.5, -0.2, 0.3), vec3f(2.0, 1.0, 3.0), vec3f(1.0), vec3f(1.0));
    let load = floating_part_load(at_rest(vec3f(7.0, 0.0, 8.0), upright), part, still, 1000.0, 9.81);
    let dry = floating_part_load(at_rest(vec3f(0.0, 0.8, 0.0), upright), part, still, 1000.0, 9.81);
    let sunk = floating_part_load(at_rest(vec3f(0.0, -9.0, 0.0), upright), part, still, 1000.0, 9.81);
    return vec4(
        approx_eq_abs_vec3f(load.force, vec3f(0.0, 41202.0, 0.0), 0.1),
        approx_eq_abs_vec3f(load.torque, vec3f(-12360.6, 0.0, 20601.0), 0.1),
        all(dry.force == vec3f(0.0)) && all(dry.torque == vec3f(0.0)),
        approx_eq_abs_vec3f(sunk.force, vec3f(0.0, 58860.0, 0.0), 0.1),
    );
}

// A quarter turn around z makes the box 2 m tall and raises its centre 0.4 m above the centre
// of mass. The surface is 0.9 m above the centre of mass, so 1.5 m of the box is under water
// (75%).
@expects(vec2(true))
fn test_floating_box_on_its_side() -> vec2<bool> {
    let state = at_rest(vec3f(1.0, 2.0, 3.0), tilted(1.5707963));
    let part = FloatingPart(vec3f(0.4, 0.0, 0.0), vec3f(2.0, 1.0, 3.0), vec3f(1.0), vec3f(1.0));
    let load = floating_part_load(state, part, FloatingWater(2.9, vec3f(0.0)), 1000.0, 9.81);
    return vec2(
        approx_eq_abs_vec3f(load.force, vec3f(0.0, 44145.0, 0.0), 0.2),
        approx_eq_abs_vec3f(load.torque, vec3f(0.0), 0.2),
    );
}

// Tilt the 2 by 1 by 3 m box by 0.05 radians. At the middle, 0.2 m is under water. The centre
// of the submerged volume shifts 0.0634 m toward the lower side, so lift turns the box
// upright. Allow 10% error in the offset and 1% in the lift of 11,772 N.
@expects(vec2(true))
fn test_floating_tilted_box_rights_itself() -> vec2<bool> {
    let part = FloatingPart(vec3f(0.0), vec3f(2.0, 1.0, 3.0), vec3f(1.0), vec3f(1.0));
    let load = floating_part_load(at_rest(vec3f(0.0, 0.29963, 0.0), tilted(0.05)), part, still, 1000.0, 9.81);
    return vec2(
        approx_eq_rel_f32(load.force.y, 11772.0, 0.01),
        approx_eq_rel_f32(load.torque.z / load.force.y, -0.0634, 0.1),
    );
}

// Estimate the work done by buoyancy in joules. Vary tilt in radians and height in metres
// linearly between the two endpoints.
fn buoyancy_work(start: vec2f, end: vec2f) -> f32 {
    let part = FloatingPart(vec3f(0.0), vec3f(2.0, 1.0, 3.0), vec3f(1.0), vec3f(1.0));
    let step = (end - start) / 200.0;
    var work = 0.0;
    for (var i = 0; i < 200; i++) {
        let place = start + (f32(i) + 0.5) * step;
        let load = floating_part_load(at_rest(vec3f(0.0, place.y, 0.0), tilted(place.x)), part, still, 1000.0, 9.81);
        work += dot(vec2f(load.torque.z, load.force.y), step);
    }
    return work;
}

// Raise a tilted box, straighten it, lower it and tilt it again. Buoyancy does thousands of
// joules of work on the way up, but the net work over the entire trip should be near zero.
@expects(vec2(true))
fn test_floating_buoyancy_creates_no_energy() -> vec2<bool> {
    let up = buoyancy_work(vec2f(0.8, 0.0), vec2f(0.8, 0.25));
    let back = buoyancy_work(vec2f(0.8, 0.25), vec2f(0.0, 0.25))
        + buoyancy_work(vec2f(0.0, 0.25), vec2f(0.0))
        + buoyancy_work(vec2f(0.0), vec2f(0.8, 0.0));
    return vec2(up > 5000.0, abs(up + back) < 2.0);
}

// Rotate a 2 by 1 by 3 m box by the vector (0.2, 0, 0.3) radians with its centre 0.4 m above
// water. Sampling four million points gives 8527 N of lift and torques of -4904 N m about x
// and -2631 N m about z. Allow 5% of the fully submerged lift of 58,860 N as error.
@expects(vec2(true))
fn test_floating_box_tilted_both_ways() -> vec2<bool> {
    let state = at_rest(vec3f(0.0, 0.4, 0.0), vec4f(0.09945921, 0.0, 0.14918882, 0.98379396));
    let part = FloatingPart(vec3f(0.0), vec3f(2.0, 1.0, 3.0), vec3f(1.0), vec3f(1.0));
    let load = floating_part_load(state, part, still, 1000.0, 9.81);
    return vec2(
        abs(load.force.y - 8527.0) < 2943.0,
        approx_eq_abs_vec3f(load.torque, vec3f(-4904.0, 0.0, -2631.0), 400.0),
    );
}

// Both box centres lie on the raft's x axis, so drag alone can't stop pitching. Check that
// the bow dips below level and damping brings the raft back to level within 20 s.
@expects(vec2(true))
fn test_floating_raft_stops_pitching() -> vec2<bool> {
    let body = RigidBody_3d(1.0 / vec3f(925.0, 1300.0, 425.0), 1.0 / 1200.0);
    var state = at_rest(vec3f(0.0, 0.05, 0.0), vec4f(sin(0.1), 0.0, 0.0, cos(0.1)));
    var lowest = 1.0;
    for (var i = 0u; i < 2400u; i++) {
        var load = RigidLoad_3d();
        for (var side = -1.0; side < 2.0; side += 2.0) {
            let part = FloatingPart(vec3f(0.5 * side, 0.0, 0.0), vec3f(1.0, 0.5, 3.0), vec3f(1.0), vec3f(1.0));
            load = rigid_load_add_3d(load, floating_part_load(state, part, still, 1000.0, 9.81));
        }
        state = rigid_step_3d(state, body, load, gravity, 1.0 / 120.0);
        lowest = min(lowest, quat_rotate(state.pose.orientation, vec3f(0.0, 0.0, -1.0)).y);
    }
    let bow = quat_rotate(state.pose.orientation, vec3f(0.0, 0.0, -1.0)).y;
    return vec2(lowest < -0.02, abs(bow) < 2e-3 && length(state.spin) < 5e-3);
}

// The box moves and spins while fully submerged in a current. The reference calculation adds
// the lift, drag and damping on small pieces of the box separately.
@expects(vec2(true))
fn test_floating_drag_in_a_current() -> vec2<bool> {
    let state = RigidState_3d(
        RigidPose_3d(vec3f(1.0, -9.0, -1.0), vec4f(0.04970884, 0.09941769, 0.14912653, 0.98255098)),
        vec3f(0.5, -0.3, 1.0),
        vec3f(0.2, 0.1, -0.4),
    );
    let part = FloatingPart(vec3f(0.5, -0.2, 0.3), vec3f(2.0, 1.0, 3.0), vec3f(1.0, 0.8, 0.1), vec3f(0.7, 0.3, 0.2));
    let load = floating_part_load(state, part, FloatingWater(0.1, vec3f(0.3, 0.1, 0.0)), 1000.0, 9.81);
    return vec2(
        approx_eq_abs_vec3f(load.force, vec3f(6.7814, 60938.119, -1179.1999), 0.5),
        approx_eq_abs_vec3f(load.torque, vec3f(-11042.007, 586.1010, 36215.973), 0.5),
    );
}

// A cube of 1 m and 400 kg floats with 0.4 m under water, so its centre rests at 0.1 m. It bobs
// at sqrt(1000 * 9.81 / 400) = 4.9523 radians per second, once every 1.26875 s.
const cube = RigidBody_3d(1.0 / vec3f(66.7), 1.0 / 400.0);

fn bob(start: f32, damping: f32, dt: f32, steps: u32) -> vec3f {
    let part = FloatingPart(vec3f(0.0), vec3f(1.0), vec3f(0.0), vec3f(damping));
    var state = at_rest(vec3f(0.0, start, 0.0), upright);
    var lowest = start;
    var highest = -9.0;
    for (var i = 0u; i < steps; i++) {
        state = rigid_step_3d(state, cube, floating_part_load(state, part, still, 1000.0, 9.81), gravity, dt);
        lowest = min(lowest, state.pose.position.y);

        // Look for the highest point only in the last quarter of the time.
        if 4u * i >= 3u * steps {
            highest = max(highest, state.pose.position.y);
        }
    }
    return vec3f(lowest, highest, state.pose.position.y);
}

// Without damping, a cube released 0.2 m too high swings 0.2 m too low, and is back up after one
// period. Damping brings it to rest at 0.1 m after it has swung through.
@expects(vec4(true))
fn test_floating_bobs_and_settles() -> vec4<bool> {
    let half_period = bob(0.3, 0.0, 1.26875 / 512.0, 256u);
    let period = bob(0.3, 0.0, 1.26875 / 512.0, 512u);
    let settled = bob(0.3, 1.0, 1.0 / 120.0, 3600u);
    return vec4(
        abs(half_period.z + 0.1) < 2e-3,
        abs(period.z - 0.3) < 2e-3,
        settled.x < 0.05,
        abs(settled.z - 0.1) < 1e-3,
    );
}

// With a step of 1.8 / 4.9523 s the bobbing stays bounded for 2000 steps. A step beyond the limit of
// 2 / 4.9523 s throws the cube out of the water.
@expects(vec2(true))
fn test_floating_longest_step() -> vec2<bool> {
    let safe = bob(0.12, 0.0, 1.8 / 4.9523, 2000u);
    let too_long = bob(0.12, 0.0, 2.2 / 4.9523, 2000u);
    return vec2(safe.x < 0.09 && safe.y > 0.11 && 0.2 > safe.y, too_long.y > 0.5);
}

// Start the boat tilted by 0.5 radians. Return the vertical component of its up direction
// after `seconds`. A level boat gives 1 and a capsized boat gives a negative value. `keel`
// measures the hull centre's height above the centre of mass in metres.
fn right_after(keel: f32, seconds: u32) -> f32 {
    let body = RigidBody_3d(1.0 / vec3f(1100.0, 1300.0, 400.0), 1.0 / 1200.0);
    var state = at_rest(vec3f(0.0, -keel, 0.0), tilted(0.5));
    for (var i = 0u; i < 120u * seconds; i++) {
        var load = RigidLoad_3d();
        for (var side = -1.0; side < 2.0; side += 2.0) {
            let part = FloatingPart(vec3f(0.3 * side, keel, 0.0), vec3f(0.6, 1.0, 3.0), vec3f(1.0), vec3f(1.0));
            load = rigid_load_add_3d(load, floating_part_load(state, part, still, 1000.0, 9.81));
        }
        state = rigid_step_3d(state, body, load, gravity, 1.0 / 120.0);
    }
    return quat_rotate(state.pose.orientation, vec3f(0.0, 1.0, 0.0)).y;
}

// The boat rights itself when its centre of mass is 0.3 m below the hull centre. It rolls
// over when the centre of mass is 0.5 m above it.
@expects(vec2(true))
fn test_floating_rights_itself_or_rolls_over() -> vec2<bool> {
    return vec2(right_after(0.3, 20u) > 0.999, right_after(-0.5, 20u) < 0.0);
}

// Half of the 2 m³ box displaces 1000 kg of water, equal to the box's mass. With drag 1 and
// no damping, speed along the 2 m side follows `dv/dt = -v² / 4`. It falls from 2 to 1 m/s in
// 2 s. In a 2 m/s current the same relative slowdown brings a resting box to 1 m/s.
@expects(vec2(true))
fn test_floating_drag_slows_and_carries() -> vec2<bool> {
    let body = RigidBody_3d(1.0 / vec3f(200.0, 400.0, 400.0), 1.0 / 1000.0);
    let part = FloatingPart(vec3f(0.0), vec3f(2.0, 1.0, 1.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    var moving = at_rest(vec3f(0.0), upright);
    moving.velocity.x = 2.0;
    var carried = at_rest(vec3f(0.0), upright);
    let current = FloatingWater(0.0, vec3f(2.0, 0.0, 0.0));
    for (var i = 0u; i < 480u; i++) {
        moving = rigid_step_3d(moving, body, floating_part_load(moving, part, still, 1000.0, 9.81), gravity, 1.0 / 240.0);
        carried = rigid_step_3d(carried, body, floating_part_load(carried, part, current, 1000.0, 9.81), gravity, 1.0 / 240.0);
    }
    return vec2(approx_eq_rel_f32(moving.velocity.x, 1.0, 3e-3), approx_eq_rel_f32(carried.velocity.x, 1.0, 3e-3));
}
