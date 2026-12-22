// Loads are worked out by hand where the comment shows how. The others come from a separate
// calculation in double precision.

import gale_physics::effects::floating::{
    FloatingBody,
    FloatingLoad,
    FloatingPart,
    FloatingState,
    FloatingWater,
    floating_force_at,
    floating_load_add,
    floating_part_load,
    floating_part_position,
    floating_step
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec3f, approx_eq_rel_f32};
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};

const upright = vec4f(0.0, 0.0, 0.0, 1.0);
const still = FloatingWater(0.0, vec3f(0.0));

fn at_rest(position: vec3f, orientation: vec4f) -> FloatingState {
    return FloatingState(position, orientation, vec3f(0.0), vec3f(0.0));
}

fn tilted(angle: f32) -> vec4f {
    return vec4f(0.0, 0.0, sin(0.5 * angle), cos(0.5 * angle));
}

// The box is 2 m wide, 1 m tall and 3 m long, and its centre is 0.2 m under water, so 0.7 of it is
// submerged: 4.2 tonnes of water, or 41202 N. It lies 0.5 m along x and 0.3 m along z from the
// centre of mass, so the torque is (-0.3, 0, 0.5) times that. The same box in the air or far
// under water has none or all of its lift.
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

// After a quarter turn around z, the box stands 2 m tall and its centre is 0.4 m above the
// centre of mass. Water 0.9 m high covers 0.75 of it.
@expects(vec3(true))
fn test_floating_box_on_its_side() -> vec3<bool> {
    let state = at_rest(vec3f(1.0, 2.0, 3.0), tilted(1.5707963));
    let part = FloatingPart(vec3f(0.4, 0.0, 0.0), vec3f(2.0, 1.0, 3.0), vec3f(1.0), vec3f(1.0));
    let load = floating_part_load(state, part, FloatingWater(2.9, vec3f(0.0)), 1000.0, 9.81);
    return vec3(
        approx_eq_abs_vec3f(floating_part_position(state, part), vec3f(1.0, 2.4, 3.0), 1e-5),
        approx_eq_abs_vec3f(load.force, vec3f(0.0, 44145.0, 0.0), 0.2),
        approx_eq_abs_vec3f(load.torque, vec3f(0.0), 0.2),
    );
}

// A box of 2 by 1 by 3 m tilts by 0.05 radians with 0.2 m under water along its middle. The exact
// centre of the submerged shape is 0.0634 m to the lower side, where buoyancy turns the box
// upright again. The estimate is within a tenth of that, and within 1% of the exact lift of
// 11772 N.
@expects(vec2(true))
fn test_floating_tilted_box_rights_itself() -> vec2<bool> {
    let part = FloatingPart(vec3f(0.0), vec3f(2.0, 1.0, 3.0), vec3f(1.0), vec3f(1.0));
    let load = floating_part_load(at_rest(vec3f(0.0, 0.29963, 0.0), tilted(0.05)), part, still, 1000.0, 9.81);
    return vec2(
        approx_eq_rel_f32(load.force.y, 11772.0, 0.01),
        approx_eq_rel_f32(load.torque.z / load.force.y, -0.0634, 0.1),
    );
}

// Returns the work in joules that buoyancy does on a box while it moves in a straight line from
// one tilt and height to another.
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

// Raise a tilted box, straighten it, lower it and tilt it again. Buoyancy may not gain energy on
// the way round, though it does thousands of joules of work on the way up.
@expects(vec2(true))
fn test_floating_buoyancy_creates_no_energy() -> vec2<bool> {
    let up = buoyancy_work(vec2f(0.8, 0.0), vec2f(0.8, 0.25));
    let back = buoyancy_work(vec2f(0.8, 0.25), vec2f(0.0, 0.25))
        + buoyancy_work(vec2f(0.0, 0.25), vec2f(0.0))
        + buoyancy_work(vec2f(0.0), vec2f(0.8, 0.0));
    return vec2(up > 5000.0, abs(up + back) < 2.0);
}

// Returns the energy of a long object after it tumbles freely for 10 s, and the most that it spun
// around its z axis.
fn tumble(spin: vec3f) -> vec2f {
    let body = FloatingBody(1.0, vec3f(1.0, 10.0, 10.0));
    var state = FloatingState(vec3f(0.0), upright, vec3f(0.0), spin);
    var own_spin = vec3f(0.0);
    var most_z = 0.0;
    for (var i = 0u; i < 1200u; i++) {
        state = floating_step(state, body, FloatingLoad(), 0.0, 1.0 / 120.0);
        own_spin = quat_rotate(quat_conjugate(state.orientation), state.spin);
        most_z = max(most_z, own_spin.z);
    }
    return vec2f(0.5 * dot(body.inertia, own_spin * own_spin), most_z);
}

// A tumbling object keeps its energy of (1 * 1² + 10 * 2²) / 2 = 20.5 J, while its spin moves from
// its y axis to its z axis and back. At 20 rad/s around x and y, it keeps 2200 J. Rounding in 1200
// steps may change the energy by up to 1%.
@expects(vec4(true))
fn test_floating_step_keeps_energy() -> vec4<bool> {
    let slow = tumble(vec3f(1.0, 2.0, 0.0));
    let fast = tumble(vec3f(20.0, 20.0, 0.0));
    return vec4(
        approx_eq_rel_f32(slow.x, 20.5, 0.01),
        slow.y > 1.9,
        approx_eq_rel_f32(fast.x, 2200.0, 0.01),
        fast.y > 19.0,
    );
}

// The same box turned by the rotation vector (0.2, 0, 0.3), 0.4 m above the water. Counting which of
// four million points of the box are submerged gives a lift of 8527 N, and torques of -4904 N m around
// x and -2631 N m around z. The lift may be off by 5% of that of the whole box, 58860 N.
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

// The raft from the module's introduction has both boxes on its x axis. Its damping still stops it
// from pitching around that axis. After 20 s, the bow has gone down and it has come to rest.
@expects(vec2(true))
fn test_floating_raft_stops_pitching() -> vec2<bool> {
    let body = FloatingBody(1200.0, vec3f(925.0, 1300.0, 425.0));
    var state = at_rest(vec3f(0.0, 0.05, 0.0), vec4f(sin(0.1), 0.0, 0.0, cos(0.1)));
    var lowest = 1.0;
    for (var i = 0u; i < 2400u; i++) {
        var load = FloatingLoad();
        for (var side = -1.0; side < 2.0; side += 2.0) {
            let part = FloatingPart(vec3f(0.5 * side, 0.0, 0.0), vec3f(1.0, 0.5, 3.0), vec3f(1.0), vec3f(1.0));
            load = floating_load_add(load, floating_part_load(state, part, still, 1000.0, 9.81));
        }
        state = floating_step(state, body, load, 9.81, 1.0 / 120.0);
        lowest = min(lowest, quat_rotate(state.orientation, vec3f(0.0, 0.0, -1.0)).y);
    }
    let bow = quat_rotate(state.orientation, vec3f(0.0, 0.0, -1.0)).y;
    return vec2(lowest < -0.02, abs(bow) < 2e-3 && length(state.spin) < 5e-3);
}

// A turned, moving and spinning box deep in a current. The lift, drag and damping of small pieces of
// the box were added up separately.
@expects(vec2(true))
fn test_floating_drag_in_a_current() -> vec2<bool> {
    let state = FloatingState(
        vec3f(1.0, -9.0, -1.0),
        vec4f(0.04970884, 0.09941769, 0.14912653, 0.98255098),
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

// A force of 3 N along z, 2 m along x from the centre of mass, turns it by -6 N m around y.
@expects(vec2(true))
fn test_floating_force_at() -> vec2<bool> {
    let load = floating_load_add(
        floating_force_at(vec3f(2.0, 0.0, 0.0), vec3f(0.0, 0.0, 3.0)),
        FloatingLoad(vec3f(1.0, 2.0, 4.0), vec3f(5.0, 1.0, 7.0)),
    );
    return vec2(all(load.force == vec3f(1.0, 2.0, 7.0)), all(load.torque == vec3f(5.0, -5.0, 7.0)));
}

// Half a second of 40 N on 10 kg, less gravity of 3 m/s², changes the velocity by (2, -1.5, 0). The
// object moves with its new velocity. A torque of 8 N m around y on 4 kg m² gives a spin of
// 1 rad/s, so it turns by half a radian.
@expects(vec4(true))
fn test_floating_step() -> vec4<bool> {
    let state = FloatingState(vec3f(1.0, 2.0, 3.0), upright, vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    let load = FloatingLoad(vec3f(40.0, 0.0, 0.0), vec3f(0.0, 8.0, 0.0));
    let next = floating_step(state, FloatingBody(10.0, vec3f(1.0, 4.0, 2.0)), load, 3.0, 0.5);
    return vec4(
        approx_eq_abs_vec3f(next.velocity, vec3f(3.0, -1.5, 0.0), 1e-6),
        approx_eq_abs_vec3f(next.position, vec3f(2.5, 1.25, 3.0), 1e-6),
        approx_eq_abs_vec3f(next.spin, vec3f(0.0, 1.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(quat_rotate(next.orientation, vec3f(0.0, 0.0, 1.0)), vec3f(0.4794255, 0.0, 0.8775826), 1e-4),
    );
}

// An uneven object that tumbles freely keeps its angular momentum of (2, 0.6, 2.5) in the scene,
// while the spin around its own axes changes. After 2 s, a precise solver gives
// (0.51978, 0.87740, 0.32254) around those axes.
@expects(vec2(true))
fn test_floating_step_tumbling() -> vec2<bool> {
    let body = FloatingBody(1.0, vec3f(2.0, 3.0, 5.0));
    var state = FloatingState(vec3f(0.0), upright, vec3f(0.0), vec3f(1.0, 0.2, 0.5));
    for (var i = 0u; i < 2000u; i++) {
        state = floating_step(state, body, FloatingLoad(), 0.0, 0.001);
    }
    let own_spin = quat_rotate(quat_conjugate(state.orientation), state.spin);
    return vec2(
        approx_eq_abs_vec3f(own_spin, vec3f(0.51978, 0.87740, 0.32254), 5e-3),
        approx_eq_abs_vec3f(quat_rotate(state.orientation, body.inertia * own_spin), vec3f(2.0, 0.6, 2.5), 5e-3),
    );
}

// A cube of 1 m and 400 kg floats with 0.4 m under water, so its centre rests at 0.1 m. It bobs
// at sqrt(1000 * 9.81 / 400) = 4.9523 radians per second, once every 1.26875 s.
const cube = FloatingBody(400.0, vec3f(66.7));

fn bob(start: f32, damping: f32, dt: f32, steps: u32) -> vec3f {
    let part = FloatingPart(vec3f(0.0), vec3f(1.0), vec3f(0.0), vec3f(damping));
    var state = at_rest(vec3f(0.0, start, 0.0), upright);
    var lowest = start;
    var highest = -9.0;
    for (var i = 0u; i < steps; i++) {
        state = floating_step(state, cube, floating_part_load(state, part, still, 1000.0, 9.81), 9.81, dt);
        lowest = min(lowest, state.position.y);

        // Look for the highest point only in the last quarter of the time.
        if 4u * i >= 3u * steps {
            highest = max(highest, state.position.y);
        }
    }
    return vec3f(lowest, highest, state.position.y);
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

// Returns how upright a boat is after it starts with a tilt of 0.5 radians: 1 when level, and
// below 0 when it has rolled over. `keel` is the height of the hull above the centre of mass.
fn right_after(keel: f32, seconds: u32) -> f32 {
    let body = FloatingBody(1200.0, vec3f(1100.0, 1300.0, 400.0));
    var state = at_rest(vec3f(0.0, -keel, 0.0), tilted(0.5));
    for (var i = 0u; i < 120u * seconds; i++) {
        var load = FloatingLoad();
        for (var side = -1.0; side < 2.0; side += 2.0) {
            let part = FloatingPart(vec3f(0.3 * side, keel, 0.0), vec3f(0.6, 1.0, 3.0), vec3f(1.0), vec3f(1.0));
            load = floating_load_add(load, floating_part_load(state, part, still, 1000.0, 9.81));
        }
        state = floating_step(state, body, load, 9.81, 1.0 / 120.0);
    }
    return quat_rotate(state.orientation, vec3f(0.0, 1.0, 0.0)).y;
}

// With the weight 0.3 m below the middle of the hull the boat rights itself, and with the weight
// 0.5 m above it the boat rolls over.
@expects(vec2(true))
fn test_floating_rights_itself_or_rolls_over() -> vec2<bool> {
    return vec2(right_after(0.3, 20u) > 0.999, right_after(-0.5, 20u) < 0.0);
}

// A box of 1000 kg and 2 m³, half under water, displaces its own mass. With drag 1 and no damping
// its speed v along its 2 m side falls as dv/dt = -v² / 4, from 2 m/s to 1 m/s in 2 s. In a current of
// 2 m/s a resting box picks up the same speed.
@expects(vec2(true))
fn test_floating_drag_slows_and_carries() -> vec2<bool> {
    let body = FloatingBody(1000.0, vec3f(200.0, 400.0, 400.0));
    let part = FloatingPart(vec3f(0.0), vec3f(2.0, 1.0, 1.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    var moving = FloatingState(vec3f(0.0), upright, vec3f(2.0, 0.0, 0.0), vec3f(0.0));
    var carried = at_rest(vec3f(0.0), upright);
    let current = FloatingWater(0.0, vec3f(2.0, 0.0, 0.0));
    for (var i = 0u; i < 480u; i++) {
        moving = floating_step(moving, body, floating_part_load(moving, part, still, 1000.0, 9.81), 9.81, 1.0 / 240.0);
        carried = floating_step(carried, body, floating_part_load(carried, part, current, 1000.0, 9.81), 9.81, 1.0 / 240.0);
    }
    return vec2(approx_eq_rel_f32(moving.velocity.x, 1.0, 3e-3), approx_eq_rel_f32(carried.velocity.x, 1.0, 3e-3));
}
