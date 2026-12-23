//! Float the ship on the waves, steer her and move her sails to the visitor's settings.

import gale_physics::collision::surface::rigid_point_velocity_3d;
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_load_add_3d,
    rigid_point_position_3d,
    rigid_step_3d
};
import gale_physics::effects::floating::{FloatingPart, FloatingWater, floating_part_load};
import nibe_gpu::math::consts::tau;
import nibe_gpu::math::float::periodic::wrap_to_period_centred_f32;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_from_rotation_vector, quat_rotate};
import package::ocean_sample::water_between;
import package::ship_state::{
    bodies,
    earth_gravity,
    rudder_body,
    sail_count,
    scene,
    sea_density,
    ship,
    spar_count,
    wheel_body
};

// A box of the hull, in the ship's axes.
struct HullPart {
    centre: vec3f,
    size: vec3f,
}

// The water at one box, at the start and at the end of the frame.
struct HullWater {
    start: FloatingWater,
    end: FloatingWater,
}

@group(0) @binding(20) var<storage, read> parts: array<HullPart>;
@group(0) @binding(21) var<storage, read_write> waters: array<HullWater>;
@group(0) @binding(22) var old_displacement: texture_2d_array<f32>;
@group(0) @binding(23) var new_displacement: texture_2d_array<f32>;

const longest_step = 1.0 / 120.0;

// The ship weighs 1614 tonnes with everything on board. She rolls more easily than she pitches.
const mass = 1.614e6;
const hull_mass = RigidBody_3d(1.0 / vec3f(2.4e8, 2.4e8, 3.7e7), 1.0 / mass);

// The middle of the rudder, its height in metres and its area in square metres. A real ship of
// this size has about 6 square metres and takes several minutes to turn into the wind.
const rudder_place = vec3f(0.0, -1.6, -23.5);
const rudder_height = 5.0;
const rudder_area = 40.0;

// The furthest that the rudder turns, and how fast, in radians and radians per second.
const widest_rudder = 0.61;
const rudder_speed = 0.15;

// The helmsman never steers closer to the wind than this angle.
const closest_to_wind = 1.2;

// The furthest that the yards turn, and how fast, in radians and radians per second.
const widest_trim = 0.663;
const trim_speed = 0.2;

// Share of a sail that the crew sets or takes in per second.
const furling_speed = 0.25;

// Dispatch enough workgroups for one invocation per box.
@compute @workgroup_size(64)
fn sample_water(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&parts) {
        return;
    }

    // Leave out waves shorter than a box.
    let place = rigid_point_position_3d(ship.now.pose, parts[i].centre).xz;
    let end = water_between(old_displacement, new_displacement, place, 2.0, 1.0, scene.dt);
    waters[i].end = end;
    if scene.frame == 0u {
        waters[i].start = FloatingWater(end.height, vec3f(0.0));
        waters[i].end = FloatingWater(end.height, vec3f(0.0));
    } else {
        waters[i].start = water_between(old_displacement, new_displacement, place, 2.0, 0.0, scene.dt);
    }
}

fn turn_between(first: f32, second: f32) -> f32 {
    return wrap_to_period_centred_f32(second - first, tau);
}

// Returns the water at a box during the frame, at `share` of the way from its start to its end.
// The motion of a wave fades with depth. Give the height of the place in the ship's axes.
fn water_at(part: u32, height: f32, share: f32) -> FloatingWater {
    let calmer = exp(0.15 * min(height, 0.0));
    let water = waters[part];
    return FloatingWater(
        mix(water.start.height, water.end.height, share),
        calmer * mix(water.start.velocity, water.end.velocity, share),
    );
}

fn approach(value: f32, goal: f32, step: f32) -> f32 {
    return value + clamp(goal - value, -step, step);
}

// Return the direction to steer. Keep the course unless it leads too close to the wind. Then
// follow the wind around on the side where the ship already is.
fn direction_to_steer(heading: f32) -> f32 {
    let windward = atan2(-scene.wind.x, -scene.wind.y);
    var goal = ship.course;
    if length(scene.wind) > 0.5 && abs(turn_between(windward, goal)) < closest_to_wind {
        goal = windward + select(-closest_to_wind, closest_to_wind, turn_between(windward, heading) >= 0.0);
    }
    return goal;
}

// Turn the rudder to the visitor's setting, or let the helmsman hold the course.
fn steer(heading: f32, turning: f32, ahead: f32) {
    var wanted = -scene.rudder;
    if scene.hold_course == 1u {
        // The rudder works the other way round when the ship moves backwards.
        let turn = turn_between(heading, direction_to_steer(heading));
        wanted = clamp(1.6 * turn - 25.0 * turning, -widest_rudder, widest_rudder);
        wanted = select(wanted, -wanted, ahead < -0.2);
    } else {
        ship.course = heading;
    }
    ship.rudder = approach(ship.rudder, wanted, rudder_speed * scene.dt);
}

// Move the sails to the visitor's settings, whatever the wind does.
fn set_sails() {
    // The staysails and the boom go to the side that the yards of the main mast are turned for.
    ship.old_side = ship.side;
    var side = select(-1.0, 1.0, ship.side >= 0.0);
    if abs(scene.main_trim) > 0.03 {
        side = -sign(scene.main_trim);
    }
    ship.side = approach(ship.side, side, 0.5 * scene.dt);

    // Swing the boom out as the yards come square.
    let boom = ship.side * mix(1.0, 0.14, abs(scene.main_trim) / widest_trim);
    for (var i = 0u; i < spar_count; i++) {
        let spar = bodies[i];
        if spar.kind == 1u || spar.kind == 2u {
            // The higher yards turn a little further.
            let trim = select(scene.main_trim, scene.fore_trim, spar.kind == 1u);
            let goal = trim * abs(spar.turned) / 0.5585 - spar.turned;
            ship.angles[i] = approach(ship.angles[i], goal, trim_speed * scene.dt);
        } else if spar.kind == 3u {
            ship.angles[i] = approach(ship.angles[i], boom - spar.turned, 2.0 * trim_speed * scene.dt);
        }
    }

    ship.exchange = 0u;
    for (var i = 0u; i < sail_count; i++) {
        ship.old_hoisted[i] = ship.hoisted[i];
        ship.hoisted[i] = approach(ship.hoisted[i], scene.sails, furling_speed * scene.dt);
    }
}

// Returns the load of the water on the rudder. `share` is how much of the frame has passed.
fn rudder_load(hull: RigidState_3d, share: f32) -> RigidLoad_3d {
    // The first box lies at the stern. Only the part of the rudder under water does anything.
    let water = water_at(0u, rudder_place.y, share);
    let offset = quat_rotate(hull.pose.orientation, rudder_place);
    let depth = water.height - hull.pose.position.y - offset.y;
    let area = rudder_area * saturate(0.5 + depth / rudder_height);

    // The water pushes harder the further it has to turn, until the flow breaks away. The hull
    // ahead of the rudder takes out about half of any sideways flow.
    let moving = rigid_point_velocity_3d(hull.velocity, hull.spin, offset) - water.velocity;
    let through = quat_rotate(quat_conjugate(hull.pose.orientation), moving);
    let ahead = through.z;
    let drift = 0.5 * atan2(through.x, max(abs(ahead), 0.5)) * sign(ahead);
    let push = -0.5 * sea_density * area * 2.6 * sin(clamp(ship.rudder + drift, -0.6, 0.6)) * ahead * abs(ahead);
    return rigid_force_at_3d(offset, quat_rotate(hull.pose.orientation, vec3f(push, 0.0, 0.0)));
}

@compute @workgroup_size(1)
fn step_ship() {
    var hull = ship.now;
    if scene.frame == 0u {
        // Start afloat and already under way.
        var height = 0.0;
        for (var i = 0u; i < arrayLength(&parts); i++) {
            height += waters[i].end.height / f32(arrayLength(&parts));
        }
        hull.pose.position.y += height;
    }
    let bow = quat_rotate(hull.pose.orientation, vec3f(0.0, 0.0, 1.0));
    let heading = atan2(bow.x, bow.z);
    steer(heading, hull.spin.y, dot(hull.velocity, bow));

    // Pass on the whole push of the rig in the previous frame, even if this one is shorter.
    let rig = RigidLoad_3d(
        quat_rotate(hull.pose.orientation, ship.rig_load.force) / scene.dt,
        quat_rotate(hull.pose.orientation, ship.rig_load.torque) / scene.dt,
    );
    ship.rig_load = RigidLoad_3d();
    ship.before = hull;
    let steps = clamp(u32(ceil(scene.dt / longest_step)), 1u, 4u);
    for (var k = 0u; k < steps; k++) {
        let share = (f32(k) + 0.5) / f32(steps);
        var load = rigid_load_add_3d(rig, rudder_load(hull, share));

        // The hull slips ahead easily and resists drifting sideways, more so at speed.
        let ahead = abs(dot(hull.velocity, bow));
        let drag = vec3f(1.0, 1.0, 0.012);
        let damping = vec3f(0.06 + 0.035 * ahead, 1.0, 0.001);
        for (var i = 0u; i < arrayLength(&parts); i++) {
            let part = FloatingPart(parts[i].centre, parts[i].size, drag, damping);
            let water = water_at(i, part.centre.y, share);
            load = rigid_load_add_3d(load, floating_part_load(hull, part, water, sea_density, 9.81));
        }

        // The wind also pushes on the hull itself.
        let felt = vec3f(scene.wind.x, 0.0, scene.wind.y) - hull.velocity;
        load.force += 0.6 * 200.0 * length(felt) * felt;
        hull = rigid_step_3d(hull, hull_mass, load, earth_gravity, scene.dt / f32(steps));
    }
    ship.now = hull;
    if scene.frame == 0u {
        // Nothing on board should feel the first step.
        ship.before = hull;
    }
    set_sails();

    // Turn the rudder and the wheel that moves it. They have no weight of their own here.
    let axis = vec3f(bodies[rudder_body].turned, bodies[rudder_body].more);
    bodies[rudder_body].now.pose.orientation = quat_from_rotation_vector(-ship.rudder * axis);
    bodies[wheel_body].now.pose.orientation = quat_from_rotation_vector(vec3f(0.0, 0.0, -12.0 * ship.rudder));
}
