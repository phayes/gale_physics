//! Float the ship on the waves and respond to the steering and sail controls.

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

// One box representing part of the hull, in ship coordinates.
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

// The loaded ship has a mass of 1614 tonnes. It rolls from side to side more easily than it
// tips fore and aft.
const mass = 1.614e6;
const hull_mass = RigidBody_3d(1.0 / vec3f(2.4e8, 2.4e8, 3.7e7), 1.0 / mass);

// Rudder centre and height in metres, and area in square metres. The oversized rudder helps
// the ship turn quickly in the demo.
const rudder_place = vec3f(0.0, -1.6, -23.5);
const rudder_height = 5.0;
const rudder_area = 40.0;

// Maximum rudder angle in radians and turning rate in radians per second.
const widest_rudder = 0.61;
const rudder_speed = 0.15;

// Minimum angle in radians between the automatic course and the direction into the wind.
const closest_to_wind = 1.2;

// The yards are the poles that carry the square sails. Limit their angle in radians and their
// turning rate in radians per second.
const widest_trim = 0.663;
const trim_speed = 0.2;

// Fraction of a sail that still shows when it is fully taken in, as a roll along its yard.
const least_sail = 0.03;

// Fraction of a sail the crew can raise or gather in per second.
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

// Return water height and velocity at a hull box. `share` runs from 0 at the start of the
// frame to 1 at the end. Wave motion weakens with depth. Give `height` in ship coordinates.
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

// Return the target heading in radians. If the chosen course points too far into the wind,
// steer as close as allowed on the current side of the wind.
fn direction_to_steer(heading: f32) -> f32 {
    let windward = atan2(-scene.wind.x, -scene.wind.y);
    var goal = ship.course;
    if length(scene.wind) > 0.5 && abs(turn_between(windward, goal)) < closest_to_wind {
        goal = windward + select(-closest_to_wind, closest_to_wind, turn_between(windward, heading) >= 0.0);
    }
    return goal;
}

// Follow the rudder control unless automatic steering is on.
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

// Adjust the sails to match the controls, independent of wind direction.
fn set_sails() {
    // Use the main yard angle to choose which side carries the triangular sails and the boom.
    ship.old_side = ship.side;
    var side = select(-1.0, 1.0, ship.side >= 0.0);
    if abs(scene.main_trim) > 0.03 {
        side = -sign(scene.main_trim);
    }
    ship.side = approach(ship.side, side, 0.5 * scene.dt);

    // Swing the boom out as the yards turn across the ship.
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
        ship.hoisted[i] = approach(ship.hoisted[i], max(scene.sails, least_sail), furling_speed * scene.dt);
    }
}

// Return the water's force and torque on the rudder at fraction `share` of the frame.
fn rudder_load(hull: RigidState_3d, share: f32) -> RigidLoad_3d {
    // Sample the stern box and apply pressure only to the submerged area.
    let water = water_at(0u, rudder_place.y, share);
    let offset = quat_rotate(hull.pose.orientation, rudder_place);
    let depth = water.height - hull.pose.position.y - offset.y;
    let area = rudder_area * saturate(0.5 + depth / rudder_height);

    // Halve the drift angle to account for the hull sheltering the rudder. Limit the force
    // once the water stops following the rudder's surface.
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

    // Spread the rig's previous impulse over this frame, even if its duration changed.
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
        // Use the same starting and ending pose so the rig feels no sudden change at startup.
        ship.before = hull;
    }
    set_sails();

    // Rotate the rudder and wheel for display. Neither contributes mass.
    bodies[rudder_body].now.pose.orientation = quat_from_rotation_vector(-ship.rudder * bodies[rudder_body].end);
    bodies[wheel_body].now.pose.orientation = quat_from_rotation_vector(vec3f(0.0, 0.0, -12.0 * ship.rudder));
}
