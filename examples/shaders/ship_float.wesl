//! Float the ship on the waves, steer her and tell her crew how to set the sails.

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
import nibe_gpu::math::consts::{pi, tau};
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_from_rotation_vector, quat_rotate};
import package::ocean_sample::water_between;
import package::ship_state::{
    bodies,
    earth_gravity,
    rudder_body,
    scene,
    sheet_count,
    sheets,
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

const density = 1000.0;
const longest_step = 1.0 / 120.0;

// The ship weighs 1614 tonnes with everything on board. She rolls more easily than she pitches.
const mass = 1.614e6;
const hull_mass = RigidBody_3d(1.0 / vec3f(2.4e8, 2.4e8, 3.7e7), 1.0 / mass);

// The middle of the rudder, and its area in square metres.
const rudder_place = vec3f(0.0, -1.6, -23.5);
const rudder_area = 10.0;

// The helmsman never steers closer to the wind than this angle.
const closest_to_wind = 1.2;

const widest_brace = 0.663;
const yard_speed = 0.1;

// Yards further ahead than this belong to the fore mast.
const fore_mast = 8.0;

// Share of a sail that the crew takes in per second.
const furling_speed = 0.15;

// Dispatch one workgroup.
@compute @workgroup_size(64)
fn sample_water(@builtin(local_invocation_index) i: u32) {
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
    let turn = second - first;
    return turn - tau * round(turn / tau);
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

// Turn the rudder. It works the other way round when the ship moves backwards.
fn steer(turn: f32, turning: f32, ahead: f32) {
    let wanted = clamp(1.6 * turn - 25.0 * turning, -0.6, 0.6);
    ship.rudder = approach(ship.rudder, select(wanted, -wanted, ahead < -0.2), 0.15 * scene.dt);
}

// Turn the yards, the gaff and the boom to suit the wind felt on board. `turn` is how far the
// ship still has to turn.
fn set_sails(turn: f32) {
    let hull = ship.now;
    // Measure the wind across the ship as if she lay upright.
    let bow = normalize(quat_rotate(hull.pose.orientation, vec3f(0.0, 0.0, 1.0)).xz);
    let still = scene.wind - hull.velocity.xz;
    let felt = vec3f(still.x * bow.y - still.y * bow.x, 0.0, dot(still, bow));
    let strength = max(length(felt.xz), 0.1);

    // Move the staysails and the boom across once the wind has clearly changed sides.
    ship.old_side = ship.side;
    if abs(felt.x) > 0.12 * strength {
        ship.side = approach(ship.side, -sign(felt.x), 0.25 * scene.dt);
    } else if abs(ship.side) < 1.0 {
        ship.side = approach(ship.side, select(-1.0, 1.0, ship.side >= 0.0), 0.25 * scene.dt);
    }

    // A yard works best halfway between square to the wind and square to the ship.
    let downwind = atan2(felt.x, felt.z);
    let brace = clamp(0.5 * downwind, -widest_brace, widest_brace);
    let off_bow = pi - abs(downwind);
    var boom = ship.side * clamp(0.6 * (off_bow - 0.96), 0.14, 1.0);

    // With the wind from ahead, let it push the bow round: set the yards of the fore mast
    // against the others and take the push off the stern.
    let is_caught = off_bow < 0.95 && abs(turn) > 0.1;
    let backed = select(widest_brace, -widest_brace, turn > 0.0);
    if is_caught {
        boom = ship.side;
    }
    for (var i = 0u; i < spar_count; i++) {
        let spar = bodies[i];
        if spar.kind == 1u {
            // The higher yards turn a little further.
            var wanted = brace;
            if is_caught {
                wanted = select(-backed, backed, spar.now.pose.position.z > fore_mast);
            }
            let goal = wanted * abs(spar.turned) / 0.5585 - spar.turned;
            ship.angles[i] = approach(ship.angles[i], goal, yard_speed * scene.dt);
        } else if spar.kind == 2u {
            ship.angles[i] = approach(ship.angles[i], boom - spar.turned, 2.0 * yard_speed * scene.dt);
        }
    }
}

// Returns the load of the water on the rudder.
fn rudder_load(hull: RigidState_3d) -> RigidLoad_3d {
    let offset = quat_rotate(hull.pose.orientation, rudder_place);
    let through = quat_rotate(quat_conjugate(hull.pose.orientation), rigid_point_velocity_3d(hull.velocity, hull.spin, offset));
    let ahead = through.z;
    let drift = atan2(through.x, max(abs(ahead), 0.5)) * sign(ahead);
    let push = -0.5 * density * rudder_area * 2.6 * sin(clamp(ship.rudder + drift, -0.6, 0.6)) * ahead * abs(ahead);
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
    let turn = turn_between(heading, direction_to_steer(heading));
    steer(turn, hull.spin.y, dot(hull.velocity, bow));

    // The load of the rig comes from the previous frame.
    let rig = RigidLoad_3d(
        quat_rotate(hull.pose.orientation, ship.rig_load.force),
        quat_rotate(hull.pose.orientation, ship.rig_load.torque),
    );
    ship.rig_load = RigidLoad_3d();
    ship.before = hull;
    let steps = clamp(u32(ceil(scene.dt / longest_step)), 1u, 4u);
    for (var k = 0u; k < steps; k++) {
        let share = (f32(k) + 0.5) / f32(steps);
        var load = rigid_load_add_3d(rig, rudder_load(hull));

        // The hull slips ahead easily and resists drifting sideways, more so at speed.
        let ahead = abs(dot(hull.velocity, bow));
        let drag = vec3f(1.0, 1.0, 0.012);
        let damping = vec3f(0.12 + 0.05 * ahead, 1.0, 0.001);
        for (var i = 0u; i < arrayLength(&parts); i++) {
            // The motion of a wave fades with depth.
            let calmer = exp(0.15 * min(parts[i].centre.y, 0.0));
            let water = FloatingWater(
                mix(waters[i].start.height, waters[i].end.height, share),
                calmer * mix(waters[i].start.velocity, waters[i].end.velocity, share),
            );
            let part = FloatingPart(parts[i].centre, parts[i].size, drag, damping);
            load = rigid_load_add_3d(load, floating_part_load(hull, part, water, density, 9.81));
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
    set_sails(turn);

    // Take in the sails that this wind or the coming one is too strong for, and set the others.
    let strength = max(length(scene.wind), scene.coming_wind);
    for (var i = 0u; i < sheet_count; i++) {
        let sheet = sheets[i];
        let excess = smoothstep(sheet.strongest_wind, sheet.strongest_wind + 1.0, strength);
        ship.hoisted[i] = approach(ship.hoisted[i], mix(1.0, sheet.least_set, excess), furling_speed * scene.dt);
    }

    // Turn the rudder and the wheel that moves it. They have no weight of their own here.
    let axis = vec3f(bodies[rudder_body].turned, bodies[rudder_body].more);
    bodies[rudder_body].now.pose.orientation = quat_from_rotation_vector(-ship.rudder * axis);
    bodies[wheel_body].now.pose.orientation = quat_from_rotation_vector(vec3f(0.0, 0.0, -12.0 * ship.rudder));
}
