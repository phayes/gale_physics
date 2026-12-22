//! Make boats, barrels and driftwood float, bob and tilt on moving water.
//!
//! Describe the object as a few boxes. Each step, find the height and velocity of the water at
//! every box, add up the loads and move the object:
//!
//! ```wesl
//! import gale_physics::effects::floating::{
//!     FloatingBody,
//!     FloatingLoad,
//!     FloatingPart,
//!     FloatingState,
//!     FloatingWater,
//!     floating_load_add,
//!     floating_part_load,
//!     floating_part_position,
//!     floating_step
//! };
//!
//! // A raft of 2 by 0.5 by 3 m that weighs 1200 kg, made of a left and a right half.
//! const raft = FloatingBody(1200.0, vec3f(925.0, 1300.0, 425.0));
//! const halves = array<FloatingPart, 2>(
//!     FloatingPart(vec3f(-0.5, 0.0, 0.0), vec3f(1.0, 0.5, 3.0), vec3f(1.0), vec3f(1.0)),
//!     FloatingPart(vec3f(0.5, 0.0, 0.0), vec3f(1.0, 0.5, 3.0), vec3f(1.0), vec3f(1.0)),
//! );
//!
//! // Replace this with the height and velocity of your own waves at `place`.
//! fn water_at(place: vec2f) -> FloatingWater {
//!     return FloatingWater(0.0, vec3f(0.0));
//! }
//!
//! // Water has 1000 kg per cubic metre.
//! fn move_raft(state: FloatingState, dt: f32) -> FloatingState {
//!     var load = FloatingLoad();
//!     for (var i = 0u; i < 2u; i++) {
//!         let water = water_at(floating_part_position(state, halves[i]).xz);
//!         load = floating_load_add(load, floating_part_load(state, halves[i], water, 1000.0, 9.81));
//!     }
//!     return floating_step(state, raft, load, 9.81, dt);
//! }
//! ```
//!
//! Start at rest with `FloatingState(position, vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0), vec3f(0.0))`.
//! To drive a boat, add a `FloatingLoad` for its engine and rudder, which
//! `floating_force_at` returns.
//!
//! Use metres, kilograms, seconds and radians. The y axis points up. The water isn't affected by
//! the object, and objects don't collide with each other.
//!
//! ### Choose the boxes
//!
//! An object only tilts with the waves if its boxes lie in different places. Use at least two
//! along and two across, and more along a long hull. Together, the boxes should have the volume
//! of the hull. The object floats if it weighs less than that much water.
//!
//! Drag acts at the centre of each box, so it doesn't slow an object that turns around a line
//! through all the centres. Damping does. Give every box some damping, or rocking may last
//! forever and even grow in waves.
//!
//! A boat rights itself when its centre of mass is low or its hull is wide. If it rolls over,
//! move the boxes up, which lowers the centre of mass, or spread them out.
//!
//! ### Choose the step
//!
//! Use a fixed step, such as 1/120 of a second. An object that bobs at `w` radians per
//! second needs a step well below `2 / w`. Beyond that it shoots out of the water. For an
//! upright object of mass `m` whose boxes cover an area `A` seen from above,
//! `w = sqrt(density * gravity * A / m)`. The raft above bobs at 7 radians per second, so
//! 1/120 s is safe. Rocking is usually up to twice as fast as bobbing. Light, flat objects
//! need the shortest steps.
//!
//! Drag and damping slow an object at a rate of about `drag * speed / (2 * length) + damping` per
//! second, where `length` is the side of the box along the movement. Keep `dt` times this rate
//! below 0.3, or drag can throw the object back. If the boxes could displace several times the
//! object's mass, the rate is that many times higher. Take care with thin plates that slam into the
//! water flat: at 6 m/s, a side of 1 cm has a rate of 300 per second.

import gale_physics::collision::surface::rigid_point_velocity_3d;
import nibe_gpu::transforms::quaternion::{quat_apply_rotation_vector, quat_rotate, quat_to_mat3};

/// Where a floating object is and how it moves.
public struct FloatingState {
    /// Position of the centre of mass in metres.
    position: vec3f,
    /// Unit quaternion that turns the object's own axes into the scene's. Start with
    /// `vec4f(0.0, 0.0, 0.0, 1.0)` for an upright object.
    orientation: vec4f,
    /// Velocity of the centre of mass in m/s.
    velocity: vec3f,
    /// Rotation in radians per second. The vector points along the axis of rotation in the scene.
    spin: vec3f,
}

/// How hard an object is to move and turn.
public struct FloatingBody {
    /// Mass in kg. Must be positive.
    mass: f32,
    /// Moment of inertia around the object's own x, y and z axes in kg m². Each must be positive.
    /// For a solid box of size `s`, use `mass / 12 * vec3f(s.y * s.y + s.z * s.z, s.x * s.x + s.z *
    /// s.z, s.x * s.x + s.y * s.y)`. A larger value makes the object tilt more slowly.
    inertia: vec3f,
}

/// One box of an object's hull.
public struct FloatingPart {
    /// Centre of the box in metres from the object's centre of mass, along the object's own axes.
    centre: vec3f,
    /// Lengths of the sides in metres along the object's own axes, each from 0.001 to 1000.
    size: vec3f,
    /// Resistance of the water to movement along each of the object's own axes. About 1 suits a
    /// blunt side, and 0.05 a sleek bow. Must be nonnegative.
    drag: vec3f,
    /// Share of the box's movement along each of the object's own axes that the water would stop
    /// per second, if the box had the weight of water. This calms bobbing and rocking. Must be
    /// nonnegative. Try 1, and 0.05 along the length of a boat, so that it glides.
    damping: vec3f,
}

/// The water at one place.
public struct FloatingWater {
    /// Height of the surface in metres.
    height: f32,
    /// Velocity of the water in m/s.
    velocity: vec3f,
}

/// A push and a twist on an object.
public struct FloatingLoad {
    /// Force in newtons.
    force: vec3f,
    /// Turning force around the centre of mass in N m, along the axes of the scene.
    torque: vec3f,
}

/// Returns the position of the centre of a box in the scene. Look up the water there.
@must_use
public fn floating_part_position(state: FloatingState, part: FloatingPart) -> vec3f {
    return state.position + quat_rotate(state.orientation, part.centre);
}

/// Returns the load of a `force` in newtons that acts at `offset`. Pass the offset in metres from
/// the centre of mass and the force along the scene's axes.
@must_use
public fn floating_force_at(offset: vec3f, force: vec3f) -> FloatingLoad {
    return FloatingLoad(force, cross(offset, force));
}

/// Returns the sum of two loads.
@must_use
public fn floating_load_add(a: FloatingLoad, b: FloatingLoad) -> FloatingLoad {
    return FloatingLoad(a.force + b.force, a.torque + b.torque);
}

/// Returns the load of the water on one box: buoyancy, drag and damping.
///
/// Pass the water at `floating_part_position`, its `density` in kg per cubic metre (about 1000)
/// and the acceleration of `gravity` in m/s², 9.81 on Earth. A box above the water has no load.
///
/// The surface counts as level across the box. Buoyancy is exact for a box with its sides
/// upright. For a tilted, partly submerged box it is an estimate, off by up to 5% of the lift of the
/// whole box. A single box that is half under water also rights itself too strongly: by half for a
/// box several times wider than tall, and by more for a narrower one, which can stay upright where a
/// real one would tip over. Build an object from several boxes across its width to avoid this.
@must_use
public fn floating_part_load(
    state: FloatingState,
    part: FloatingPart,
    water: FloatingWater,
    density: f32,
    gravity: f32,
) -> FloatingLoad {
    // Estimate the share of the box below the surface. The height of a tilted box counts as less
    // than that of its corners, because little of the box is near them. With this height, force
    // and torque belong to the same energy, so an object that bobs and tilts in calm water can't
    // create any.
    let axes = quat_to_mat3(state.orientation);
    let rising = vec3f(axes[0].y, axes[1].y, axes[2].y);
    let half_height = 0.5 * length(rising * part.size);
    let offset = axes * part.centre;
    let depth = water.height - state.position.y - offset.y;
    let submerged = saturate(0.5 + 0.5 * depth / half_height);
    if submerged == 0.0 {
        return FloatingLoad();
    }
    let displaced = density * part.size.x * part.size.y * part.size.z * submerged;

    // Buoyancy acts at the middle of the submerged share, below the centre of the box.
    let deeper = axes * (rising * part.size * part.size) * (0.25 * (submerged - 1.0) / half_height);
    let lift = floating_force_at(offset + deeper, vec3f(0.0, displaced * gravity, 0.0));

    // Resist movement through the water along each of the object's axes. Drag grows with the square
    // of the speed and the area of the side, and damping with the speed.
    let through = rigid_point_velocity_3d(state.velocity, state.spin, offset) - water.velocity;
    let own = through * axes;
    let rate = 0.5 * part.drag * abs(own) / part.size + part.damping;
    var load = floating_load_add(lift, floating_force_at(offset, axes * (-displaced * rate * own)));

    // The ends of a box move even when it turns around its centre. Add up their damping.
    let spread = part.size * part.size / 12.0;
    let turning = part.damping.zxy * spread.yzx + part.damping.yzx * spread.zxy;
    load.torque -= axes * (displaced * turning * (state.spin * axes));
    return load;
}

/// Returns the object after `dt` seconds under `load`, the sum of all loads except its weight.
/// `gravity` is the acceleration of gravity in m/s², positive for a downward pull.
///
/// Use short, fixed steps, and never negative ones. The module introduction explains how to choose
/// them. An object that turns by more than a quarter of a radian per step slowly gains or loses
/// energy.
@must_use
public fn floating_step(
    state: FloatingState,
    body: FloatingBody,
    load: FloatingLoad,
    gravity: f32,
    dt: f32,
) -> FloatingState {
    // Change the velocity first and move with the new one. This keeps bobbing from growing.
    var next = state;
    next.velocity += dt * (load.force / body.mass - vec3f(0.0, gravity, 0.0));
    next.position += dt * next.velocity;

    // Turn through the angular momentum. It stays the same without a load, even while the spin of
    // a tumbling object changes.
    let axes = quat_to_mat3(state.orientation);
    let momentum = axes * (body.inertia * (state.spin * axes)) + dt * load.torque;

    // Turn with the spin halfway through the step. The spin at the start would speed up a tumbling
    // object. Each round finds the halfway spin more exactly.
    var spin = spin_at(state.orientation, momentum, body);
    for (var i = 0u; i < 3u; i++) {
        spin = spin_at(quat_apply_rotation_vector(state.orientation, 0.5 * dt * spin), momentum, body);
    }
    next.orientation = quat_apply_rotation_vector(state.orientation, dt * spin);
    next.spin = spin_at(next.orientation, momentum, body);
    return next;
}

// Returns the spin of an object with this orientation and angular momentum.
fn spin_at(orientation: vec4f, momentum: vec3f, body: FloatingBody) -> vec3f {
    let axes = quat_to_mat3(orientation);
    return axes * ((momentum * axes) / body.inertia);
}
