//! Make boats, barrels and driftwood float, bob and tilt on moving water.
//!
//! Approximate the hull with boxes. At each step, sample the water height and velocity at
//! each box's centre. Add up the forces and the turning effects they produce, then call
//! `floating_step` once for the whole object.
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
//! To drive a boat, use `floating_force_at` for each push from the engine or rudder. Add
//! these loads to the water's load before calling `floating_step`.
//!
//! Use metres, kilograms, seconds and radians. The y axis points up. The water isn't affected by
//! the object, and objects don't collide with each other.
//!
//! ### Choose the boxes
//!
//! Spread the boxes out so waves can lift one end or side more than the other. Use at least
//! two boxes along the hull and two across it. Add more along a long hull. Match the total
//! volume of the boxes to the hull's volume. The object floats if it weighs less than that
//! volume of water.
//!
//! Drag acts at each box's centre. If all the centres lie on one line, drag can't slow
//! rotation around that line. Give every box some damping to keep the rocking from continuing
//! indefinitely or growing in waves.
//!
//! A wide hull and a low centre of mass help a boat return upright. If it rolls over, spread
//! the boxes farther apart or raise them relative to the centre of mass.
//!
//! ### Choose the step
//!
//! Start with a fixed step of 1/120 of a second. Light, flat objects need especially short
//! steps. Check both bobbing and resistance to motion.
//!
//! For bobbing at `w` radians per second, keep `dt` well below `2 / w` seconds. A longer step
//! can launch the object out of the water. For an upright object of mass `m` in kg, let `A`
//! be the area its boxes cover from above in m².
//! Estimate `w` as `sqrt(density * gravity * A / m)`. The raft above bobs at about 7 radians
//! per second, so 1/120 s is safe. Rocking is usually up to twice as fast.
//!
//! Estimate the slowing rate per second for each axis.
//! Use `drag * speed / (2 * length) + damping` with speed relative to the water in m/s and
//! box length along that axis in metres. If the boxes can displace several times the object's
//! mass in water, multiply the rate by that factor.
//!
//! Keep `dt` times the rate below 0.3. Otherwise drag can reverse the motion. Watch for thin
//! plates hitting the water flat. At 6 m/s, a 1 cm thickness and a drag coefficient of 1 give
//! a drag rate of 300 per second before the mass adjustment.

import gale_physics::collision::surface::rigid_point_velocity_3d;
import nibe_gpu::transforms::quaternion::{quat_apply_rotation_vector, quat_rotate, quat_to_mat3};

/// Where a floating object is and how it moves.
public struct FloatingState {
    /// Position of the centre of mass in metres.
    position: vec3f,
    /// Orientation as a unit quaternion. It rotates the object's local axes into the scene's
    /// axes. Start with `vec4f(0.0, 0.0, 0.0, 1.0)` for an upright object.
    orientation: vec4f,
    /// Velocity of the centre of mass in m/s.
    velocity: vec3f,
    /// The direction gives the rotation axis in the scene. The length gives the speed in
    /// radians per second.
    spin: vec3f,
}

/// How hard an object is to move and turn.
public struct FloatingBody {
    /// Mass in kg. Must be positive.
    mass: f32,
    /// Resistance to turning about each local axis, in kg m². Each moment of inertia must be
    /// positive. Larger values make the object harder to turn. For a uniform solid box,
    /// multiply `mass / 12` by the sum of the squares of the other two side lengths. For
    /// example, use `mass / 12 * (s.y * s.y + s.z * s.z)` for the x axis.
    inertia: vec3f,
}

/// One box of an object's hull.
public struct FloatingPart {
    /// Centre of the box in metres from the object's centre of mass, along the object's own axes.
    centre: vec3f,
    /// Lengths of the sides in metres along the object's own axes, each from 0.001 to 1000.
    size: vec3f,
    /// Drag coefficient along each local axis. Use nonnegative values. Try 1 for a blunt side
    /// and 0.05 for a streamlined bow.
    drag: vec3f,
    /// Damping rate per second along each local axis, assuming the box has the same density
    /// as water. Damping reduces bobbing and rocking. Use nonnegative values. Try 1 for most
    /// axes and 0.05 along a boat's length to let it glide.
    damping: vec3f,
}

/// Water conditions at the horizontal position of a box's centre.
public struct FloatingWater {
    /// Height of the surface in metres.
    height: f32,
    /// Velocity of the water in m/s.
    velocity: vec3f,
}

/// A force and its turning effect on the object, both in scene coordinates.
public struct FloatingLoad {
    /// Force in newtons.
    force: vec3f,
    /// Torque about the centre of mass in newton metres (N m).
    torque: vec3f,
}

/// Returns the box centre in scene coordinates, in metres. Sample the water at its x and z
/// coordinates.
@must_use
public fn floating_part_position(state: FloatingState, part: FloatingPart) -> vec3f {
    return state.position + quat_rotate(state.orientation, part.centre);
}

/// Returns the force and torque from a push at `offset`. Measure `offset` in metres from the
/// centre of mass to the point of application. Express both `offset` and `force` along the
/// scene's axes. Use newtons for `force`.
@must_use
public fn floating_force_at(offset: vec3f, force: vec3f) -> FloatingLoad {
    return FloatingLoad(force, cross(offset, force));
}

/// Returns the combined force and torque of two loads on the same object.
@must_use
public fn floating_load_add(a: FloatingLoad, b: FloatingLoad) -> FloatingLoad {
    return FloatingLoad(a.force + b.force, a.torque + b.torque);
}

/// Returns the force and torque the water exerts on one box. Buoyancy lifts the box. Drag and
/// damping resist motion relative to the water. A box above the water gets no load.
///
/// Sample `water` at `floating_part_position`. Pass the water's `density` in kg per cubic
/// metre (about 1000) and `gravity` in m/s² (9.81 on Earth).
///
/// The calculation treats the water as level across the box. Lift is exact for an upright
/// box. For a tilted box partly under water, the error can reach 5% of the lift when fully
/// submerged.
///
/// A single half-submerged box tends to return upright too strongly. For a box several times
/// wider than it is tall, the turning effect is about 50% too strong. A narrower box can stay
/// upright when it should tip over. Use several boxes across the hull to reduce this error.
@must_use
public fn floating_part_load(
    state: FloatingState,
    part: FloatingPart,
    water: FloatingWater,
    density: f32,
    gravity: f32,
) -> FloatingLoad {
    // Estimate the fraction under water. A tilted box has little volume near its highest and
    // lowest corners, so use a smaller effective height. Using this height for both lift and
    // torque keeps buoyancy from adding energy over a closed path in still water.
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

    // Apply lift at the estimated centre of the submerged volume.
    let deeper = axes * (rising * part.size * part.size) * (0.25 * (submerged - 1.0) / half_height);
    let lift = floating_force_at(offset + deeper, vec3f(0.0, displaced * gravity, 0.0));

    // Resolve motion relative to the water along the box's axes. Drag grows with the area
    // facing the flow and the square of speed. Damping grows in proportion to speed.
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

/// Returns the object's new position, orientation, velocity and spin after `dt` seconds.
/// Combine all loads except weight in `load`. The step applies gravity separately. Pass
/// `gravity` in m/s², positive for a downward pull.
///
/// Use short, fixed steps with `dt` at least 0. See the module introduction for how to choose
/// a step. Turning more than a quarter of a radian per step can cause a gradual gain or loss
/// of energy.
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

    // Update angular momentum from torque. Without torque, momentum stays constant even as a
    // tumbling object's spin changes.
    let axes = quat_to_mat3(state.orientation);
    let momentum = axes * (body.inertia * (state.spin * axes)) + dt * load.torque;

    // Refine the estimate of spin halfway through the step. Using the initial spin for the
    // entire step would speed up a tumbling object.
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
