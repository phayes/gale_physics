//! Make boats, barrels and driftwood float, bob and tilt on moving water.
//!
//! Model the hull as a set of boxes. Take one step for the whole object.
//!
//! 1. Sample the water height and velocity at the horizontal position of each box's centre.
//! 2. Call `floating_part_load` for each box. Add the forces and their turning effects
//!    with `rigid_load_add_3d`.
//! 3. Pass the total to `rigid_step_3d` from `gale_physics::dynamics::rigid_body` once.
//!
//! This example splits a raft down the middle so a wave can lift one side more than the other.
//!
//! ```wesl
//! import gale_physics::dynamics::rigid_body::{
//!     RigidBody_3d,
//!     RigidLoad_3d,
//!     RigidState_3d,
//!     rigid_load_add_3d,
//!     rigid_point_position_3d,
//!     rigid_step_3d
//! };
//! import gale_physics::effects::floating::{FloatingPart, FloatingWater, floating_part_load};
//!
//! // The raft measures 2 by 0.5 by 3 m and has a mass of 1200 kg. Each box covers one side.
//! const raft = RigidBody_3d(1.0 / vec3f(925.0, 1300.0, 425.0), 1.0 / 1200.0);
//! const halves = array<FloatingPart, 2>(
//!     FloatingPart(vec3f(-0.5, 0.0, 0.0), vec3f(1.0, 0.5, 3.0), vec3f(1.0), vec3f(1.0)),
//!     FloatingPart(vec3f(0.5, 0.0, 0.0), vec3f(1.0, 0.5, 3.0), vec3f(1.0), vec3f(1.0)),
//! );
//!
//! // For waves, return the water height and velocity at `place` instead of still water.
//! fn water_at(place: vec2f) -> FloatingWater {
//!     return FloatingWater(0.0, vec3f(0.0));
//! }
//!
//! // Use a water density of 1000 kg per cubic metre.
//! fn move_raft(state: RigidState_3d, dt: f32) -> RigidState_3d {
//!     var load = RigidLoad_3d();
//!     for (var i = 0u; i < 2u; i++) {
//!         let water = water_at(rigid_point_position_3d(state.pose, halves[i].centre).xz);
//!         load = rigid_load_add_3d(load, floating_part_load(state, halves[i], water, 1000.0, 9.81));
//!     }
//!     return rigid_step_3d(state, raft, load, vec3f(0.0, -9.81, 0.0), dt);
//! }
//! ```
//!
//! To drive a boat, use `rigid_force_at_3d` for each force from the engine or rudder.
//! Give the offset from the boat's centre of mass to where the force acts so the boat
//! can turn as well as move. Add these loads to the water's load before calling
//! `rigid_step_3d`.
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
//! Start with a fixed step of 1/120 s. Light, flat objects need especially short steps.
//! Check both how fast the object bobs and how quickly the water slows it down.
//!
//! - For bobbing at `w` radians per second, keep `dt` well below `2 / w` seconds. A longer
//!   step can launch the object out of the water. For an upright object, estimate `w` as
//!   `sqrt(density * gravity * A / m)`. Use the object's mass `m` in kg and the area `A`
//!   its boxes cover when seen from above in m². The raft above bobs at about 7 radians
//!   per second, so 1/120 s is safe. Rocking is usually up to twice as fast.
//! - For each box axis, estimate how quickly the water slows the box along that axis.
//!   The rate per second is `drag * speed / (2 * length) + damping`. Use the speed relative
//!   to the water in m/s and the box length along that axis in metres. If the boxes can
//!   displace several times the object's mass in water, multiply the rate by that factor.
//!   Keep `dt` times the rate below 0.3 or drag can reverse the motion.
//!
//! Watch for thin plates hitting the water flat. At 6 m/s, a plate 1 cm thick with a drag
//! coefficient of 1 has a drag rate of 300 per second before the mass adjustment.

import gale_physics::collision::surface::rigid_point_velocity_3d;
import gale_physics::dynamics::rigid_body::{RigidLoad_3d, RigidState_3d, rigid_force_at_3d, rigid_load_add_3d};
import nibe_gpu::transforms::quaternion::quat_to_mat3;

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

/// Returns the force in newtons and torque in newton metres (N m) that water exerts on one
/// box. The torque describes how the water turns the object about its centre of mass.
///
/// Buoyancy lifts the box. Drag and damping resist motion relative to the water. A box
/// above the water receives no force or torque.
///
/// - Sample `water` at the x and z coordinates of
///   `rigid_point_position_3d(state.pose, part.centre)`.
/// - Give the water's `density` in kg per cubic metre, usually about 1000.
/// - Give `gravity` in m/s², about 9.81 on Earth.
///
/// The water surface is assumed level across the box. Lift is exact for an upright box.
/// For a tilted box partly under water, the error can reach 5% of the lift the same box
/// would get fully submerged.
///
/// A single half-submerged box tends to turn upright too strongly. For a box several times
/// wider than it is tall, this turning effect is about 50% too strong. A narrower box can
/// stay upright when it should tip over. Use several boxes across the hull to reduce the error.
@must_use
public fn floating_part_load(
    state: RigidState_3d,
    part: FloatingPart,
    water: FloatingWater,
    density: f32,
    gravity: f32,
) -> RigidLoad_3d {
    // Estimate the fraction under water. A tilted box has little volume near its highest and
    // lowest corners, so use a smaller effective height. Using this height for both lift and
    // torque keeps buoyancy from adding energy over a closed path in still water.
    let axes = quat_to_mat3(state.pose.orientation);
    let rising = vec3f(axes[0].y, axes[1].y, axes[2].y);
    let half_height = 0.5 * length(rising * part.size);
    let offset = axes * part.centre;
    let depth = water.height - state.pose.position.y - offset.y;
    let submerged = saturate(0.5 + 0.5 * depth / half_height);
    if submerged == 0.0 {
        return RigidLoad_3d();
    }
    let displaced = density * part.size.x * part.size.y * part.size.z * submerged;

    // Apply lift at the estimated centre of the submerged volume.
    let deeper = axes * (rising * part.size * part.size) * (0.25 * (submerged - 1.0) / half_height);
    let lift = rigid_force_at_3d(offset + deeper, vec3f(0.0, displaced * gravity, 0.0));

    // Resolve motion relative to the water along the box's axes. Drag grows with the area
    // facing the flow and the square of speed. Damping grows in proportion to speed.
    let through = rigid_point_velocity_3d(state.velocity, state.spin, offset) - water.velocity;
    let own = through * axes;
    let rate = 0.5 * part.drag * abs(own) / part.size + part.damping;
    var load = rigid_load_add_3d(lift, rigid_force_at_3d(offset, axes * (-displaced * rate * own)));

    // The ends of a box move even when it turns around its centre. Add up their damping.
    let spread = part.size * part.size / 12.0;
    let turning = part.damping.zxy * spread.yzx + part.damping.yzx * spread.zxy;
    load.torque -= axes * (displaced * turning * (state.spin * axes));
    return load;
}
