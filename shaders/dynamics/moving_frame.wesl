//! Simulate things carried by something that moves and turns, such as the rigging of a ship.
//!
//! Measure positions from a point on the carrier and along its axes. This keeps the numbers
//! small wherever the carrier travels, and anything fixed to it stays still. In return,
//! everything on board feels the carrier's motion: loose objects are thrown back when it
//! speeds up and outwards when it turns. A `MovingFrame_3d` holds what is needed to work
//! that out.
//!
//! ```wesl
//! import gale_physics::dynamics::moving_frame::{moving_frame_3d, moving_frame_rigid_step_3d};
//! import gale_physics::dynamics::rigid_body::{RigidBody_3d, RigidLoad_3d, RigidState_3d};
//!
//! // Slide a crate about in a ship's hold. The crate's state is measured from the ship's
//! // centre of mass, along the ship's axes. The ship has just moved from `before` to `after`.
//! fn slide(
//!     crate_state: RigidState_3d,
//!     crate_body: RigidBody_3d,
//!     before: RigidState_3d,
//!     after: RigidState_3d,
//!     dt: f32,
//! ) -> RigidState_3d {
//!     let frame = moving_frame_3d(before, after, vec3f(0.0, -9.81, 0.0), dt);
//!     return moving_frame_rigid_step_3d(crate_state, crate_body, RigidLoad_3d(), frame, dt);
//! }
//! ```
//!
//! For points, such as those of a sail, pass `moving_frame_acceleration_3d` as the
//! acceleration of a step such as `gale_physics::dynamics::particle::particle_step_3d`. Turn
//! the wind into the frame too: subtract the carrier's velocity at that place.
//!
//! ### Take several steps for each step of the carrier
//!
//! Use the same frame for all of them. Things on board then feel the average acceleration
//! during the carrier's step, and the spin from its start. Gravity and fixed loads keep the
//! direction from the end of the carrier's step, so they are off by up to the angle that the
//! carrier turns in one step. For a ship that rolls at 0.3 radians per second with 60 steps per
//! second, that is 0.005 radians. If the carrier turns fast, give it shorter steps.

import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidState_3d,
    rigid_force_at_3d,
    rigid_step_3d
};
import nibe_gpu::transforms::quaternion::{
    quat_conjugate,
    quat_from_rotation_vector,
    quat_mul,
    quat_normalize,
    quat_rotate
};

/// How a carrier moves, as felt on board. Give all vectors along the carrier's own axes.
/// For a carrier at rest, set `gravity` and leave the rest zero.
public struct MovingFrame_3d {
    /// Gravity minus the acceleration of the frame's origin, in length units per second
    /// squared. In free fall it is zero. Use the direction of the carrier's axes at the end of
    /// its step.
    gravity: vec3f,
    /// The carrier's spin at the start of its step, in radians per second. It points along the rotation axis, as in
    /// `gale_physics::dynamics::rigid_body::RigidState_3d`.
    spin: vec3f,
    /// How fast `spin` changes, in radians per second squared.
    spin_rate: vec3f,
}

/// Returns the motion felt on board a carrier that moved from `before` to `after` in `dt`
/// seconds. The origin of the frame is the carrier's centre of mass.
///
/// Give `gravity` along the scene's axes in length units per second squared. `dt` is the
/// length of the carrier's step in seconds and must be positive.
@must_use
public fn moving_frame_3d(
    before: RigidState_3d,
    after: RigidState_3d,
    gravity: vec3f,
    dt: f32,
) -> MovingFrame_3d {
    // Give the spin at the start. `spin_rate` then leads to the spin at the end.
    let start_spin = quat_rotate(quat_conjugate(before.pose.orientation), before.spin);
    let to_own = quat_conjugate(after.pose.orientation);
    return MovingFrame_3d(
        quat_rotate(to_own, gravity - (after.velocity - before.velocity) / dt),
        start_spin,
        (quat_rotate(to_own, after.spin) - start_spin) / dt,
    );
}

/// Returns the acceleration of a free point as seen from the frame, in length units per
/// second squared. Give its position and velocity relative to the frame.
///
/// Includes gravity and everything the frame's motion adds. The part that depends on
/// `velocity` turns the point's path sideways without changing its speed. Applied once per
/// step, it adds a little speed: a fraction of `2 * (length(frame.spin) * dt)^2` per step.
/// Light drag hides this. `moving_frame_rigid_step_3d` avoids it.
@must_use
public fn moving_frame_acceleration_3d(frame: MovingFrame_3d, position: vec3f, velocity: vec3f) -> vec3f {
    return resting_acceleration(frame, position) - 2.0 * cross(frame.spin, velocity);
}

/// Returns a body's state after `dt` seconds, with its pose, velocity and spin all relative
/// to the frame.
///
/// This is `gale_physics::dynamics::rigid_body::rigid_step_3d` for a moving frame. Give
/// `load` along the frame's axes and leave out weight, which `frame.gravity` provides. To turn
/// a load from the scene into the frame, use the carrier's orientation in the `after` state that
/// you gave to `moving_frame_3d`.
///
/// - With zero inverse mass, the body ignores forces and the frame's acceleration. It keeps
///   its velocity relative to the frame.
/// - With zero inverse inertia, it ignores torques and keeps its spin relative to the frame.
///
/// `dt` must be nonnegative. The step limits of `gale_physics::dynamics::rigid_body` apply
/// to the body's spin plus the frame's, and also to the frame's spin alone.
@must_use
public fn moving_frame_rigid_step_3d(
    state: RigidState_3d,
    body: RigidBody_3d,
    load: RigidLoad_3d,
    frame: MovingFrame_3d,
    dt: f32,
) -> RigidState_3d {
    let end_spin = frame.spin + dt * frame.spin_rate;
    if all(frame.spin == vec3f(0.0)) && all(end_spin == vec3f(0.0)) {
        return rigid_step_3d(state, body, load, frame.gravity, dt);
    }

    // Take the motion as seen from outside. What cannot be pushed or turned keeps its motion
    // as seen from the frame.
    let moves = body.inverse_mass > 0.0;
    let turns = any(body.inverse_inertia > vec3f(0.0));
    var start = state;
    if moves {
        start.velocity += cross(frame.spin, state.pose.position);
    }
    if turns {
        start.spin += frame.spin;
    }

    // Step along the axes that the frame has at the start. The loads are given along those at
    // the end, so that a body at rest passes them on unchanged.
    let ahead = quat_from_rotation_vector(dt * end_spin);
    let turned_load = RigidLoad_3d(quat_rotate(ahead, load.force), quat_rotate(ahead, load.torque));
    var next = rigid_step_3d(start, body, turned_load, quat_rotate(ahead, frame.gravity), dt);

    // Look at the result from the frame again, which has turned in the meantime.
    let back = quat_conjugate(ahead);
    if moves {
        next.pose.position = quat_rotate(back, next.pose.position);
        next.velocity = quat_rotate(back, next.velocity) - cross(end_spin, next.pose.position);
    }
    if turns {
        next.pose.orientation = quat_normalize(quat_mul(back, next.pose.orientation));
        next.spin = quat_rotate(back, next.spin - end_spin);
    }
    return next;
}

/// Returns the load that a body fixed to the frame puts on it: its weight and its
/// resistance to the frame's motion. The torque is about the frame's origin, and both
/// vectors are along the frame's axes.
///
/// Only the pose in `state` matters. A body with zero inverse mass and inertia has an
/// unknown mass and gives zero.
///
/// Use this when a carrier's mass already includes the things on board. Subtract this load
/// from the one they really put on it, and only the difference acts on the carrier.
@must_use
public fn moving_frame_rigid_load_3d(state: RigidState_3d, body: RigidBody_3d, frame: MovingFrame_3d) -> RigidLoad_3d {
    // The body pushes back with its mass times the acceleration it would have if it were free.
    var load = RigidLoad_3d();
    if body.inverse_mass > 0.0 {
        let force = resting_acceleration(frame, state.pose.position) / body.inverse_mass;
        load = rigid_force_at_3d(state.pose.position, force);
    }

    // Turning the body along with the frame takes a torque. The frame feels the opposite.
    if all(body.inverse_inertia > vec3f(0.0)) {
        let to_own = quat_conjugate(state.pose.orientation);
        let spin = quat_rotate(to_own, frame.spin);
        let own_torque = quat_rotate(to_own, frame.spin_rate) / body.inverse_inertia
            + cross(spin, spin / body.inverse_inertia);
        load.torque -= quat_rotate(state.pose.orientation, own_torque);
    }
    return load;
}

// Returns the acceleration of a free point that is momentarily at rest in the frame.
fn resting_acceleration(frame: MovingFrame_3d, position: vec3f) -> vec3f {
    return frame.gravity - cross(frame.spin_rate, position) - cross(frame.spin, cross(frame.spin, position));
}
