//! Simulate objects relative to a moving, turning carrier, such as a ship carrying rigging.
//!
//! Choose a point on the carrier as the origin and measure positions along its axes. Coordinates
//! stay small as the carrier travels, and fixed objects keep the same coordinates. Use
//! `MovingFrame_3d` to account for the motion you feel on board. Loose objects slide backwards as
//! the carrier speeds up and outwards as it turns.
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
//! For individual points, such as those on a sail, use the result of
//! `moving_frame_acceleration_3d` as the acceleration in
//! `gale_physics::dynamics::particle::particle_step_3d`. For wind, subtract the carrier's
//! velocity at the point and express the difference in the carrier's axes.
//!
//! ### Take several steps for each step of the carrier
//!
//! Reuse the same frame for every smaller step. Each uses the carrier's average acceleration and
//! its initial spin. Gravity and fixed loads keep their directions from the end of the carrier's
//! step. The error can be as large as the angle the carrier turns in one step.
//!
//! A ship rolling at 0.3 radians per second turns 0.005 radians per step at 60 steps per second.
//! Shorten the carrier's steps if it turns quickly.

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

/// Motion of the carrier expressed in its own axes. For a stationary carrier, set `gravity` and
/// leave the other fields zero.
public struct MovingFrame_3d {
    /// Gravity minus the acceleration of the frame's origin, in length units per second squared.
    /// Use the carrier's axes at the end of its step. This vector is zero in free fall.
    gravity: vec3f,
    /// Spin at the start of the carrier's step, in radians per second along its rotation axis, as
    /// in `gale_physics::dynamics::rigid_body::RigidState_3d`.
    spin: vec3f,
    /// Rate of change of `spin` in radians per second squared.
    spin_rate: vec3f,
}

/// Returns a frame centred on the carrier's centre of mass using its states `before` and `after`
/// one step.
///
/// Pass `gravity` in scene coordinates, in length units per second squared. Give the carrier's
/// step length `dt` in seconds. It must be positive.
@must_use
public fn moving_frame_3d(
    before: RigidState_3d,
    after: RigidState_3d,
    gravity: vec3f,
    dt: f32,
) -> MovingFrame_3d {
    // Express each spin in the carrier's axes at that instant. The rate takes the initial spin to
    // the final spin over one step.
    let start_spin = quat_rotate(quat_conjugate(before.pose.orientation), before.spin);
    let to_own = quat_conjugate(after.pose.orientation);
    return MovingFrame_3d(
        quat_rotate(to_own, gravity - (after.velocity - before.velocity) / dt),
        start_spin,
        (quat_rotate(to_own, after.spin) - start_spin) / dt,
    );
}

/// Returns a free point's acceleration relative to the frame, in length units per second squared.
/// Measure both `position` and `velocity` relative to the frame.
///
/// This includes gravity and the effects of the frame's motion. The term that depends on
/// `velocity` deflects the path sideways without changing speed. Applying it once per step adds a
/// small fraction of speed each step, about `2 * (length(frame.spin) * dt)^2` for short steps.
/// Light drag masks this gain. `moving_frame_rigid_step_3d` avoids it.
@must_use
public fn moving_frame_acceleration_3d(frame: MovingFrame_3d, position: vec3f, velocity: vec3f) -> vec3f {
    return resting_acceleration(frame, position) - 2.0 * cross(frame.spin, velocity);
}

/// Returns the body's state after `dt` seconds. Measure pose, velocity and spin relative to the
/// frame on input and output.
///
/// Use this as the moving-frame version of `gale_physics::dynamics::rigid_body::rigid_step_3d`.
/// Express `load` in the frame's axes. Leave out weight because `frame.gravity` supplies it. To
/// convert a scene load, use the orientation from the carrier's `after` state passed to
/// `moving_frame_3d`.
///
/// - Zero inverse mass keeps velocity relative to the frame constant. The body ignores forces and
///   frame acceleration.
/// - Zero inverse inertia keeps spin relative to the frame constant. The body ignores torques.
///
/// `dt` must be nonnegative. Apply the step limits in `gale_physics::dynamics::rigid_body` to
/// both the frame's spin and the sum of body and frame spins.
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

    // Include the frame's rotation only where the body can respond to forces or torques.
    // Otherwise keep the corresponding motion relative to the frame.
    let moves = body.inverse_mass > 0.0;
    let turns = any(body.inverse_inertia > vec3f(0.0));
    var start = state;
    if moves {
        start.velocity += cross(frame.spin, state.pose.position);
    }
    if turns {
        start.spin += frame.spin;
    }

    // Step in the starting axes. Rotate loads from the ending axes so a stationary body transmits
    // them unchanged.
    let ahead = quat_from_rotation_vector(dt * end_spin);
    let turned_load = RigidLoad_3d(quat_rotate(ahead, load.force), quat_rotate(ahead, load.torque));
    var next = rigid_step_3d(start, body, turned_load, quat_rotate(ahead, frame.gravity), dt);

    // Convert back to the frame's new axes and subtract its motion.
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

/// Returns the force and torque a body would exert if fixed to the frame. These include its
/// weight and resistance to the frame's motion. Both vectors use the frame's axes, with torque
/// about its origin.
///
/// Only the pose in `state` matters. Zero inverse mass and inertia mean the mass is unknown and
/// the result is zero.
///
/// If the carrier's mass already includes the bodies on board, subtract this load from each
/// body's actual load. Apply only the difference to the carrier. Pass the pose that the
/// carrier's mass assumes, not where the body has moved to since.
@must_use
public fn moving_frame_rigid_load_3d(state: RigidState_3d, body: RigidBody_3d, frame: MovingFrame_3d) -> RigidLoad_3d {
    // The reaction force equals mass times the acceleration the body would have if released.
    var load = RigidLoad_3d();
    if body.inverse_mass > 0.0 {
        let force = resting_acceleration(frame, state.pose.position) / body.inverse_mass;
        load = rigid_force_at_3d(state.pose.position, force);
    }

    // The frame feels the opposite of the torque needed to turn the body with it.
    if all(body.inverse_inertia > vec3f(0.0)) {
        let to_own = quat_conjugate(state.pose.orientation);
        let spin = quat_rotate(to_own, frame.spin);
        let own_torque = quat_rotate(to_own, frame.spin_rate) / body.inverse_inertia
            + cross(spin, spin / body.inverse_inertia);
        load.torque -= quat_rotate(state.pose.orientation, own_torque);
    }
    return load;
}

// Returns the acceleration a free point would have at this position with zero velocity relative
// to the frame.
fn resting_acceleration(frame: MovingFrame_3d, position: vec3f) -> vec3f {
    return frame.gravity - cross(frame.spin_rate, position) - cross(frame.spin, cross(frame.spin, position));
}
