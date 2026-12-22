//! Move particles through air or water under acceleration and drag.
//!
//! Linear drag pulls a particle's velocity towards that of its surroundings. Each step
//! uses the exact solution for constant acceleration, medium velocity and drag rate.
//! With positive drag the velocity approaches its steady value without oscillating,
//! even for strong drag or long steps.
//!
//! ```wesl
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//!
//! // After 0.5 s the dust closes about 63% of the gap to terminal velocity.
//! fn drift(dust: ParticleState_3d, wind: vec3f, dt: f32) -> ParticleState_3d {
//!     return particle_step_3d(dust, vec3f(0.0, -9.8, 0.0), wind, 2.0, dt);
//! }
//! ```
//!
//! ### Units and limits
//!
//! Use seconds for time and one length unit throughout.
//!
//! Typical scenes are well within these limits.
//! Keep `drag_rate * dt` below 2^120. All positions, velocities and velocity changes
//! must also stay below 2^120 in magnitude. Check `acceleration * dt` and, for positive
//! drag, `acceleration / drag_rate`.
//!
//! When `drag_rate * dt` exceeds about 87, the result may equal the steady (terminal)
//! velocity exactly, regardless of the starting velocity.

/// A 2D particle's state at one instant.
public struct ParticleState_2d {
    /// Location in the scene's length units.
    position: vec2f,
    /// Rate of change of position in length units per second.
    velocity: vec2f,
}

/// A 3D particle's state at one instant.
public struct ParticleState_3d {
    /// Location in the scene's length units.
    position: vec3f,
    /// Rate of change of position in length units per second.
    velocity: vec3f,
}

// Let s run from 0 to 1 over the step. The integral of exp(-z s) gives `first`.
// Integrating the running integral again gives `second`.
struct DecayIntegrals {
    first: f32,
    second: f32,
}

// Computes both integrals for 0 ≤ z ≤ 0.5 without subtracting nearly equal values.
fn decay_integrals(z: f32) -> DecayIntegrals {
    // Evaluate second = 1/2! - z/3! + z^2/4! - ... with Horner's rule.
    // The first omitted term, z^8/10!, is below 2^-29.
    var second = 1.0 / 362880.0;
    second = 1.0 / 40320.0 - z * second;
    second = 1.0 / 5040.0 - z * second;
    second = 1.0 / 720.0 - z * second;
    second = 1.0 / 120.0 - z * second;
    second = 1.0 / 24.0 - z * second;
    second = 1.0 / 6.0 - z * second;
    second = 0.5 - z * second;
    return DecayIntegrals(1.0 - z * second, second);
}

// Returns the displacement in the position field and the final velocity in the velocity
// field.
fn travel_2d(
    velocity: vec2f,
    acceleration: vec2f,
    medium_velocity: vec2f,
    drag_rate: f32,
    dt: f32,
) -> ParticleState_2d {
    let z = drag_rate * dt;
    if z <= 0.5 {
        let change = acceleration * dt - z * (velocity - medium_velocity);
        let decay = decay_integrals(z);
        return ParticleState_2d((velocity + change * decay.second) * dt, velocity + change * decay.first);
    }

    // Under strong drag, track the shrinking difference from terminal velocity.
    let terminal = medium_velocity + acceleration / drag_rate;
    let excess = velocity - terminal;
    let decay = exp(-z);
    return ParticleState_2d(terminal * dt + excess * ((1.0 - decay) / drag_rate), terminal + excess * decay);
}

// Returns the displacement in the position field and the final velocity in the velocity
// field.
fn travel_3d(
    velocity: vec3f,
    acceleration: vec3f,
    medium_velocity: vec3f,
    drag_rate: f32,
    dt: f32,
) -> ParticleState_3d {
    let z = drag_rate * dt;
    if z <= 0.5 {
        let change = acceleration * dt - z * (velocity - medium_velocity);
        let decay = decay_integrals(z);
        return ParticleState_3d((velocity + change * decay.second) * dt, velocity + change * decay.first);
    }

    // Under strong drag, track the shrinking difference from terminal velocity.
    let terminal = medium_velocity + acceleration / drag_rate;
    let excess = velocity - terminal;
    let decay = exp(-z);
    return ParticleState_3d(terminal * dt + excess * ((1.0 - decay) / drag_rate), terminal + excess * decay);
}

/// Returns the particle's position and velocity after `dt` seconds of constant
/// acceleration and linear drag. Each axis evolves independently.
///
/// Pass external `acceleration` in length units per second squared and the surrounding
/// air or water's `medium_velocity` in length units per second.
///
/// `drag_rate` is a nonnegative rate per second. At zero the particle follows the usual
/// parabolic path under constant acceleration. At a positive rate the velocity
/// approaches `medium_velocity + acceleration / drag_rate`. Every `1 / drag_rate`
/// seconds the remaining difference falls to 1/e of its previous value (about 37%).
///
/// `dt` must be nonnegative. Zero returns `state`. Splitting a step gives the same
/// result up to rounding if acceleration, medium velocity and drag rate stay fixed.
@must_use
public fn particle_step_2d(
    state: ParticleState_2d,
    acceleration: vec2f,
    medium_velocity: vec2f,
    drag_rate: f32,
    dt: f32,
) -> ParticleState_2d {
    let travel = travel_2d(state.velocity, acceleration, medium_velocity, drag_rate, dt);
    return ParticleState_2d(state.position + travel.position, travel.velocity);
}

/// Returns the particle's position and velocity after `dt` seconds of constant
/// acceleration and linear drag. Each axis evolves independently.
///
/// Pass external `acceleration` in length units per second squared and the surrounding
/// air or water's `medium_velocity` in length units per second.
///
/// `drag_rate` is a nonnegative rate per second. At zero the particle follows the usual
/// parabolic path under constant acceleration. At a positive rate the velocity
/// approaches `medium_velocity + acceleration / drag_rate`. Every `1 / drag_rate`
/// seconds the remaining difference falls to 1/e of its previous value (about 37%).
///
/// `dt` must be nonnegative. Zero returns `state`. Splitting a step gives the same
/// result up to rounding if acceleration, medium velocity and drag rate stay fixed.
@must_use
public fn particle_step_3d(
    state: ParticleState_3d,
    acceleration: vec3f,
    medium_velocity: vec3f,
    drag_rate: f32,
    dt: f32,
) -> ParticleState_3d {
    let travel = travel_3d(state.velocity, acceleration, medium_velocity, drag_rate, dt);
    return ParticleState_3d(state.position + travel.position, travel.velocity);
}

/// Returns the position and velocity of a thin plate after `dt` seconds of constant
/// acceleration and drag. Use this for leaves or sheets of paper. Greater resistance
/// broadside than edge on makes a tilted plate glide sideways as it falls.
///
/// Pass a unit vector perpendicular to either face as `normal`. The orientation stays
/// fixed during the step. Either face gives the same motion. A zero normal returns
/// `state`.
///
/// Set `normal_rate` for motion perpendicular to the plate and `tangent_rate` for
/// motion along it. Both are nonnegative rates per second. The other inputs follow
/// `particle_step_3d`. Equal rates give the same result as that function up to
/// rounding.
///
/// Rounding can shift the normal's direction by a few units in the last place (ULP). A
/// small part of the acceleration can then experience the other drag rate. This matters
/// most for very different rates and very long steps. In addition to the module limits,
/// keep the length of `acceleration * dt * dt` below 2^120.
///
/// `dt` must be nonnegative. Zero returns `state` up to this rounding.
@must_use
public fn plate_step(
    state: ParticleState_3d,
    acceleration: vec3f,
    medium_velocity: vec3f,
    normal: vec3f,
    normal_rate: f32,
    tangent_rate: f32,
    dt: f32,
) -> ParticleState_3d {
    if all(normal == vec3f(0.0)) {
        return state;
    }

    // Project each vector onto the plate. The double cross product leaves very little
    // residue for vectors parallel to the normal.
    let velocity_t = cross(normal, cross(state.velocity, normal));
    let acceleration_t = cross(normal, cross(acceleration, normal));
    let medium_t = cross(normal, cross(medium_velocity, normal));

    // Apply each drag rate separately to the motion in its direction.
    let along = travel_3d(velocity_t, acceleration_t, medium_t, tangent_rate, dt);
    let across = travel_3d(
        state.velocity - velocity_t,
        acceleration - acceleration_t,
        medium_velocity - medium_t,
        normal_rate,
        dt,
    );

    // Combine the displacements before adding the starting position so large opposing
    // terms can cancel.
    return ParticleState_3d(
        state.position + (across.position + along.position),
        across.velocity + along.velocity,
    );
}
