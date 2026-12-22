//! Push particles away from an explosion, pull them towards a point or carry them
//! around an axis in a whirlwind.
//!
//! ```wesl
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//! import gale_physics::fields::force::{radial_acceleration, vortex_velocity};
//!
//! // Swirl the air around the y axis. Pull the leaf towards the origin to
//! // keep it from drifting out of the whirlwind.
//! fn whirl(leaf: ParticleState_3d, dt: f32) -> ParticleState_3d {
//!     let wind = vortex_velocity(leaf.position, vec3f(0.0, 1.0, 0.0), 8.0, 2.0);
//!     let pull = radial_acceleration(leaf.position, -5.0, 10.0);
//!     return particle_step_3d(leaf, pull + vec3f(0.0, -9.8, 0.0), wind, 3.0, dt);
//! }
//! ```

/// Returns acceleration towards or away from a centre in length units per second
/// squared. Subtract the centre from the particle's position to get `offset`. Use the
/// same length unit for `offset` and the positive `radius`.
///
/// Positive `strength` pushes out and negative `strength` pulls in. The acceleration
/// peaks at about 0.45 times `radius`, where its magnitude equals the magnitude of
/// `strength`.
///
/// Acceleration is zero at the centre and at or beyond `radius`. It changes smoothly
/// so particles cross the boundary and centre without a jolt.
@must_use
public fn radial_acceleration(offset: vec3f, strength: f32, radius: f32) -> vec3f {
    // For normalized distance x, x (1 - x^2)^2 peaks at 1 / sqrt(5). The peak is
    // 16 / (25 sqrt(5)), so multiply by its reciprocal.
    const scale = 3.493856215;
    let x = offset / radius;
    if any(abs(x) >= vec3f(1.0)) {
        return vec3f(0.0);
    }
    let fade = max(1.0 - dot(x, x), 0.0);
    return x * (strength * scale * fade * fade);
}

/// Returns the flow velocity around an axis in length units per second. Use it as
/// `medium_velocity` in a particle step.
///
/// Set `axis` to a unit vector along the spin axis. In right-handed coordinates
/// positive `speed` turns anticlockwise when the axis points towards you. Negative
/// values reverse the spin.
///
/// The flow is still on the axis and reaches its peak speed, `abs(speed)`, at distance
/// `radius`. Farther out the signed speed approaches `2 * speed * radius / distance`.
///
/// Measure `offset` from a nearby point on the axis to the particle. Distance from the
/// axis is accurate only to a few units in the last place (ULP) of the offset length.
/// Use a positive `radius` in the same length units and keep `offset` shorter than 2^60
/// times `radius`.
@must_use
public fn vortex_velocity(offset: vec3f, axis: vec3f, speed: f32, radius: f32) -> vec3f {
    // The cross product sets the direction for positive spin. Its length is the
    // distance from the axis.
    let around = cross(axis, offset) / radius;
    return around * (2.0 * speed) / (1.0 + dot(around, around));
}
