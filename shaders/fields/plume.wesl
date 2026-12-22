//! Lift smoke, embers and leaves in the column of hot air above a fire.
//!
//! The air rises fastest on the centre line. Higher up, the column widens, slows and cools as it
//! mixes with the air around it. For every metre the air rises, the radius grows by 0.12 m.
//!
//! ```wesl
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//! import gale_physics::fields::plume::{Plume, plume_velocity};
//! import gale_physics::fields::wind::{Wind, wind_velocity};
//!
//! // Carry an ember on the wind and on the hot air above a campfire at `fire`.
//! fn drift(ember: ParticleState_3d, fire: vec3f, plume: Plume, wind: Wind, dt: f32) -> ParticleState_3d {
//!     let air = wind_velocity(ember.position, wind) + plume_velocity(ember.position - fire, plume);
//!     return particle_step_3d(ember, vec3f(0.0, -9.8, 0.0), air, 4.0, dt);
//! }
//! ```
//!
//! The speeds and temperatures follow measurements of air well above a fire. Close to the
//! flames they are only a rough estimate. The y axis points up.
//!
//! Use a radius from 0.001 to 100,000 length units. Sample at the centre of the fire or at
//! distances from 0.001 to 100,000 length units. Keep the length of `lean` below 1,000.

/// The shape and strength of a column of hot air.
public struct Plume {
    /// Divide the horizontal wind velocity (x, z) by `speed` to make the centre line follow
    /// air rising in that steady wind. Use zero for still air.
    lean: vec2f,
    /// Radius of the column at the fire, in length units. Must be positive. At this distance from
    /// the centre line, speed and heating have dropped to 37% of their values on the line.
    radius: f32,
    /// Upward air speed at the centre of the fire, in length units per second. Must be positive.
    /// About 2 to 4 m/s suits a campfire.
    speed: f32,
    /// Temperature rise above the surrounding air at the centre of the fire, in kelvin.
    /// Must be nonnegative. About 900 K suits a wood fire.
    heating: f32,
}

// Increase in radius per unit of height.
const widening = 0.12;

/// Returns the upward air velocity due to the fire, in length units per second. Even when
/// the column leans, the wind supplies all sideways motion. Add the result to the wind
/// velocity and pass the sum to a particle step as `medium_velocity`.
///
/// Set `offset` to the particle's position minus the centre of the fire. Below the fire the
/// result is zero.
@must_use
public fn plume_velocity(offset: vec3f, plume: Plume) -> vec3f {
    let share = column_share(offset, plume);
    return vec3f(0.0, plume.speed * pow(share.x, 1.0 / 3.0) * share.y, 0.0);
}

/// Returns the temperature rise due to the fire, in kelvin. Add it to the surrounding air
/// temperature before calling `ember_cool`.
///
/// Set `offset` to the position minus the centre of the fire. Below the fire the result is zero.
@must_use
public fn plume_heating(offset: vec3f, plume: Plume) -> f32 {
    let share = column_share(offset, plume);
    return plume.heating * pow(share.x, 5.0 / 3.0) * share.y;
}

// The first component is the base radius divided by the local radius. The second is the
// fraction of the centre line's speed and heating left here. It is zero below the base.
fn column_share(offset: vec3f, plume: Plume) -> vec2f {
    let height = max(offset.y, 0.0);
    let radius = plume.radius + widening * height;

    // As the radius grows by a factor g, the upward speed falls by a factor g^(1/3).
    // A steady wind then carries the air sideways by a distance proportional to g^(4/3) - 1.
    // Factor out height to avoid subtracting nearly equal values near the base.
    let u = pow(radius / plume.radius, 1.0 / 3.0);
    let drift = plume.lean * (0.75 * height * (u + 1.0 / (u * u + u + 1.0)));
    let away = (offset.xz - drift) / radius;
    return vec2f(plume.radius / radius, select(0.0, exp(-dot(away, away)), offset.y >= 0.0));
}
