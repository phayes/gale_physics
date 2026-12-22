//! Lift smoke, embers and leaves in the column of hot air above a fire.
//!
//! The air rises fastest on the centre line. Higher up, the column widens, slows and cools as it
//! mixes with the air around it. Its radius grows by 0.12 for each unit of height.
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
//! Keep the radius and the distances from the fire between 0.001 and 100,000 length units, or at
//! zero for a distance. Keep `lean` below 1,000.

/// The shape and strength of a column of hot air.
public struct Plume {
    /// Horizontal wind velocity (x, z) divided by `speed`. It makes the column lean, so that
    /// air rising along the centre line and drifting with that wind stays on it. Use zero
    /// for still air.
    lean: vec2f,
    /// Radius of the column at the fire, in length units. Must be positive. At this distance from
    /// the centre line, speed and heating have dropped to 37% of their values on the line.
    radius: f32,
    /// Upward air speed at the centre of the fire, in length units per second. Must be positive.
    /// About 2 to 4 m/s suits a campfire.
    speed: f32,
    /// How much hotter than the surrounding air the centre of the fire is, in kelvin. Must be
    /// nonnegative. About 900 K suits a wood fire.
    heating: f32,
}

// Growth of the column's radius for each unit of height.
const widening = 0.12;

/// Returns the velocity that the hot air adds to the wind, in length units per second. It always
/// points straight up. Add it to the wind velocity and pass the sum to a particle step as
/// `medium_velocity`.
///
/// Set `offset` to the particle's position minus the centre of the fire. Below the fire the
/// result is zero.
@must_use
public fn plume_velocity(offset: vec3f, plume: Plume) -> vec3f {
    let share = column_share(offset, plume);
    return vec3f(0.0, plume.speed * pow(share.x, 1.0 / 3.0) * share.y, 0.0);
}

/// Returns how much hotter the air is than its surroundings, in kelvin. Add the temperature of the
/// surrounding air to get the temperature of the air at `offset`.
///
/// Set `offset` to the position minus the centre of the fire. Below the fire the result is zero.
@must_use
public fn plume_heating(offset: vec3f, plume: Plume) -> f32 {
    let share = column_share(offset, plume);
    return plume.heating * pow(share.x, 5.0 / 3.0) * share.y;
}

// Returns the base radius divided by the radius at this height, then the fall-off away from the
// centre line, which is 0 below the base.
fn column_share(offset: vec3f, plume: Plume) -> vec2f {
    let height = max(offset.y, 0.0);
    let radius = plume.radius + widening * height;

    // Speed on the centre line falls as growth^(-1/3). Integrating the constant sideways wind
    // over the time the air takes to rise gives a drift proportional to (growth^(4/3) - 1). Factor
    // out the height, so that small drifts near the base stay accurate.
    let u = pow(radius / plume.radius, 1.0 / 3.0);
    let drift = plume.lean * (0.75 * height * (u + 1.0 / (u * u + u + 1.0)));
    let away = (offset.xz - drift) / radius;
    return vec2f(plume.radius / radius, select(0.0, exp(-dot(away, away)), offset.y >= 0.0));
}
