//! Damped springs that pull a point back to its rest position.

/// How a damped spring moves, independent of its mass.
public struct SpringParams {
    /// Undamped angular frequency in radians per second. A higher value gives
    /// a stiffer, faster spring.
    omega: f32,
    /// How quickly oscillation dies out. Below 1 the spring overshoots, at 1
    /// it settles fastest without overshooting, and above 1 it returns slowly.
    damping_ratio: f32,
}

/// Returns the frequency and damping ratio of a mass on a damped spring.
///
/// `stiffness` is the restoring force per unit of displacement, and `damping`
/// is the resisting force per unit of velocity. `stiffness` and `mass` must be
/// positive, and `damping` must be nonnegative.
@must_use
public fn spring_from_stiffness(stiffness: f32, damping: f32, mass: f32) -> SpringParams {
    let omega = sqrt(stiffness / mass);
    return SpringParams(omega, damping / (2.0 * mass * omega));
}
