import gale_physics::dynamics::spring::spring_from_stiffness;

// k = 18, c = 6, m = 2: omega = sqrt(9) = 3 and zeta = 6 / (2 * 2 * 3) = 0.5.
@expects(vec2(true))
fn test_spring_from_stiffness_uses_mass() -> vec2<bool> {
    let spring = spring_from_stiffness(18.0, 6.0, 2.0);
    return vec2(abs(spring.omega - 3.0) <= 1e-6, abs(spring.damping_ratio - 0.5) <= 1e-6);
}
