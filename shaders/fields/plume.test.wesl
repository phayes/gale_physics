// A separate double-precision calculation uses radius r = 0.5 + 0.12 y at height y.
// On the centre line, speed is 3 (0.5 / r)^(1/3) and heating is 900 (0.5 / r)^(5/3).
// At horizontal distance d from that line, multiply both by exp(-(d / r)^2).

import gale_physics::fields::plume::{Plume, plume_heating, plume_velocity};

const upright = Plume(vec2f(0.0), 0.5, 3.0, 900.0);
const leaning = Plume(vec2f(0.5, -0.2), 0.5, 3.0, 900.0);

// At height 2 the radius is 0.74. The point lies 0.5 from the centre line.
@expects(vec4(true))
fn test_plume_reference() -> vec4<bool> {
    let point = vec3f(0.3, 2.0, -0.4);
    let velocity = plume_velocity(point, upright);
    return vec4(
        abs(velocity.y - 1.66761419) < 1e-5,
        all(velocity.xz == vec2f(0.0)),
        abs(plume_heating(point, upright) - 296.620536) < 2e-3,
        abs(plume_velocity(vec3f(0.0), upright).y - 3.0) < 1e-6,
    );
}

// The centre line of the leaning column has moved by (1.0728339, -0.4291336) at height 2.
@expects(vec2(true))
fn test_plume_lean() -> vec2<bool> {
    let point = vec3f(1.2, 2.0, 0.1);
    return vec2(
        abs(plume_velocity(point, leaning).y - 1.53282228) < 1e-5,
        abs(plume_heating(point, leaning) - 272.644939) < 2e-3,
    );
}

// Use a lean of 1e7, beyond the supported range, to expose rounding near the base.
// At height 1e-7 the centre has moved 1 unit sideways but the radius still rounds to 1.
@expects(true)
fn test_plume_small_height() -> bool {
    return abs(plume_heating(vec3f(1.0, 1e-7, 0.0), Plume(vec2f(1e7, 0.0), 1.0, 3.0, 900.0)) - 900.0) < 1e-2;
}

// Probe closer than the documented minimum distance. Just above the base the column
// is nearly at full strength. Just below it both speed and heating are zero.
@expects(vec4(true))
fn test_plume_base() -> vec4<bool> {
    return vec4(
        plume_velocity(vec3f(0.0, 1e-4, 0.0), upright).y > 2.99,
        all(plume_velocity(vec3f(0.0, -1e-4, 0.0), upright) == vec3f(0.0)),
        plume_heating(vec3f(0.0, 1e-4, 0.0), upright) > 899.0,
        plume_heating(vec3f(0.0, -1e-4, 0.0), upright) == 0.0,
    );
}

// Follow air in a steady wind of 3 * (0.5, -0.2) = (1.5, -0.6) m/s for 3 seconds.
// Integrating the upward speed 3 (0.5 / r)^(1/3) along the centre line gives a height
// of 7.3522743 m. The midpoint steps should follow that line to a point where an
// upright column would add less than 0.01 m/s of upward speed.
@expects(vec3(true))
fn test_plume_centre_line_follows_wind() -> vec3<bool> {
    const wind = vec3f(1.5, 0.0, -0.6);
    const dt = 0.01;
    var place = vec3f(0.0);
    for (var i = 0u; i < 300u; i++) {
        let half_way = place + 0.5 * dt * (wind + plume_velocity(place, leaning));
        place += dt * (wind + plume_velocity(half_way, leaning));
    }
    let centre_speed = 3.0 * pow(0.5 / (0.5 + 0.12 * place.y), 1.0 / 3.0);
    return vec3(
        abs(place.y - 7.3522743) < 1e-3,
        abs(plume_velocity(place, leaning).y - centre_speed) < 1e-3,
        plume_velocity(place, upright).y < 0.01,
    );
}

// Returns the volume of air rising through a level slice each second. Square samples 1/16 of
// the radius wide cover 4 radii to each side.
fn rising_volume(height: f32) -> f32 {
    let spacing = (0.5 + 0.12 * height) / 16.0;
    var total = 0.0;
    for (var x = -64; x < 64; x++) {
        for (var z = -64; z < 64; z++) {
            let place = (vec2f(vec2i(x, z)) + 0.5) * spacing;
            total += plume_velocity(vec3f(place.x, height, place.y), upright).y;
        }
    }
    return total * spacing * spacing;
}

// Measured fire plumes gather air so that the rising volume grows as height^(5/3) far above the
// fire. From radius 60.5 to 480.5 the exact growth is (480.5 / 60.5)^(5/3) = 31.6151.
@expects(true)
fn test_plume_gathers_air() -> bool {
    return abs(rising_volume(4000.0) / rising_volume(500.0) - 31.6151) < 0.01;
}
