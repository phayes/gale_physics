// The reference values come from double-precision (f64) calculations in Nibe's
// `misc/tools/references/noise/periodic.py` and `curl.py`. The other tests check
// how the wind varies across the scene and over time.

import gale_physics::fields::wind::{
    Wind,
    wind_advance,
    wind_tile_texel,
    wind_tile_uv,
    wind_velocity,
    wind_velocity_from_tile
};
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec3f, approx_eq_abs_vec4f};

// Use mean speed 5 and eddies measuring 4 by 2 by 1 to exercise unequal cell widths.
fn sample_wind(gust_strength: f32, turbulence_strength: f32) -> Wind {
    return Wind(
        vec3f(3.0, 0.0, 4.0),
        gust_strength,
        vec3f(1.0, 2.0, 0.5),
        turbulence_strength,
        vec3f(64.0, 32.0, 16.0),
        9u,
        vec3i(4, 2, 1),
        vec3i(16, 16, 16),
    );
}

// Spread samples across one period using a different fractional stride on each axis.
fn sample_point(i: u32) -> vec3f {
    return fract(vec3f(f32(i)) * vec3f(0.8191725, 0.6710436, 0.5497005)) * vec3f(64.0, 32.0, 16.0);
}

// The scripts give gradient noise 0.213383477 and eddy velocity (-0.107715328,
// -0.611794218, -0.045292780). The gust adds 2 * 2 * 0.213383477 ≈ 0.853533909
// along (0.6, 0, 0.8). Multiply the eddy components by (4, 2, 1) / sqrt(7) for cell
// shape and by 1.5 / 1.2 for strength. Add both contributions to (3, 0, 4).
@expects(true)
fn test_wind_velocity_reference() -> bool {
    let value = wind_velocity(vec3f(5.25, -3.5, 2.75), sample_wind(2.0, 1.5));
    return approx_eq_abs_vec3f(value, vec3f(3.30855751, -0.578091198, 4.6614283), 1e-5);
}

// Setting both strengths to zero leaves just the mean velocity.
@expects(vec3f(3.0, 0.0, 4.0))
fn test_wind_velocity_without_variation() -> vec3f {
    return wind_velocity(vec3f(5.25, -3.5, 2.75), sample_wind(0.0, 0.0));
}

// Zero mean wind suppresses gusts even with positive strength. The zero-strength case
// also needs a safe divisor.
@expects(vec2(true))
fn test_wind_velocity_without_mean() -> vec2<bool> {
    var gusty = sample_wind(2.0, 0.0);
    gusty.velocity = vec3f(0.0);
    var calm = sample_wind(0.0, 0.0);
    calm.velocity = vec3f(0.0);
    let point = vec3f(5.25, -3.5, 2.75);
    return vec2(all(wind_velocity(point, gusty) == vec3f(0.0)), all(wind_velocity(point, calm) == vec3f(0.0)));
}

// A mean speed of 0.5 reduces gust strength 2 to one quarter. At the reference point,
// the gust adds 2 * 0.5 * 0.213383477 along x. Reversing the wind reverses both terms,
// giving ±0.713383477.
@expects(vec2(true))
fn test_wind_gusts_fade_in_slow_wind() -> vec2<bool> {
    var wind = sample_wind(2.0, 0.0);
    wind.velocity = vec3f(0.5, 0.0, 0.0);
    var opposite = wind;
    opposite.velocity = vec3f(-0.5, 0.0, 0.0);
    let point = vec3f(5.25, -3.5, 2.75);
    return vec2(
        approx_eq_abs_vec3f(wind_velocity(point, wind), vec3f(0.713383477, 0.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(wind_velocity(point, opposite), vec3f(-0.713383477, 0.0, 0.0), 1e-5),
    );
}

// Over 512 points the gusts should both add and subtract along (0.6, 0, 0.8), with
// negligible sideways motion. Allow each extreme a magnitude from 1 to 2.6 for strength
// 2.
@expects(vec3(true))
fn test_wind_gusts_follow_mean_direction() -> vec3<bool> {
    let wind = sample_wind(2.0, 0.0);
    let direction = vec3f(0.6, 0.0, 0.8);
    var lowest = 0.0;
    var highest = 0.0;
    var sideways = 0.0;
    for (var i = 0u; i < 512u; i++) {
        let gust = wind_velocity(sample_point(i), wind) - wind.velocity;
        let along = dot(gust, direction);
        lowest = min(lowest, along);
        highest = max(highest, along);
        sideways = max(sideways, length(gust - along * direction));
    }
    return vec3(
        lowest >= -2.6 && lowest <= -1.0,
        highest <= 2.6 && highest >= 1.0,
        sideways <= 2e-6,
    );
}

// Stretched eddies should still give a root mean square speed near 2. Allow 10%
// sampling error for 2048 points.
@expects(true)
fn test_wind_turbulence_strength() -> bool {
    let wind = sample_wind(0.0, 2.0);
    var sum = 0.0;
    for (var i = 0u; i < 2048u; i++) {
        let swirl = wind_velocity(sample_point(i), wind) - wind.velocity;
        sum += dot(swirl, swirl);
    }
    return abs(sqrt(sum / 2048.0) - 2.0) <= 0.2;
}

// At 64 points, estimate each slope with samples 1/16 of an eddy to either side. Their
// sum should nearly vanish even where individual slopes are steep.
@expects(vec2(true))
fn test_wind_turbulence_has_no_divergence() -> vec2<bool> {
    let wind = sample_wind(0.0, 1.0);
    let h = vec3f(0.25, 0.125, 0.0625);
    var worst = 0.0;
    var steepest = 0.0;
    for (var i = 0u; i < 64u; i++) {
        let p = sample_point(i);
        let x = wind_velocity(p + vec3f(h.x, 0.0, 0.0), wind).x - wind_velocity(p - vec3f(h.x, 0.0, 0.0), wind).x;
        let y = wind_velocity(p + vec3f(0.0, h.y, 0.0), wind).y - wind_velocity(p - vec3f(0.0, h.y, 0.0), wind).y;
        let z = wind_velocity(p + vec3f(0.0, 0.0, h.z), wind).z - wind_velocity(p - vec3f(0.0, 0.0, h.z), wind).z;
        let slopes = vec3f(x, y, z) / (2.0 * h);
        worst = max(worst, abs(slopes.x + slopes.y + slopes.z));
        steepest = max(steepest, max(abs(slopes.x), max(abs(slopes.y), abs(slopes.z))));
    }
    return vec2(worst <= 0.05, steepest >= 0.5);
}

// Shifting a point by a full period on any axis should preserve the local wind.
@expects(vec3(true))
fn test_wind_velocity_repeats() -> vec3<bool> {
    let wind = sample_wind(2.0, 1.5);
    let p = vec3f(5.25, 3.5, 2.75);
    let value = wind_velocity(p, wind);
    return vec3(
        approx_eq_abs_vec3f(wind_velocity(p + vec3f(64.0, 0.0, 0.0), wind), value, 2e-5),
        approx_eq_abs_vec3f(wind_velocity(p - vec3f(0.0, 32.0, 0.0), wind), value, 2e-5),
        approx_eq_abs_vec3f(wind_velocity(p + vec3f(0.0, 0.0, 16.0), wind), value, 2e-5),
    );
}

// Add 2 * (3, 0, 4) to (1, 2, 0.5) to get (7, 2, 8.5). Another 5 s gives (22, 2, 28.5),
// so z wraps to 12.5 after subtracting 16. In reverse, x = 1 - 3 wraps to 62.
@expects(vec3(true))
fn test_wind_advance_moves_and_wraps() -> vec3<bool> {
    let start = sample_wind(2.0, 1.5);
    let later = wind_advance(start, 2.0);
    let wrapped = wind_advance(later, 5.0);
    var backwards = start;
    backwards.velocity = vec3f(-3.0, 0.0, 0.0);
    return vec3(
        all(later.drift == vec3f(7.0, 2.0, 8.5)),
        all(wrapped.drift == vec3f(22.0, 2.0, 12.5)),
        all(wind_advance(backwards, 1.0).drift == vec3f(62.0, 2.0, 0.5)),
    );
}

// Eight full periods leave drift unchanged. Adding the entire movement first would
// round away the small x offset.
@expects(vec3f(0.000030517578125, 2.0, 0.5))
fn test_wind_advance_keeps_small_drift() -> vec3f {
    var wind = sample_wind(2.0, 1.5);
    wind.drift.x = 0.000030517578125;
    wind.velocity = vec3f(64.0 * 8.0, 0.0, 0.0);
    return wind_advance(wind, 1.0).drift;
}

// Along x, 25 / 3 rounds in f32, but removing 8 whole periods leaves exactly 25 - 8 * 3 = 1.
// Along y, moving back by 1e-8 from 0 gives 32 - 1e-8 after wrapping. That rounds to 32
// in f32, which is out of range, so the result must be the next smaller f32, 32 - 2^-19.
@expects(vec3f(1.0, 31.999998092651367, 0.0))
fn test_wind_advance_wraps_rounded_quotients() -> vec3f {
    var wind = sample_wind(2.0, 1.5);
    wind.period.x = 3.0;
    wind.drift = vec3f(0.0);
    wind.velocity = vec3f(25.0, -1e-8, 0.0);
    return wind_advance(wind, 1.0).drift;
}

// Starting at x = 1, subtract 2^-10 + 2^-20 exactly 512 times. Each intermediate value
// is exactly representable in f32, so the result must be 1 - 512 * (2^-10 + 2^-20) = 0.49951171875.
@expects(vec3f(0.49951171875, 2.0, 0.5))
fn test_wind_advance_keeps_small_steps_backwards() -> vec3f {
    var wind = sample_wind(2.0, 1.5);
    wind.velocity = vec3f(-0.00097751617431640625, 0.0, 0.0);
    for (var i = 0u; i < 512u; i++) {
        wind = wind_advance(wind, 1.0);
    }
    return wind.drift;
}

// Check that advancing preserves the wind settings while the pattern travels.
@expects(true)
fn test_wind_advance_keeps_other_fields() -> bool {
    let wind = wind_advance(sample_wind(2.0, 1.5), 5.0);
    return all(wind.velocity == vec3f(3.0, 0.0, 4.0))
        && wind.gust_strength == 2.0
        && wind.turbulence_strength == 1.5
        && all(wind.period == vec3f(64.0, 32.0, 16.0))
        && wind.seed == 9u
        && all(wind.gust_cells == vec3i(4, 2, 1))
        && all(wind.turbulence_cells == vec3i(16, 16, 16));
}

// Evaluate the reference functions at each texel centre. Use `curl3` from `curl.py`
// for the eddy velocity and `n3p` from `periodic.py` for the gust value.
//
// With seed 9 and 64 texels across 8 cells, the pattern repeats every 8 cells on
// each axis. Texel (5, 62, 17) lies at (5.5, 62.5, 17.5) / 8 = (0.6875, 7.8125,
// 2.1875) cells. The upper corners of its cell wrap to y = 0.
//
// With seed 7 and 96 texels across 6 cells, texel (5, 94, 17) lies at
// (5.5, 94.5, 17.5) / 16 = (0.34375, 5.90625, 1.09375) cells.
@expects(vec2(true))
fn test_wind_tile_texel_reference() -> vec2<bool> {
    let first = vec4f(0.273054812, -1.09901005, 1.17536051, 0.0675797491);
    let second = vec4f(-0.817154859, 0.5284582, 1.03478031, -0.322554602);
    return vec2(
        approx_eq_abs_vec4f(wind_tile_texel(vec3u(5u, 62u, 17u), 64u, 8, 9u), first, 5e-6),
        approx_eq_abs_vec4f(wind_tile_texel(vec3u(5u, 94u, 17u), 96u, 6, 7u), second, 5e-6),
    );
}

// Subtract the drift (1, 2, 0.5) to locate the point at (4.25, -5.5, 2.25) in
// the moving pattern. One gust spans (16, 16, 8) and one eddy spans (4, 2, 1).
// Each tile spans 2 cells, so divide by twice those widths and keep the fractional
// parts. Moving one period along each axis should give the same coordinates.
@expects(vec2(true))
fn test_wind_tile_uv_values() -> vec2<bool> {
    var wind = sample_wind(2.0, 1.5);
    wind.gust_cells = vec3i(4, 2, 2);
    let near = wind_tile_uv(vec3f(5.25, -3.5, 2.75), wind, 2);
    let far = wind_tile_uv(vec3f(69.25, 28.5, 18.75), wind, 2);
    let gusts = vec3f(0.1328125, 0.828125, 0.140625);
    let eddies = vec3f(0.53125, 0.625, 0.125);
    return vec2(
        approx_eq_abs_vec3f(near.gusts, gusts, 1e-5) && approx_eq_abs_vec3f(near.eddies, eddies, 1e-5),
        approx_eq_abs_vec3f(far.gusts, gusts, 1e-5) && approx_eq_abs_vec3f(far.eddies, eddies, 1e-5),
    );
}

// Reuse the inputs and expected velocity from `test_wind_velocity_reference`.
// Put distinct values in the four unused channels so reading one changes the result.
@expects(true)
fn test_wind_velocity_from_tile_reference() -> bool {
    let gusts = vec4f(7.0, 8.0, 9.0, 0.213383477);
    let eddies = vec4f(-0.107715328, -0.611794218, -0.045292780, 10.0);
    let value = wind_velocity_from_tile(sample_wind(2.0, 1.5), gusts, eddies);
    return approx_eq_abs_vec3f(value, vec3f(3.30855751, -0.578091198, 4.6614283), 1e-5);
}

// Model a sampler with linear filtering. Blend the eight texels around `uv`,
// taking neighbours across a tile boundary from the opposite face.
fn read_tile(uv: vec3f) -> vec4f {
    let place = uv * 64.0 - 0.5;
    let first = vec3i(floor(place));
    let part = place - floor(place);
    var sum = vec4f(0.0);
    for (var i = 0u; i < 8u; i++) {
        let corner = vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u);
        let texel = vec3u((first + vec3i(corner) + 64) % 64);
        let weights = select(1.0 - part, part, corner == vec3u(1u));
        sum += weights.x * weights.y * weights.z * wind_tile_texel(texel, 64u, 8, 9u);
    }
    return sum;
}

// Matching the gust and eddy counts to the tile's 8 cells gives both methods
// the same pattern. At this resolution, `misc/wind_tile_error.py` estimates a
// root mean square error of 4.75% of eddy speed and 1.3% of gust strength.
// Here that gives about 0.071 and 0.025, or 0.076 combined. The 0.09 limit
// allows for blending while the wind itself varies by about 1.7. Checking that
// variation also catches a constant wind.
@expects(vec2(true))
fn test_wind_tile_matches_exact_wind() -> vec2<bool> {
    var wind = sample_wind(2.0, 1.5);
    wind.gust_cells = vec3i(8);
    wind.turbulence_cells = vec3i(8);
    var error = 0.0;
    var variation = 0.0;
    for (var i = 0u; i < 256u; i++) {
        let position = sample_point(i);
        let uv = wind_tile_uv(position, wind, 8);
        let exact = wind_velocity(position, wind);
        let miss = wind_velocity_from_tile(wind, read_tile(uv.gusts), read_tile(uv.eddies)) - exact;
        error += dot(miss, miss) / 256.0;
        variation += dot(exact - wind.velocity, exact - wind.velocity) / 256.0;
    }
    return vec2(sqrt(error) <= 0.09, sqrt(variation) >= 1.2);
}

// Follow the mean wind for 5 s to sample the same pattern across a wrap. A fixed
// observer should see the wind change.
@expects(vec2(true))
fn test_wind_pattern_travels() -> vec2<bool> {
    let start = sample_wind(2.0, 1.5);
    let later = wind_advance(start, 5.0);
    let p = vec3f(5.25, 3.5, 2.75);
    let before = wind_velocity(p, start);
    return vec2(
        approx_eq_abs_vec3f(wind_velocity(p + 5.0 * start.velocity, later), before, 2e-5),
        length(wind_velocity(p, later) - before) >= 0.1,
    );
}
