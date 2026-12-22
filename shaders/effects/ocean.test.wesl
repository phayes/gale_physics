// An independent Python model computes the reference values in double precision. It starts
// with the published JONSWAP spectrum by angular frequency, uses gamma functions for
// Hasselmann's directional spread, then converts the result to wavevectors.

public import workgroup::context::WORKGROUP_SIZE;
import gale_physics::effects::ocean::{
    OceanFoam,
    OceanSea,
    OceanSurface,
    OceanTile,
    ocean_fields,
    ocean_foam_step,
    ocean_fold,
    ocean_frequency,
    ocean_normal,
    ocean_spectrum,
    ocean_start,
    ocean_surface,
    ocean_surface_add,
    ocean_wavevector
};
import nibe_gpu::collectives::fft::{fft_index, inverse_fft};
import nibe_gpu::math::consts::tau;
import nibe_gpu::math::float::comparison::{approx_eq_abs_vec2f, approx_eq_abs_vec3f, approx_eq_rel_f32};
import workgroup::arena::allocation_ok;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{SCRATCH_SIZE, scratch, scratch_acquire, scratch_max_missing, scratch_release};

fn close(value: f32, expected: f32) -> bool {
    return approx_eq_rel_f32(value, expected, 0.005);
}

// Check waves on either side of the peak, travelling at different angles to the wind. The
// last case turns the wind along z. The next test covers light wind, a bay and lunar gravity.
@expects(vec4(true))
fn test_ocean_spectrum_reference() -> vec4<bool> {
    let breeze = OceanSea(vec2f(8.0, 0.0), 3e5, 9.81);
    return vec4(
        close(ocean_spectrum(vec2f(0.09, 0.02), breeze), 3.694281e+01),
        close(ocean_spectrum(vec2f(0.5, -0.3), breeze), 1.273701e-02),
        close(ocean_spectrum(vec2f(-0.5, 0.3), breeze), 8.798195e-05),
        close(ocean_spectrum(vec2f(0.01, 0.03), OceanSea(vec2f(0.0, 18.0), 3e5, 9.81)), 2.231554e+03),
    );
}

@expects(vec4(true))
fn test_ocean_spectrum_other_seas() -> vec4<bool> {
    return vec4(
        close(ocean_spectrum(vec2f(20.0, 5.0), OceanSea(vec2f(3.0, 0.0), 3e5, 9.81)), 5.649391e-09),
        close(ocean_spectrum(vec2f(0.4, 0.1), OceanSea(vec2f(8.0, 0.0), 1e4, 9.81)), 1.664198e-02),
        close(ocean_spectrum(vec2f(0.09, 0.02), OceanSea(vec2f(8.0, 0.0), 3e5, 1.62)), 3.090935e+01),

        // The longest wave allowed. Only very weak gravity lets the wind raise it.
        close(ocean_spectrum(vec2f(1e-6, 0.0), OceanSea(vec2f(8.0, 0.0), 1e12, 1e-6)), 8.579669e+20),
    );
}

// The peak passes this crosswind wave as wind speed rises from 7.950 to 7.951 m/s. Its
// strength should change smoothly. A 3 m wave travelling directly against the wind should
// have less than a millionth of its downwind strength.
@expects(vec3(true))
fn test_ocean_spectrum_smooth_at_peak() -> vec3<bool> {
    let wave = vec2f(0.0, 0.0942477796);
    return vec3(
        close(ocean_spectrum(wave, OceanSea(vec2f(7.950, 0.0), 3e5, 9.81)), 3.039628e-01),
        close(ocean_spectrum(wave, OceanSea(vec2f(7.951, 0.0), 3e5, 9.81)), 3.034793e-01),
        ocean_spectrum(vec2f(-2.0, 0.0), OceanSea(vec2f(8.0, 0.0), 3e5, 9.81)) < 1e-6 * 7.112814e-05,
    );
}

// Short ripples travel almost equally well across and against the wind. Vary the wind
// direction to catch cases where rounding makes the upwind ripples disappear.
@expects(vec3(true))
fn test_ocean_spectrum_against_any_wind() -> vec3<bool> {
    var steady = vec3(true);
    for (var i = 0; i < 200; i++) {
        let direction = vec2f(cos(0.1 * f32(i)), sin(0.1 * f32(i)));
        let sea = OceanSea((18.0 + 0.03 * f32(i)) * direction, 3e5, 9.81);
        let against = ocean_spectrum(-24.0 * direction, sea);
        let across = ocean_spectrum(24.0 * vec2f(-direction.y, direction.x), sea);
        steady &= vec3(against > 0.8 * across, across > against, across > 0.0);
    }
    return steady;
}

// After 1 m of open water, a strong wind has raised mostly ripples of 6 cm. This wave is 0.2 m long.
@expects(true)
fn test_ocean_spectrum_young_sea() -> bool {
    return close(ocean_spectrum(vec2f(30.0, 0.0), OceanSea(vec2f(30.0, 0.0), 1.0, 9.81)), 3.632868e-15);
}

// Expect zero strength in still air, at zero wavevector and for wavelengths too long for the
// given wind.
@expects(vec4f(0.0))
fn test_ocean_spectrum_nothing() -> vec4f {
    let breeze = OceanSea(vec2f(8.0, 0.0), 3e5, 9.81);
    return vec4f(
        ocean_spectrum(vec2f(0.1, 0.0), OceanSea(vec2f(0.0), 3e5, 9.81)),
        ocean_spectrum(vec2f(0.0), breeze),
        ocean_spectrum(vec2f(1e-6, 0.0), breeze),
        ocean_spectrum(vec2f(0.1, 0.0), OceanSea(vec2f(1e-4, 0.0), 3e5, 9.81)),
    );
}

// On a 4 m tile with 8 points per side, each cycle adds `tau / 4` radians per metre. Index 5
// wraps to -3 cycles.
@expects(vec2(true))
fn test_ocean_wavevector() -> vec2<bool> {
    let tile = OceanTile(4.0, 8u, 1.0, 10.0, 0u);
    return vec2(
        approx_eq_abs_vec2f(ocean_wavevector(vec2u(1u, 5u), tile), vec2f(1.5707963, -4.7123890), 1e-5),
        approx_eq_abs_vec2f(ocean_wavevector(vec2u(4u, 7u), tile), vec2f(6.2831853, -1.5707963), 1e-5),
    );
}

// A deep-water wave of length `L` travels at `sqrt(9.81 * L / tau)` m/s. This gives 1.2495
// m/s for 1 m and 12.495 m/s for 100 m. In a 20 s loop the 100 m wave rounds from 2.499
// cycles to 2, giving `tau / 10` radians per second.
@expects(vec3(true))
fn test_ocean_frequency() -> vec3<bool> {
    let short = tau;
    let long = tau / 100.0;
    return vec3(
        abs(ocean_frequency(short, 9.81, 1e4) / short - 1.2495) < 2e-4,
        abs(ocean_frequency(long, 9.81, 1e5) / long - 12.495) < 2e-3,
        abs(ocean_frequency(long, 9.81, 20.0) - 0.62831853) < 1e-6,
    );
}

// At a wind speed of 8 m/s, integrating the spectrum from 2.4 to 16 m gives a height variance
// of 0.012816 m². The grid resolves this range. The random amplitudes for this seed shift the
// total by a few percent.
@expects(vec2(true))
fn test_ocean_start_variance() -> vec2<bool> {
    let tile = OceanTile(120.0, 128u, 2.4, 16.0, 2u);
    let sea = OceanSea(vec2f(5.6568542, 5.6568542), 3e5, 9.81);
    var with_wind = 0.0;
    var against = 0.0;
    for (var row = 0u; row < 128u; row++) {
        for (var column = 0u; column < 128u; column++) {
            let index = vec2u(column, row);
            let start = ocean_start(index, tile, sea).xy;

            // A wave and its opposite each add the square of their size twice.
            let part = 2.0 * dot(start, start);
            if dot(ocean_wavevector(index, tile), sea.wind) > 0.0 {
                with_wind += part;
            } else {
                against += part;
            }
        }
    }
    return vec2(abs((with_wind + against) / 0.012816 - 1.0) < 0.1, with_wind > 5.0 * against);
}

// Require nonzero values so two empty entries can't pass. Allow for rounding differences.
fn same_waves(a: vec4f, b: vec4f) -> bool {
    return all(abs(a - b) <= 1e-5 * abs(b)) && all(b != vec4f(0.0));
}

// Opposite entries must store the same two waves in reverse order. The middle row and column,
// the zero wavevector and entries outside the wavelength range should all be empty.
@expects(vec4(true))
fn test_ocean_start_pairs() -> vec4<bool> {
    let tile = OceanTile(100.0, 16u, 10.0, 60.0, 9u);
    let sea = OceanSea(vec2f(8.0, 3.0), 3e5, 9.81);
    let wave = ocean_start(vec2u(3u, 14u), tile, sea);
    let opposite = ocean_start(vec2u(13u, 2u), tile, sea);
    let on_axis = ocean_start(vec2u(3u, 0u), tile, sea);
    let empty = abs(ocean_start(vec2u(8u, 1u), tile, sea)) + abs(ocean_start(vec2u(1u, 8u), tile, sea))
        + abs(ocean_start(vec2u(0u), tile, sea)) + abs(ocean_start(vec2u(1u, 0u), tile, sea));
    return vec4(
        same_waves(wave, opposite.zwxy),
        all(abs(wave.xy - wave.zw) > 1e-3 * abs(wave.xy)),
        same_waves(on_axis, ocean_start(vec2u(13u, 0u), tile, sea).zwxy),
        all(empty == vec4f(0.0)),
    );
}

// Dividing tile length by cycle count gives the same 4 m wavelength for 48/12, 44/11 and
// 32/8. Only the tile with a 4 m minimum should include it.
@expects(vec4(true, false, true, false))
fn test_ocean_start_shared_edge() -> vec4<bool> {
    let sea = OceanSea(vec2f(8.0, 0.0), 3e5, 9.81);
    let longer = ocean_start(vec2u(12u, 0u), OceanTile(48.0, 64u, 4.0, 100.0, 1u), sea);
    let shorter = ocean_start(vec2u(11u, 0u), OceanTile(44.0, 64u, 2.0, 4.0, 1u), sea);
    let other_longer = ocean_start(vec2u(11u, 0u), OceanTile(44.0, 64u, 4.0, 100.0, 1u), sea);
    let other_shorter = ocean_start(vec2u(8u, 0u), OceanTile(32.0, 64u, 1.5, 4.0, 1u), sea);
    return vec4(
        any(longer != vec4f(0.0)),
        any(shorter != vec4f(0.0)),
        any(other_longer != vec4f(0.0)),
        any(other_shorter != vec4f(0.0)),
    );
}

// Check 253 shared cutoffs where squaring the tile size can lose precision in `f32`. A tile
// of length `i * edge` has wavelength `edge` at entry `i`. Count how often each tile includes
// it.
@expects(vec2u(253u, 0u))
fn test_ocean_start_rounded_edge() -> vec2u {
    let sea = OceanSea(vec2f(8.0, 0.0), 3e5, 9.81);
    var held = vec2u(0u);
    for (var i = 3u; i < 256u; i++) {
        let edge = 4.0 + f32(i) / 256.0;
        let size = f32(i) * edge;
        let longer = ocean_start(vec2u(i, 0u), OceanTile(size, 512u, edge, 100.0, 1u), sea);
        let shorter = ocean_start(vec2u(i, 0u), OceanTile(size, 512u, 1.0, edge, 1u), sea);
        held += vec2u(u32(any(longer != vec4f(0.0))), u32(any(shorter != vec4f(0.0))));
    }
    return held;
}

// Compute a wave pair on a 50 m tile directly from sines and cosines. `ahead` and `back` are
// the phases for opposite directions, with `turns = cycles * time / repeat_time`. The change
// in height with phase gives sideways motion after scaling by sharpness. Differentiating
// height and sideways motion with respect to position gives slopes and stretch.
const start = vec4f(0.3, -0.2, 0.1, 0.25);

fn direct_sum(position: vec2f, wavevector: vec2f, turns: f32, sharpness: f32) -> OceanSurface {
    let ahead = dot(wavevector, position) - tau * turns;
    let back = dot(wavevector, position) + tau * turns;
    let height = 2.0 * (0.3 * cos(ahead) + 0.2 * sin(ahead) + 0.1 * cos(back) + 0.25 * sin(back));
    let change = 2.0 * (0.2 * cos(ahead) - 0.3 * sin(ahead) + 0.25 * cos(back) - 0.1 * sin(back));
    let direction = wavevector / length(wavevector);
    return OceanSurface(
        vec3f(sharpness * direction.x * change, height, sharpness * direction.y * change),
        wavevector * change,
        -sharpness * height * vec3f(direction * wavevector, direction.x * wavevector.y),
    );
}

// Compare both transform passes with the direct sum. Use a 4 by 4 grid for 4 to 63 lanes and
// a 16 by 16 grid for 64 or more. Lanes left over after the last complete grid still join the
// collective calls.
//
// At 1000.3 s, the wave (3, -2) has made 403 * 1000.3 / 1200 = 335.934083 turns, and (1, -1) has
// made 252 * 1000.3 / 1200 = 210.063 turns.
@expects(vec4(true))
@pipeline_override(SCRATCH_SIZE, 3104u)
fn test_ocean_whole_tile_matches_direct_sum(ctx: WorkgroupContext) -> vec4<bool> {
    if WORKGROUP_SIZE < 4u {
        return vec4(true);
    }
    let points = select(4u, 16u, WORKGROUP_SIZE >= 64u);
    let area = points * points;
    let grids = 4u * WORKGROUP_SIZE / area;
    let tile = OceanTile(50.0, points, 1.0, 1e6, 0u);
    let place = select(vec2u(1u, 3u), vec2u(3u, 14u), points == 16u);
    let opposite = vec2u(points) - place;
    let turns = select(0.063, 0.934083, points == 16u);

    let grid = scratch_acquire(2u * area * grids, ctx);
    let in_grid = ctx.index < grids * area / 4u;
    var sums: mat4x4f;
    var last: mat4x4f;
    for (var field = 0u; field < 4u; field++) {
        // Rows.
        var line = mat4x2f();
        for (var k = 0u; k < 4u; k++) {
            let i = fft_index(k, points, ctx);
            let index = vec2u(i % points, i / points % points);
            let size = select(select(vec4f(0.0), start.zwxy, all(index == opposite)), start, all(index == place));
            if in_grid {
                line[k] = ocean_fields(size, index, tile, 9.81, 1.3, 1200.0, 1000.3)[field];
            }
        }
        line = inverse_fft(line, points, ctx);
        if in_grid {
            for (var k = 0u; k < 4u; k++) {
                let i = fft_index(k, points, ctx);
                scratch[grid.first + 2u * i] = bitcast<u32>(line[k].x);
                scratch[grid.first + 2u * i + 1u] = bitcast<u32>(line[k].y);
            }
        }
        workgroupBarrier();

        // Columns: swap the roles of row and column within each grid.
        line = mat4x2f();
        if in_grid {
            for (var k = 0u; k < 4u; k++) {
                let i = fft_index(k, points, ctx);
                let j = i / area * area + i % points * points + i / points % points;
                line[k] = vec2f(bitcast<f32>(scratch[grid.first + 2u * j]), bitcast<f32>(scratch[grid.first + 2u * j + 1u]));
            }
        }
        line = inverse_fft(line, points, ctx);
        workgroupBarrier();
        for (var k = 0u; k < 4u; k++) {
            if field < 2u {
                sums[k][2u * field] = line[k].x;
                sums[k][2u * field + 1u] = line[k].y;
            } else {
                last[k][2u * field - 4u] = line[k].x;
                last[k][2u * field - 3u] = line[k].y;
            }
        }
    }

    var displacement = true;
    var slopes = true;
    var stretch = true;
    if in_grid {
        let wavevector = tau / 50.0 * select(vec2f(1.0, -1.0), vec2f(3.0, -2.0), points == 16u);
        for (var k = 0u; k < 4u; k++) {
            let i = fft_index(k, points, ctx);
            let position = 50.0 / f32(points) * vec2f(f32(i / points % points), f32(i % points));
            let expected = direct_sum(position, wavevector, turns, 1.3);
            let surface = ocean_surface(mat4x2f(sums[k].xy, sums[k].zw, last[k].xy, last[k].zw));
            displacement &= approx_eq_abs_vec3f(surface.displacement, expected.displacement, 2e-3);
            slopes &= approx_eq_abs_vec2f(surface.slopes, expected.slopes, 1e-3);
            stretch &= approx_eq_abs_vec3f(surface.stretch, expected.stretch, 1e-3);
        }
    }
    let fits = allocation_ok(grid) && scratch_max_missing(ctx) == 0u;
    _ = scratch_release(grid, ctx);
    return vec4(fits, displacement, slopes, stretch);
}

// The (3, -2) wave advances at 2.110103 rad/s across the clock reset. Starting at (1, 0), its
// complex value rotates by -0.0211010 radians every 10 ms. The imaginary part should be
// positive just before the reset and negative just after.
@expects(vec3(true))
fn test_ocean_fields_wrap() -> vec3<bool> {
    let tile = OceanTile(50.0, 16u, 1.0, 1e6, 0u);
    let size = vec4f(1.0, 0.0, 0.0, 0.0) / 256.0;
    let before = ocean_fields(size, vec2u(3u, 14u), tile, 9.81, 0.0, 1200.0, 1199.99)[1];
    let at_start = ocean_fields(size, vec2u(3u, 14u), tile, 9.81, 0.0, 1200.0, 0.0)[1];
    let after = ocean_fields(size, vec2u(3u, 14u), tile, 9.81, 0.0, 1200.0, 0.01)[1];
    return vec3(
        approx_eq_abs_vec2f(before, vec2f(0.99977738, 0.02109940), 4e-4),
        approx_eq_abs_vec2f(at_start, vec2f(1.0, 0.0), 1e-6),
        approx_eq_abs_vec2f(after, vec2f(0.99977738, -0.02109940), 4e-4),
    );
}

// The tiles separately compress the patch to 0.5 * 1.25 - 0.0625 = 0.5625 and 0.25 - 0.015625
// = 0.234375 of its original area. Together they fold it over, giving -0.25 * 1.25 - 0.140625
// = -0.453125.
@expects(vec4(true))
fn test_ocean_fold_of_two_tiles() -> vec4<bool> {
    let one = OceanSurface(vec3f(1.0, 2.0, 3.0), vec2f(0.5, 0.25), vec3f(-0.5, 0.25, 0.25));
    let other = OceanSurface(vec3f(10.0, 20.0, 30.0), vec2f(-1.0, 4.0), vec3f(-0.75, 0.0, 0.125));
    let both = ocean_surface_add(one, other);
    return vec4(
        ocean_fold(one) == 0.5625 && abs(ocean_fold(other) - 0.234375) < 1e-6,
        abs(ocean_fold(both) + 0.453125) < 1e-6,
        all(both.displacement == vec3f(11.0, 22.0, 33.0)) && all(both.slopes == vec2f(-0.5, 4.25)),
        all(both.stretch == vec3f(-1.25, 0.25, 0.375)),
    );
}

// The surface directions along x and z are (0.8, 0.3, 0.05) and (0.05, -0.4, 1.1). The normal
// must be perpendicular to both. When the surface collapses to a point, expect straight up.
@expects(vec3(true))
fn test_ocean_normal() -> vec3<bool> {
    let slanted = ocean_normal(OceanSurface(vec3f(0.0), vec2f(0.3, -0.4), vec3f(-0.2, 0.1, 0.05)));
    let rising = ocean_normal(OceanSurface(vec3f(0.0), vec2f(0.75, 0.0), vec3f(0.0)));
    let point = ocean_normal(OceanSurface(vec3f(0.0), vec2f(0.0), vec3f(-1.0, -1.0, 0.0)));
    return vec3(
        approx_eq_abs_vec3f(slanted, vec3f(-0.34917496, 0.8754315, 0.33421032), 1e-5),
        approx_eq_abs_vec3f(rising, vec3f(-0.6, 0.8, 0.0), 1e-6),
        all(point == vec3f(0.0, 1.0, 0.0)),
    );
}

// Returns the foam one second after full cover, on calm water with a lifetime of 2 seconds.
fn faded(steps: u32) -> f32 {
    var foam = 1.0;
    for (var i = 0u; i < steps; i++) {
        foam = ocean_foam_step(foam, 1.0, OceanFoam(0.7, 0.4, 2.0), 1.0 / f32(steps));
    }
    return foam;
}

// With a 2 s lifetime, the fraction left after 1 s is exp(-1 / 2) = 0.60653066 at any frame
// rate.
@expects(vec3(true))
fn test_ocean_foam_fades() -> vec3<bool> {
    return vec3(
        abs(faded(1u) - 0.60653066) < 2e-5,
        abs(faded(60u) - 0.60653066) < 2e-5,
        abs(faded(240u) - 0.60653066) < 1e-4,
    );
}

// Halfway from 0.7 to 0.4 gives half cover. Weaker foam doesn't replace stronger foam. A folded
// surface is covered completely, and a flat one stays clear.
@expects(vec4(true))
fn test_ocean_foam_appears() -> vec4<bool> {
    let material = OceanFoam(0.7, 0.4, 2.0);
    return vec4(
        abs(ocean_foam_step(0.0, 0.55, material, 0.01) - 0.5) < 1e-5,
        abs(ocean_foam_step(0.9, 0.55, material, 0.0) - 0.9) < 1e-6,
        ocean_foam_step(0.0, -0.5, material, 0.01) == 1.0,
        ocean_foam_step(0.0, 0.7, material, 0.01) == 0.0,
    );
}
