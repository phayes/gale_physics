//! Create a deep ocean with wind-driven waves, sharp crests and foam.
//!
//! The wind sets the strength of thousands of waves of different lengths and directions. Long
//! waves travel faster than short ones. An inverse Fourier transform adds the waves together
//! on a square grid. This method is often called an FFT ocean.
//!
//! You can jump to any time without stepping through earlier frames. The waves stay stable
//! because each frame depends only on the settings and the time. Foam also needs the previous
//! frame's coverage.
//!
//! The model assumes deep water everywhere. Waves don't break, react to objects or reach a
//! shore. For ponds, puddles and small wakes, use `effects::ripples`.
//!
//! Use metres, seconds and radians. Still water lies in the x-z plane, with y pointing up.
//!
//! ### Set up the tiles
//!
//! Each square grid repeats along x and z. A large tile fits long waves, while a small tile
//! shows finer ripples at the same resolution. Give each tile its own range of wavelengths,
//! then add the results. This example covers wavelengths from 25 cm to 800 m.
//!
//! ```wesl
//! import gale_physics::effects::ocean::{OceanSea, OceanTile, ocean_start};
//!
//! const points = 256u;
//! const tiles = array<OceanTile, 3>(
//!     OceanTile(800.0, points, 16.0, 1e6, 1u),
//!     OceanTile(120.0, points, 2.4, 16.0, 2u),
//!     OceanTile(18.0, points, 0.25, 2.4, 3u),
//! );
//!
//! // Wind of 8 m/s along x, after crossing 300 km of open water.
//! const sea = OceanSea(vec2f(8.0, 0.0), 300000.0, 9.81);
//!
//! @group(0) @binding(0) var<storage, read_write> starts: array<vec4f>;
//!
//! // Run once, and again whenever the wind changes.
//! @compute @workgroup_size(8, 8)
//! fn start_waves(@builtin(global_invocation_id) id: vec3u) {
//!     let i = (id.z * points + id.y) * points + id.x;
//!     starts[i] = ocean_start(id.xy, tiles[id.z], sea);
//! }
//! ```
//!
//! ### Add up the waves
//!
//! Each frame, use `inverse_fft` along every row of each tile, then along every column of the
//! result. The row pass below also advances each wave to the current time.
//!
//! ```wesl
//! public import workgroup::context::WORKGROUP_SIZE;
//! import gale_physics::effects::ocean::{OceanTile, ocean_fields};
//! import nibe_gpu::collectives::fft::{fft_index, inverse_fft};
//! import workgroup::context::WorkgroupContext;
//!
//! const points = 256u;
//! const tiles = array<OceanTile, 3>(
//!     OceanTile(800.0, points, 16.0, 1e6, 1u),
//!     OceanTile(120.0, points, 2.4, 16.0, 2u),
//!     OceanTile(18.0, points, 0.25, 2.4, 3u),
//! );
//!
//! @group(0) @binding(0) var<uniform> time: f32;
//! @group(0) @binding(1) var<storage> starts: array<vec4f>;
//! @group(0) @binding(2) var<storage, read_write> half_done: array<mat4x2f>;
//!
//! // Dispatch 256 by 3 workgroups, one for each row of each tile. Each must have exactly 64
//! // invocations, a quarter of the points.
//! @compute @workgroup_size(WORKGROUP_SIZE)
//! fn add_rows(ctx: WorkgroupContext, @builtin(workgroup_id) id: vec3u) {
//!     let row = (id.y * points + id.x) * points;
//!     var waves: array<mat4x2f, 4>;
//!     for (var k = 0u; k < 4u; k++) {
//!         let column = fft_index(k, points, ctx);
//!         let index = vec2u(column, id.x);
//!         waves[k] = ocean_fields(starts[row + column], index, tiles[id.y], 9.81, 1.2, 1200.0, time);
//!     }
//!     for (var field = 0u; field < 4u; field++) {
//!         let line = mat4x2f(waves[0][field], waves[1][field], waves[2][field], waves[3][field]);
//!         let sum = inverse_fft(line, points, ctx);
//!         for (var k = 0u; k < 4u; k++) {
//!             half_done[row + fft_index(k, points, ctx)][field] = sum[k];
//!         }
//!     }
//! }
//! ```
//!
//! For the column pass, read `half_done` one column at a time. The workgroup selects the
//! column and `fft_index` gives the row. Pass the four resulting sums at each point to
//! `ocean_surface`. The rest position of `(column, row)` in metres is
//! `vec2f(column, row) * tile.size / f32(points)`.
//!
//! ### Read the surface
//!
//! To draw the sea, sample every tile at the same position on the flat grid. Combine the
//! samples with `ocean_surface_add`. Add the resulting displacement to the grid position. The
//! sideways part of the displacement sharpens the crests.
//!
//! For a boat, you need the water height at a fixed horizontal position. The water there may
//! have moved sideways from another grid point. To find its rest position, set `guess` to the
//! boat's x and z coordinates, `place`. Repeat this update several times.
//!
//! ```wgsl
//! guess = place - displacement_at(guess).xz;
//! ```
//!
//! Read the height at the final `guess`. To check the horizontal error, compare
//! `guess + displacement_at(guess).xz` with `place`. In a storm, four updates usually leave
//! about 1 cm of error, but a few steep crests can give errors up to half a metre. Where
//! `ocean_fold` is near or below 0, the guesses may never settle. Keep the previous height if
//! the error stays large.
//!
//! ### Avoid visible repetition
//!
//! Give each tile a different seed. Choose side lengths that don't divide evenly into one
//! another. Where two tiles meet in wavelength, use a cutoff of at least 4 grid spacings on
//! the larger tile. Aim to fit at least three cycles of the longest waves in the largest
//! tile. In strong winds the dominant waves can be over 200 m long.

import nibe_gpu::hash::vector::hash_cell_2d;
import nibe_gpu::math::complex::{
    complex_conj_vec2f,
    complex_from_angle,
    complex_mul_vec2f,
    complex_scale_mat4x2f
};
import nibe_gpu::math::consts::tau;
import nibe_gpu::math::vector::normalize_or_vec3f;
import nibe_gpu::rand::distribution::normal_pair;

// Beyond this value of `gravity * fetch / speed^2`, the waves have stopped growing.
const full_growth = 22500.0;

/// Wind, distance over open water and gravity for all tiles of the sea.
public struct OceanSea {
    /// Wind velocity along x and z in m/s. Without wind there are no waves.
    wind: vec2f,
    /// Distance the wind has blown over open water, in metres. Must be positive. Waves grow
    /// taller and longer with distance until they reach a limit set by the wind speed. Try
    /// 10,000 for a bay or 300,000 for open sea.
    fetch: f32,
    /// Acceleration due to gravity in m/s². Use a positive value, such as 9.81 on Earth.
    gravity: f32,
}

/// One square, repeating piece of the sea.
public struct OceanTile {
    /// Length of each side in metres. Must be positive.
    size: f32,
    /// Grid points along each side. Use a power of two of at least 4.
    points: u32,
    /// Shortest wavelength to include, in metres. Use at least `2 * size / (points - 2)` so
    /// the grid can represent the wave in every direction. Double this minimum for a smoother
    /// surface between grid points.
    shortest: f32,
    /// Exclude waves this long or longer, in metres. Use the next larger tile's `shortest` or
    /// 1,000,000 for the largest tile.
    longest: f32,
    /// Selects the pattern. Use a different seed for each tile.
    seed: u32,
}

/// Movement and shape of the water at one point on the resting grid.
public struct OceanSurface {
    /// How far the water has moved along x, y and z in metres. The height is in y.
    displacement: vec3f,
    /// Change of height per metre along x and z, measured between rest positions.
    slopes: vec2f,
    /// Change in sideways displacement per metre on the resting grid. The first two values
    /// measure x movement along x and z movement along z. Negative values mean the water is
    /// squeezing together along that axis. The third measures x movement along z, which
    /// equals z movement along x.
    stretch: vec3f,
}

/// Controls when foam forms on crests and how long it lasts. Use `ocean_fold` for both
/// thresholds.
public struct OceanFoam {
    /// Foam begins to appear when the fold drops below this value. Try 0.7.
    start: f32,
    /// Foam covers the water completely at this fold. Must be less than `start`. Try 0.4.
    full: f32,
    /// Time in seconds for existing foam to fade to about 37% of its initial amount. Must be
    /// positive.
    lifetime: f32,
}

/// Returns the wavevector at grid entry `index` in radians per metre. Its direction tells you
/// which way the wave travels. Its length is 2π divided by the wavelength.
///
/// Pass the column along x in `index.x` and the row along z in `index.y`. Both must be below
/// `tile.points`. On each axis, indices 0 through `points / 2` count cycles across the tile.
/// Higher indices count negative cycles, ending at -1 for `points - 1`. This is the order
/// Nibe's `inverse_fft` expects.
@must_use
public fn ocean_wavevector(index: vec2u, tile: OceanTile) -> vec2f {
    return tau / tile.size * waves_per_tile(index, tile);
}

// Count cycles across the tile along x and z. Negative counts reverse the direction.
fn waves_per_tile(index: vec2u, tile: OceanTile) -> vec2f {
    return vec2f(vec2i(index) - select(vec2i(0), vec2i(i32(tile.points)), index > vec2u(tile.points / 2u)));
}

/// Returns the strength of waves travelling in the direction of `wavevector` at the
/// wavelength it specifies. Use this to build a custom wave grid. `ocean_start` already does
/// this for you.
///
/// The result is height variance per unit area in wavevector space, in m⁴. Multiply each
/// sample by the area it represents, then sum to estimate how much the sea height varies.
/// Four times the square root of this variance gives the *significant wave height*, close to
/// what a sailor would report.
///
/// The model uses the JONSWAP spectrum measured in the North Sea. The spread of directions
/// around the wind follows measurements by Hasselmann and others. Use wind speeds up to about
/// 30 m/s. Once waves stop growing, as in light wind over a long stretch of water, the model
/// gives waves about a third higher than measurements at sea.
///
/// The length of `wavevector` must be zero or between 1e-6 and 1e6 radians per metre. A zero
/// vector or wind speed at or below 1e-6 m/s gives zero strength.
@must_use
public fn ocean_spectrum(wavevector: vec2f, sea: OceanSea) -> f32 {
    let speed_squared = dot(sea.wind, sea.wind);
    let wavenumber = length(wavevector);
    if !(speed_squared > 1e-12 && wavenumber > 0.0) {
        return 0.0;
    }

    // Find the overall strength and the strongest wave.
    let growth = min(sea.gravity * sea.fetch / speed_squared, full_growth);
    let strength = 0.076 * pow(growth, -0.22);
    let peak_frequency = 22.0 * pow(growth, -1.0 / 3.0);
    let peak_wavenumber = peak_frequency * peak_frequency * sea.gravity / speed_squared;

    // Much longer waves have no measurable strength.
    if !(wavenumber > 0.1 * peak_wavenumber) {
        return 0.0;
    }
    let ratio = peak_wavenumber / wavenumber;
    let frequency_ratio = sqrt(1.0 / ratio);

    // Raise the waves near the peak.
    let width = select(0.09, 0.07, frequency_ratio <= 1.0);
    let offset = (frequency_ratio - 1.0) / width;
    let sharpened = exp(-1.25 * ratio * ratio) * pow(3.3, exp(-0.5 * offset * offset));

    // Waves near the peak follow the wind most closely. The two published curves for the
    // spread of directions disagree at the peak. Use the lower curve so they join smoothly
    // just above it as wind speed changes.
    let above_peak = -2.33 - 1.45 * (peak_frequency - 1.17);
    let narrowness = min(
        6.97 * pow(frequency_ratio, 4.06),
        9.77 * pow(max(frequency_ratio, 1.0), above_peak),
    );

    // For waves heading directly into the wind, rounding can make the squared length zero.
    // Give it a lower bound so short ripples don't flicker as the wind turns.
    let halfway = 0.5 * (wavevector / wavenumber + sea.wind / sqrt(speed_squared));
    let facing = pow(max(dot(halfway, halfway), 1e-10), narrowness);

    // Scale the directions to add up to 1. This stands in for a ratio of gamma functions
    // to within 0.3%.
    let direction = facing * sqrt(narrowness + 0.25 + 1.0 / (32.0 * narrowness + 14.64)) / 3.544907702;

    let square = wavenumber * wavenumber;
    return 0.5 * strength * sharpened * direction / (square * square);
}

/// Returns the initial amplitudes and phases of two waves travelling in opposite directions.
/// Store the result for `ocean_fields`.
///
/// Use the same grid indices as `ocean_wavevector`. The `xy` pair describes the wave
/// travelling along that vector and `zw` describes its opposite. Each pair is a complex
/// number in metres. Its length gives the amplitude and its angle sets where the wave starts
/// in its cycle.
///
/// The same `index`, `tile` and `sea` give the same result. Recompute all entries when the
/// wind changes. Keeping the seed preserves the random pattern so gradual wind changes
/// reshape the waves smoothly.
///
/// Waves outside the tile's wavelength range give zero. Row and column `points / 2` also give
/// zero because the grid can't distinguish opposite directions there.
@must_use
public fn ocean_start(index: vec2u, tile: OceanTile, sea: OceanSea) -> vec4f {
    let wavevector = ocean_wavevector(index, tile);

    // Treat wavelengths within rounding distance of a cutoff as equal to it. This keeps two
    // tiles with a shared cutoff from both including or both skipping the same wave.
    let waves = waves_per_tile(index, tile);
    let count_squared = dot(waves, waves);
    let limit = tile.size * tile.size * (1.0 + 1e-6);
    let in_range = count_squared * tile.shortest * tile.shortest <= limit
        && count_squared * tile.longest * tile.longest > limit;
    if !in_range || any(index == vec2u(tile.points / 2u)) {
        return vec4f(0.0);
    }

    // Reuse the opposite entry's random values so both entries describe the same pair.
    let opposite = (vec2u(tile.points) - index) % tile.points;
    let random = vec4f(
        normal_pair(hash_cell_2d(vec2i(index), tile.seed).xy),
        normal_pair(hash_cell_2d(vec2i(opposite), tile.seed).xy),
    );

    // The size of a wave is the square root of its share of the variance, divided between
    // two random numbers and two directions of travel.
    let spacing = 0.5 * tau / tile.size;
    let sizes = spacing * sqrt(vec2f(ocean_spectrum(wavevector, sea), ocean_spectrum(-wavevector, sea)));
    return random * sizes.xxyy;
}

/// Returns the angular frequency of a deep-water wave in radians per second. The water must
/// be deeper than half a wavelength. Pass the length of `ocean_wavevector` as `wavenumber` in
/// radians per metre and positive `gravity` in m/s².
///
/// Choose a positive `repeat_time` in seconds. The wave completes a whole number of cycles in
/// that time, so you can reset the clock without a jump. Rounding changes the wave speed by
/// at most `wavelength / (2 * repeat_time)` in m/s. For an 800 m wave travelling at about 35
/// m/s and a repeat time of 1200 seconds, the bound is about 0.3 m/s.
@must_use
public fn ocean_frequency(wavenumber: f32, gravity: f32, repeat_time: f32) -> f32 {
    return tau / repeat_time * ocean_cycles(wavenumber, gravity, repeat_time);
}

// Returns the whole number of cycles that a wave completes in `repeat_time` seconds.
fn ocean_cycles(wavenumber: f32, gravity: f32, repeat_time: f32) -> f32 {
    return round(sqrt(gravity * wavenumber) * repeat_time / tau);
}

/// Returns four complex values for the wave pair at `index` at the requested time. Each
/// column of the result holds one value. Run `inverse_fft` on each separately, first along
/// grid rows and then along columns. Pass the four sums at each point to `ocean_surface`. The
/// result already includes the `points * points` factor that cancels the scaling of both
/// transforms.
///
/// - Use `start` from `ocean_start` for the same `index` and `tile`. For custom waves, store
///   the same value with `xy` and `zw` swapped at `(points - index) % points`. Keep row and
///   column `points / 2` zero. Otherwise the surface values mix together.
/// - Use the same positive `gravity` in m/s² as in `OceanSea`.
/// - Set `sharpness` to 0 for rounded waves, 1 for natural crests or up to about 1.5 for
///   stormier seas. More sideways motion can fold the surface over itself.
/// - Use 100 to 10,000 seconds for `repeat_time`. Try 1200. Short loops distort long wave
///   speeds. In long loops, time rounding can make short ripples jump.
/// - Keep `time` between 0 and `repeat_time` seconds. Reset it after each loop.
@must_use
public fn ocean_fields(
    start: vec4f,
    index: vec2u,
    tile: OceanTile,
    gravity: f32,
    sharpness: f32,
    repeat_time: f32,
    time: f32,
) -> mat4x2f {
    let wavevector = ocean_wavevector(index, tile);
    let wavenumber = length(wavevector);
    if wavenumber == 0.0 {
        return mat4x2f();
    }

    // Turn both waves to the current time. Drop whole turns first to keep the angle accurate.
    let turns = ocean_cycles(wavenumber, gravity, repeat_time) * (time / repeat_time);
    let turn = complex_from_angle(-tau * (turns - round(turns)));
    let wave = complex_mul_vec2f(start.xy, turn) + complex_mul_vec2f(complex_conj_vec2f(start.zw), complex_conj_vec2f(turn));

    // Each sum carries two real quantities, one in its real part and one in its imaginary part.
    let sideways = sharpness * wavevector / wavenumber;
    let squeeze = -sideways * wavevector;
    let factors = mat4x2f(
        vec2f(-sideways.y, sideways.x),
        vec2f(1.0, -sideways.x * wavevector.y),
        vec2f(-wavevector.y, wavevector.x),
        squeeze,
    );
    let scale = f32(tile.points) * f32(tile.points);
    return complex_scale_mat4x2f(factors, scale * wave);
}

/// Returns the surface at one grid point from the four transformed sums of `ocean_fields`.
@must_use
public fn ocean_surface(sums: mat4x2f) -> OceanSurface {
    return OceanSurface(
        vec3f(sums[0].x, sums[1].x, sums[0].y),
        sums[2],
        vec3f(sums[3], sums[1].y),
    );
}

/// Returns the surface that two tiles make together. Sample both at the same rest position.
@must_use
public fn ocean_surface_add(a: OceanSurface, b: OceanSurface) -> OceanSurface {
    return OceanSurface(a.displacement + b.displacement, a.slopes + b.slopes, a.stretch + b.stretch);
}

/// Returns a unit vector perpendicular to the surface after displacement. Combine all tiles
/// first. The vector points upwards on an ordinary wave and downwards where the surface folds
/// over. If the surface collapses to a point, the result is straight up.
@must_use
public fn ocean_normal(surface: OceanSurface) -> vec3f {
    let along_x = vec3f(1.0 + surface.stretch.x, surface.slopes.x, surface.stretch.z);
    let along_z = vec3f(surface.stretch.z, surface.slopes.y, 1.0 + surface.stretch.y);
    return normalize_or_vec3f(cross(along_z, along_x), vec3f(0.0, 1.0, 0.0));
}

/// Returns the signed fraction of a patch's original area that it covers when seen from
/// above. Still water gives 1. Crests squeeze the water together, reducing the value. A
/// negative value means the surface has folded over.
///
/// Combine all tiles first. Waves can cause a fold together even if none would on its own.
@must_use
public fn ocean_fold(surface: OceanSurface) -> f32 {
    let squeezed = 1.0 + surface.stretch.xy;
    return squeezed.x * squeezed.y - surface.stretch.z * surface.stretch.z;
}

/// Returns the amount of foam after `dt` seconds, from 0 for clear water to 1 for full cover.
///
/// Start with `foam` set to 0. On each step, pass the previous coverage and the current
/// `ocean_fold` result for the same rest position. Foam appears immediately below
/// `material.start`. Fresh foam replaces fading foam only if it covers more water.
///
/// Any `dt` of 0 or more is safe. Fading doesn't depend on the frame rate, but long steps can
/// miss the moment when a fast crest passes.
@must_use
public fn ocean_foam_step(foam: f32, fold: f32, material: OceanFoam, dt: f32) -> f32 {
    let fresh = saturate((material.start - fold) / (material.start - material.full));
    return max(foam * exp(-dt / material.lifetime), fresh);
}
