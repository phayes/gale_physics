//! Make open sea with wind waves, sharp crests and foam, as a sum of many thousands of waves.
//!
//! This is the method known as a Fourier ocean or FFT ocean. The wind sets how strong a wave
//! of each length and direction is. Each wave then travels at its own speed, long ones faster
//! than short ones, and an [inverse Fourier transform](https://en.wikipedia.org/wiki/Fast_Fourier_transform)
//! adds them all up on a square grid.
//!
//! The waves depend only on the time. You can jump to any moment, and the sea never becomes
//! unstable. The water is deep everywhere. Waves don't break, react to objects or reach a
//! shore. For ponds, puddles and small wakes, use `effects::ripples`.
//!
//! Use metres, seconds and radians. The sea's rest surface is the plane of x and z, and y
//! points up.
//!
//! ### Set up the tiles
//!
//! The grid covers a square tile that repeats in both directions. One tile can't hold both long
//! waves and fine ripples, so add up a few tiles of different sizes and give each a separate range
//! of wavelengths. These three cover waves from 25 cm to 800 m:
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
//! Each frame, transform every row of each tile, then every column of the result. The first
//! pass moves the waves to the current time as it loads them:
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
//! The second pass is the same, but loads and stores columns: `fft_index` gives the row, and
//! the workgroup gives the column. Pass the four sums for a grid point to `ocean_surface`. Grid
//! point `(column, row)` lies at `vec2f(column, row) * tile.size / f32(points)`.
//!
//! ### Read the surface
//!
//! Find a place on the sea by sampling every tile at the same rest position and adding the
//! results with `ocean_surface_add`. The displacement moves that bit of water sideways as well as
//! up, which sharpens the crests. Draw it at the rest position plus the displacement.
//!
//! To find the height above a fixed place, for a boat for example, first find which bit of
//! water has moved there. Start with that place as the guess and repeat:
//!
//! ```wgsl
//! guess = place - displacement_at(guess).xz;
//! ```
//!
//! Then read the height at the last guess. In a storm, four rounds usually leave the place wrong
//! by about a centimetre, and by up to half a metre on a few steep crests. To check, compare
//! `guess + displacement_at(guess).xz` with `place`. The guesses may never settle where
//! `ocean_fold` is near or below 0, so keep the previous height if the error stays large.
//!
//! ### Avoid visible repetition
//!
//! Choose tile sizes that don't divide each other evenly, and give each tile its own seed.
//! Hand over from one tile to the next at a wavelength of at least 4 grid spacings of the larger
//! tile. The longest waves should fit into the largest tile at least three times. In
//! strong wind the main waves can be over 200 m long.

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

/// The wind and the water it blows over.
public struct OceanSea {
    /// Wind velocity along x and z in m/s. Without wind there are no waves.
    wind: vec2f,
    /// Distance in metres that the wind has blown over open water. Must be positive. A longer
    /// distance gives higher and longer waves, up to a limit that depends on the wind. Use about
    /// 10,000 for a bay and 300,000 for open sea.
    fetch: f32,
    /// Acceleration of gravity in m/s². Must be positive, 9.81 on Earth.
    gravity: f32,
}

/// One square, repeating piece of the sea.
public struct OceanTile {
    /// Length of each side in metres. Must be positive.
    size: f32,
    /// Grid points along each side. Use a power of two of at least 4.
    points: u32,
    /// Shortest wavelength in metres that belongs to this tile. Use at least
    /// `2 * size / (points - 2)`, the shortest wave that the grid can hold in every direction.
    /// Twice that gives a smoother surface between grid points.
    shortest: f32,
    /// Waves of this length in metres or more are left out. Pass the `shortest` of the next
    /// larger tile, or 1,000,000 for the largest tile.
    longest: f32,
    /// Selects the pattern. Use a different seed for each tile.
    seed: u32,
}

/// The sea's surface at one bit of water, relative to its rest position.
public struct OceanSurface {
    /// How far the water has moved along x, y and z in metres. The height is in y.
    displacement: vec3f,
    /// Change of height per metre along x and z, measured between rest positions.
    slopes: vec2f,
    /// How the sideways movement changes per metre between rest positions: that along x per
    /// metre of x, that along z per metre of z, and that along x per metre of z. The last
    /// also equals that along z per metre of x. Negative values in the first two squeeze the
    /// surface together, as at a crest.
    stretch: vec3f,
}

/// How foam appears on folding crests and fades. A `fold` is a result of `ocean_fold`.
public struct OceanFoam {
    /// Foam begins to appear when the fold drops below this value. Try 0.7.
    start: f32,
    /// Foam covers the water completely at this fold. Must be less than `start`. Try 0.4.
    full: f32,
    /// Seconds in which foam fades to 37% of its amount. Must be positive.
    lifetime: f32,
}

/// Returns the wavevector of the wave stored at grid entry `index` in radians per metre. It
/// points along the wave's direction. Its length is 2π divided by the wavelength.
///
/// Pass the column in `index.x` for x and the row in `index.y` for z, each below `tile.points`.
/// Entries from 0 to `points / 2` hold waves along the positive axis. The rest hold those along
/// the negative axis, ending with -1 at `points - 1`, as `inverse_fft` in Nibe expects.
@must_use
public fn ocean_wavevector(index: vec2u, tile: OceanTile) -> vec2f {
    return tau / tile.size * waves_per_tile(index, tile);
}

// Returns how many waves fit along each side of the tile, negative for the opposite direction.
fn waves_per_tile(index: vec2u, tile: OceanTile) -> vec2f {
    return vec2f(vec2i(index) - select(vec2i(0), vec2i(i32(tile.points)), index > vec2u(tile.points / 2u)));
}

/// Returns how strongly the wind raises the wave with this `wavevector`, as the variance of
/// the height per unit area of wavevector space, in m⁴. Use it to build your own grid of
/// waves. `ocean_start` calls it for you.
///
/// Summed over all waves, it gives the variance of the sea's height. Four times the square
/// root of that is the *significant wave height*, close to what a sailor would call the height
/// of the waves.
///
/// The strength follows JONSWAP, a [wave spectrum](https://en.wikipedia.org/wiki/Wave_spectrum)
/// measured in the North Sea, with directions spread around the wind as measured by Hasselmann and
/// others. It
/// is meant for winds up to about 30 m/s. Where the waves have stopped growing, as in a light
/// wind over a long fetch, they come out about a third higher than measured at sea.
///
/// The length of `wavevector` must be from 1e-6 to 1e6, or zero. Returns 0 for a zero `wavevector`
/// or in still air.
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

    // Much longer waves have no measurable strength. Leave them out before the
    // fourth power below can overflow.
    if !(wavenumber > 0.1 * peak_wavenumber) {
        return 0.0;
    }
    let ratio = peak_wavenumber / wavenumber;
    let frequency_ratio = sqrt(1.0 / ratio);

    // Raise the waves near the peak.
    let width = select(0.09, 0.07, frequency_ratio <= 1.0);
    let offset = (frequency_ratio - 1.0) / width;
    let sharpened = exp(-1.25 * ratio * ratio) * pow(3.3, exp(-0.5 * offset * offset));

    // Spread the waves around the wind's direction, most narrowly near the peak. The published
    // fits below and above the peak don't meet there. Taking the smaller one joins them just
    // above the peak, so the waves don't jump when the wind changes.
    let above_peak = -2.33 - 1.45 * (peak_frequency - 1.17);
    let narrowness = min(
        6.97 * pow(frequency_ratio, 4.06),
        9.77 * pow(max(frequency_ratio, 1.0), above_peak),
    );

    // Directly against the wind, the first factor is 0 give or take rounding. A lower limit keeps
    // short waves, which spread in all directions, from switching on and off there.
    let halfway = 0.5 * (wavevector / wavenumber + sea.wind / sqrt(speed_squared));
    let facing = pow(max(dot(halfway, halfway), 1e-10), narrowness);

    // Scale the directions to add up to 1. This stands in for a ratio of gamma functions
    // to within 0.3%.
    let direction = facing * sqrt(narrowness + 0.25 + 1.0 / (32.0 * narrowness + 14.64)) / 3.544907702;

    let square = wavenumber * wavenumber;
    return 0.5 * strength * sharpened * direction / (square * square);
}

/// Returns the starting size and phase of the wave at grid entry `index` in `xy`, and
/// those of the wave in the opposite direction in `zw`. Each is a complex number in metres. Store
/// the result for `ocean_fields`.
///
/// The same `index`, `tile` and `sea` always return the same value. When the wind
/// changes, compute all entries again. The random pattern stays, so a gradual
/// change of the wind reshapes the waves smoothly.
///
/// Returns zero for waves outside the tile's range of wavelengths, and in row and column
/// `points / 2`, where a wave can't be told from its opposite.
@must_use
public fn ocean_start(index: vec2u, tile: OceanTile, sea: OceanSea) -> vec4f {
    let wavevector = ocean_wavevector(index, tile);

    // Count a wave as exactly at a limit if it is within rounding of it. Then two tiles of different
    // sizes agree on which of them holds a wave at their shared limit.
    let waves = waves_per_tile(index, tile);
    let count_squared = dot(waves, waves);
    let limit = tile.size * tile.size * (1.0 + 1e-6);
    let in_range = count_squared * tile.shortest * tile.shortest <= limit
        && count_squared * tile.longest * tile.longest > limit;
    if !in_range || any(index == vec2u(tile.points / 2u)) {
        return vec4f(0.0);
    }

    // Each wave needs the random numbers of its opposite too.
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

/// Returns the angular frequency of a wave in radians per second, from its `wavenumber` in
/// radians per metre. The water must be deeper than half a wavelength.
///
/// The frequency is rounded so that the wave completes a whole number of cycles in
/// `repeat_time` seconds. This makes the entire sea repeat after that time, so you can wrap your
/// clock there without a jump. The rounding changes the speed of a wave by at most
/// `wavelength / (2 * repeat_time)`. With 1200 seconds, that is 0.3 m/s for a wave of 800 m, which
/// travels at 35 m/s.
@must_use
public fn ocean_frequency(wavenumber: f32, gravity: f32, repeat_time: f32) -> f32 {
    return tau / repeat_time * ocean_cycles(wavenumber, gravity, repeat_time);
}

// Returns the whole number of cycles that a wave completes in `repeat_time` seconds.
fn ocean_cycles(wavenumber: f32, gravity: f32, repeat_time: f32) -> f32 {
    return round(sqrt(gravity * wavenumber) * repeat_time / tau);
}

/// Returns the wave at grid entry `index` at time `time`, ready for the two passes of
/// `inverse_fft`. Transform each of the four columns separately, along the rows and then along
/// the columns of the grid. Then pass the four sums at each grid point to `ocean_surface`.
///
/// - `start`: the result of `ocean_start` for the same `index` and `tile`. If you make your own
///   waves, the entry at `(points - index) % points` must hold the same value with `xy` and `zw`
///   swapped. Row and column `points / 2` must be zero. Otherwise the four sums mix up their
///   results.
/// - `gravity`: the acceleration of gravity in m/s², as in `OceanSea`.
/// - `sharpness`: how far the water moves sideways. 0 leaves smooth, rounded waves, 1 gives
///   crests of natural sharpness, and values up to about 1.5 look stormier. Larger values make
///   the surface fold through itself.
/// - `repeat_time`: seconds after which the sea repeats, as in `ocean_frequency`. Use 100 to
///   10,000. Try 1200. A shorter time distorts the speed of long waves. A longer one makes short
///   ripples move in visible jerks, because time itself is rounded.
/// - `time`: seconds from 0 to `repeat_time`. Wrap your clock to stay in this range.
///
/// The result includes the factor of `points * points` that cancels the scaling of the two
/// inverse transforms.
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

/// Returns the unit normal of the displaced surface. Add up all tiles first.
///
/// It points up, except where the surface has folded over itself. Returns straight up
/// where the surface is squeezed to a point.
@must_use
public fn ocean_normal(surface: OceanSurface) -> vec3f {
    let along_x = vec3f(1.0 + surface.stretch.x, surface.slopes.x, surface.stretch.z);
    let along_z = vec3f(surface.stretch.z, surface.slopes.y, 1.0 + surface.stretch.y);
    return normalize_or_vec3f(cross(along_z, along_x), vec3f(0.0, 1.0, 0.0));
}

/// Returns the area that a small patch of water covers, seen from above, divided by its area at
/// rest. It is 1 on still water and less on crests, where the water is squeezed together. Below
/// 0, the surface has folded over itself.
///
/// Add up all tiles first, because waves from different tiles can fold the surface together
/// where neither does alone.
@must_use
public fn ocean_fold(surface: OceanSurface) -> f32 {
    let squeezed = 1.0 + surface.stretch.xy;
    return squeezed.x * squeezed.y - surface.stretch.z * surface.stretch.z;
}

/// Returns the amount of foam after `dt` seconds, from 0 for clear water to 1 for full cover.
///
/// Foam appears at once where `fold` drops below `material.start`, and fades afterwards. Pass
/// the `foam` from the previous step and the current `ocean_fold` for the same bit of water.
/// Start with 0.
///
/// Any `dt` of 0 or more is safe. Fading doesn't depend on the frame rate, but long steps can
/// miss the moment when a fast crest passes.
@must_use
public fn ocean_foam_step(foam: f32, fold: f32, material: OceanFoam, dt: f32) -> f32 {
    let fresh = saturate((material.start - fold) / (material.start - material.full));
    return max(foam * exp(-dt / material.lifetime), fresh);
}
