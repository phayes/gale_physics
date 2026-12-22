// Build three ocean tiles in storage buffers. Set up the waves, sum them along rows and
// columns, then write the surface normal and foam coverage for each output point.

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
import workgroup::context::WorkgroupContext;

const points = 256u;
const tiles = array<OceanTile, 3>(
    OceanTile(800.0, points, 16.0, 1e6, 1u),
    OceanTile(120.0, points, 2.4, 16.0, 2u),
    OceanTile(18.0, points, 0.25, 2.4, 3u),
);

struct Sea {
    sea: OceanSea,
    sharpness: f32,
    repeat_time: f32,
    time: f32,
    dt: f32,
}

@group(0) @binding(0) var<uniform> settings: Sea;
@group(0) @binding(1) var<storage, read_write> starts: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> sums: array<mat4x2f>;
@group(0) @binding(3) var<storage, read_write> foam: array<f32>;
@group(0) @binding(4) var<storage, read_write> normals: array<vec4f>;

fn entry(place: vec2u, tile: u32) -> u32 {
    return (tile * points + place.y) * points + place.x;
}

@compute @workgroup_size(8, 8)
fn start_waves(@builtin(global_invocation_id) id: vec3u) {
    starts[entry(id.xy, id.z)] = ocean_start(id.xy, tiles[id.z], settings.sea);
}

// Transforms four grid points for all four sums.
fn add_line(lines: ptr<function, array<mat4x2f, 4>>, ctx: WorkgroupContext) {
    for (var field = 0u; field < 4u; field++) {
        let line = mat4x2f((*lines)[0][field], (*lines)[1][field], (*lines)[2][field], (*lines)[3][field]);
        let sum = inverse_fft(line, points, ctx);
        for (var k = 0u; k < 4u; k++) {
            (*lines)[k][field] = sum[k];
        }
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn add_rows(ctx: WorkgroupContext, @builtin(workgroup_id) id: vec3u) {
    var lines: array<mat4x2f, 4>;
    for (var k = 0u; k < 4u; k++) {
        let place = vec2u(fft_index(k, points, ctx), id.x);
        lines[k] = ocean_fields(
            starts[entry(place, id.y)],
            place,
            tiles[id.y],
            settings.sea.gravity,
            settings.sharpness,
            settings.repeat_time,
            settings.time,
        );
    }
    add_line(&lines, ctx);
    for (var k = 0u; k < 4u; k++) {
        sums[entry(vec2u(fft_index(k, points, ctx), id.x), id.y)] = lines[k];
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn add_columns(ctx: WorkgroupContext, @builtin(workgroup_id) id: vec3u) {
    var lines: array<mat4x2f, 4>;
    for (var k = 0u; k < 4u; k++) {
        lines[k] = sums[entry(vec2u(id.x, fft_index(k, points, ctx)), id.y)];
    }
    add_line(&lines, ctx);
    for (var k = 0u; k < 4u; k++) {
        sums[entry(vec2u(id.x, fft_index(k, points, ctx)), id.y)] = lines[k];
    }
}

// Write a square of the sea with points 10 cm apart. Each tile repeats across it.
@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) id: vec3u) {
    let rest = 0.1 * vec2f(id.xy);
    var surface = OceanSurface();
    for (var tile = 0u; tile < 3u; tile++) {
        let nearest = vec2u(round(rest * f32(points) / tiles[tile].size)) % points;
        surface = ocean_surface_add(surface, ocean_surface(sums[entry(nearest, tile)]));
    }
    let i = entry(id.xy, 0u);
    foam[i] = ocean_foam_step(foam[i], ocean_fold(surface), OceanFoam(0.7, 0.4, 3.0), settings.dt);
    normals[i] = vec4f(ocean_normal(surface), surface.displacement.y);
}

// Write the direction, frequency and strength of the waves in one row.
@compute @workgroup_size(64)
fn list_waves(@builtin(global_invocation_id) id: vec3u) {
    let wavevector = ocean_wavevector(vec2u(id.x % points, 1u), tiles[0]);
    let frequency = ocean_frequency(length(wavevector), settings.sea.gravity, settings.repeat_time);
    normals[id.x] = vec4f(wavevector, frequency, ocean_spectrum(wavevector, settings.sea));
}
