//! Build the ocean surface from wind-driven waves. Run `start_waves` when the wind changes,
//! then `add_rows` and `add_columns` in that order every frame.

public import workgroup::context::WORKGROUP_SIZE;
import gale_physics::effects::ocean::{ocean_fields, ocean_start, ocean_surface};
import nibe_gpu::collectives::fft::{fft_index, inverse_fft};
import package::ocean_scene::{OceanScene, open_sea, points, repeat_time, tiles};
import workgroup::context::WorkgroupContext;

@group(0) @binding(0) var<uniform> scene: OceanScene;
@group(0) @binding(1) var<storage, read_write> starts: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> sums: array<mat4x2f>;

// Each texture has one layer per tile. `displacement` stores movement along x, y and z.
// `slopes` stores both height slopes and the stretch along x and z. `details` stores the
// crosswise stretch and squared slope so smaller copies retain information about roughness.
@group(0) @binding(3) var displacement: texture_storage_2d_array<rgba32float, write>;
@group(0) @binding(4) var slopes: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(5) var details: texture_storage_2d_array<rgba16float, write>;

fn entry(place: vec2u, tile: u32) -> u32 {
    return (tile * points + place.y) * points + place.x;
}

// Run once at the start and whenever the wind changes.
@compute @workgroup_size(8, 8)
fn start_waves(@builtin(global_invocation_id) id: vec3u) {
    // Raise the big waves most and leave the ripples alone, so the surface doesn't get too rough.
    let share = array(1.0, 0.4, 0.0)[id.z];
    let scale = mix(1.0, scene.wave_scale, share);
    starts[entry(id.xy, id.z)] = scale * ocean_start(id.xy, tiles[id.z], open_sea(scene));
}

// Transform one row or column together. Each invocation handles four points and computes four
// sums per point.
fn add_line(line: ptr<function, array<mat4x2f, 4>>, ctx: WorkgroupContext) {
    for (var field = 0u; field < 4u; field++) {
        let waves = mat4x2f((*line)[0][field], (*line)[1][field], (*line)[2][field], (*line)[3][field]);
        let sum = inverse_fft(waves, points, ctx);
        for (var k = 0u; k < 4u; k++) {
            (*line)[k][field] = sum[k];
        }
    }
}

// Dispatch one workgroup per row and tile.
@compute @workgroup_size(WORKGROUP_SIZE)
fn add_rows(ctx: WorkgroupContext, @builtin(workgroup_id) id: vec3u) {
    var line: array<mat4x2f, 4>;
    for (var k = 0u; k < 4u; k++) {
        let place = vec2u(fft_index(k, points, ctx), id.x);
        let start = starts[entry(place, id.y)];
        line[k] = ocean_fields(start, place, tiles[id.y], 9.81, scene.sharpness, repeat_time, scene.time);
    }
    add_line(&line, ctx);
    for (var k = 0u; k < 4u; k++) {
        sums[entry(vec2u(fft_index(k, points, ctx), id.x), id.y)] = line[k];
    }
}

// Dispatch one workgroup per column and tile.
@compute @workgroup_size(WORKGROUP_SIZE)
fn add_columns(ctx: WorkgroupContext, @builtin(workgroup_id) id: vec3u) {
    var line: array<mat4x2f, 4>;
    for (var k = 0u; k < 4u; k++) {
        line[k] = sums[entry(vec2u(id.x, fft_index(k, points, ctx)), id.y)];
    }
    add_line(&line, ctx);
    for (var k = 0u; k < 4u; k++) {
        let place = vec2u(id.x, fft_index(k, points, ctx));
        let surface = ocean_surface(line[k]);
        textureStore(displacement, place, id.y, vec4f(surface.displacement, 0.0));
        textureStore(slopes, place, id.y, vec4f(surface.slopes, surface.stretch.xy));
        textureStore(details, place, id.y, vec4f(surface.stretch.z, dot(surface.slopes, surface.slopes), 0.0, 0.0));
    }
}
