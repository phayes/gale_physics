//! Draw flames and mist over the finished scene in two passes.
//!
//! `march` renders at half resolution. It steps along each view ray until it meets a solid object
//! and stores the light it collects. `blend` then lays the result over the full-size picture. Both
//! draw three vertices with `screen_vertex`.

import gale_physics::effects::ember::{blackbody_brightness, blackbody_colour};
import gale_physics::effects::flame::{flame_bounds, flame_part, flame_sample};
import gale_physics::effects::mist::{MistCell, mist_density};
import nibe_gpu::colour::tone_map::tone_map_aces_narkowicz_vec3f;
import nibe_gpu::colour::transfer::srgb_decode_vec3f;
import nibe_gpu::geom::box::{Box_3d_f32, box_ray_interval_3d};
import nibe_gpu::hash::float::hash_to_unit_f32;
import nibe_gpu::hash::vector::pcg2d;
import nibe_gpu::light::medium::beer_lambert;
import nibe_gpu::math::interpolation::bilinear_f32;
import nibe_gpu::memory::index::flatten_2d;
import package::campfire::{campfire, campfire_centre, campfire_flame, campfire_reach};
import package::lighting::{firelight, lit_colour};
import package::mist::{mist_grid_place, mist_layer, mist_size};
import package::scene::{Scene, capsule_surface};

@group(0) @binding(0) var<uniform> scene: Scene;
/// Depth of the finished scene.
@group(0) @binding(15) var scene_depth: texture_depth_multisampled_2d;
/// The outputs of `march`, read by `blend`.
@group(0) @binding(16) var gas_light: texture_2d<f32>;
@group(0) @binding(17) var gas_distance: texture_2d<f32>;
@group(0) @binding(19) var<storage> mist_cells: array<MistCell>;

// Number of samples along each view ray.
const flame_steps = 64u;
const mist_steps = 24u;
// Extinction per metre of the thickest flames and of an even layer of mist at the ground.
const flame_thickness = 4.0;
const mist_thickness = 0.35;

struct Gas {
    // Linear light from the gas, then the share of the background that shows through.
    @location(0) light: vec4f,
    // Distance along the view direction where the ray left the gas or met a solid object, in metres.
    @location(1) distance: f32,
}

// Cover the whole picture with one triangle.
@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Collect the light of the flames and mist in front of each block of 2 by 2 pixels.
@fragment
fn march(@builtin(position) position: vec4f) -> Gas {
    let cell = vec2u(position.xy);
    let block = cell * 2u;
    let ray = view_ray((vec2f(block) + 1.0) / vec2f(textureDimensions(scene_depth)));
    let span = gas_span(ray);
    if span.x >= span.y {
        return Gas(vec4f(0.0, 0.0, 0.0, 1.0), 0.0);
    }

    // Stop at the nearest object in every other block, as on a chessboard, and at the farthest in the
    // rest. Then `blend` finds a match both for thin objects, such as grass, and for what is behind.
    let hits = vec4f(
        pixel_distance(block),
        pixel_distance(block + vec2u(1u, 0u)),
        pixel_distance(block + vec2u(0u, 1u)),
        pixel_distance(block + vec2u(1u, 1u)),
    );
    let nearest = min(min(hits.x, hits.y), min(hits.z, hits.w));
    let farthest = max(max(hits.x, hits.y), max(hits.z, hits.w));
    let hit = select(farthest, nearest, ((cell.x + cell.y) & 1u) == 0u);
    let stop = clamp(hit, span.x, span.y);

    // Start at a different place in the first step for each pixel, which hides the gaps between
    // samples. Keep the pattern still, so it doesn't shimmer.
    let start = hash_to_unit_f32(pcg2d(vec2u(position.xy)).x);
    let fire = fire_span(ray);
    let flames = march_flames(ray, vec2f(fire.x, min(fire.y, hit)), start);
    let layer = mist_span(ray);
    let end = min(layer.y, hit);
    if layer.x >= end {
        return Gas(flames, stop);
    }

    // Lengthen the steps through the mist with distance, as detail gets smaller on the screen. Add
    // the flames once the steps have passed them.
    let growth = pow(end / layer.x, 1.0 / f32(mist_steps));
    let middle = 0.5 * (fire.x + min(fire.y, hit));
    var passed_fire = fire.x >= fire.y;
    var gas = vec4f(0.0, 0.0, 0.0, 1.0);
    var near = layer.x;
    for (var i = 0u; i < mist_steps; i++) {
        let far = near * growth;
        let along = mix(near, far, start);
        if !passed_fire && along > middle {
            gas = behind(gas, flames);
            passed_fire = true;
        }
        gas = behind(gas, mist_light(scene.camera + along * ray, (far - near) * length(ray)));
        near = far;
    }
    if !passed_fire {
        gas = behind(gas, flames);
    }
    return Gas(gas, stop);
}

// Returns the light and the share of the background that shows through for gas seen through other gas
// in front of it.
fn behind(front: vec4f, back: vec4f) -> vec4f {
    return vec4f(front.rgb + front.a * back.rgb, front.a * back.a);
}

// Returns the light of the flames along part of a view ray, and the share of the background that
// shows through. Give the first sample a random share `start` of a step.
fn march_flames(ray: vec3f, span: vec2f, start: f32) -> vec4f {
    let stride = (span.y - span.x) / f32(flame_steps);
    var light = vec3f(0.0);
    var clear = 1.0;
    for (var i = 0u; i < flame_steps && stride > 0.0; i++) {
        let point = scene.camera + (span.x + (f32(i) + start) * stride) * ray;
        let parted = flame_part(point, capsule_surface(scene, point), campfire_reach);
        let gas = flame_sample(parted.point - campfire_centre, campfire_flame, campfire.flames);
        let weights = beer_lambert(flame_thickness * parted.share * gas.density * stride * length(ray));
        let glow = blackbody_colour(gas.temperature) * blackbody_brightness(gas.temperature, 1900.0);
        light += clear * weights.opacity * glow;
        clear *= weights.transmittance;
    }
    return vec4f(expose(4.5 * light), clear);
}

// Returns the light that `length` metres of mist around `point` scatter towards the camera, and the
// share of the background that shows through.
fn mist_light(point: vec3f, length: f32) -> vec4f {
    // Blend the four nearest cells of the grid.
    let place = mist_grid_place(point.xz);
    let low = min(vec2u(place), mist_size - 2u);
    let first = flatten_2d(low, mist_size);
    let excess = bilinear_f32(
        mist_cells[first].excess,
        mist_cells[first + 1u].excess,
        mist_cells[first + mist_size.x].excess,
        mist_cells[first + mist_size.x + 1u].excess,
        place - vec2f(low),
    );
    let density = mist_density(point, point.y, excess, mist_layer, scene.mist_drift);
    let weights = beer_lambert(mist_thickness * density * length);
    const white = vec3f(0.80, 0.84, 0.88);
    let colour = srgb_decode_vec3f(lit_colour(scene, white, white, firelight(scene, point, vec3f(0.0))));
    return vec4f(weights.opacity * colour, weights.transmittance);
}

// Lay the gas over the scene. Draw to an sRGB view of the picture, so that light adds up in linear
// colour, with a blend that keeps the share of the background given by alpha.
@fragment
fn blend(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let span = gas_span(view_ray(position.xy / vec2f(textureDimensions(scene_depth))));
    if span.x >= span.y {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // Load the four nearest blocks, with their shares by distance on the screen.
    let place = position.xy * 0.5 - 0.5;
    let last = vec2i(textureDimensions(gas_light)) - 1;
    let share = fract(place);
    var lights: array<vec4f, 4>;
    var stops: vec4f;
    var shares: vec4f;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2u(i & 1u, i >> 1u);
        let block = clamp(vec2i(floor(place)) + vec2i(corner), vec2i(0), last);
        let sides = mix(1.0 - share, share, vec2f(corner));
        lights[i] = textureLoad(gas_light, block, 0);
        stops[i] = textureLoad(gas_distance, block, 0).x;
        shares[i] = sides.x * sides.y + 1e-3;
    }

    // Mix the blocks for each depth sample of this pixel. Favour blocks that stopped at the same
    // distance, so the gas ends sharply at the edges of objects. Objects behind all the gas count
    // as the same distance.
    let samples = textureNumSamples(scene_depth);
    var gas = vec4f(0.0);
    for (var i = 0u; i < samples; i++) {
        let hit = view_distance(textureLoad(scene_depth, vec2u(position.xy), i));
        if hit <= span.x {
            gas.a += 1.0;
            continue;
        }
        let apart = abs(stops - min(hit, span.y)) + 0.01 * hit;
        let weights = shares / (apart * apart);
        let mixed = lights[0] * weights.x + lights[1] * weights.y + lights[2] * weights.z + lights[3] * weights.w;
        gas += mixed / dot(weights, vec4f(1.0));
    }
    return gas / f32(samples);
}

// Returns where a view ray enters and leaves the space that flames or mist can reach. The first value
// is larger if it misses.
fn gas_span(ray: vec3f) -> vec2f {
    let fire = fire_span(ray);
    let layer = mist_span(ray);
    if fire.x >= fire.y {
        return layer;
    }
    if layer.x >= layer.y {
        return fire;
    }
    return vec2f(min(fire.x, layer.x), max(fire.y, layer.y));
}

// Returns where a view ray enters and leaves the lowest metres of air, up to 40 m away. The first
// value is larger if it misses.
fn mist_span(ray: vec3f) -> vec2f {
    if scene.has_mist == 0u {
        return vec2f(1.0, 0.0);
    }
    const layer = Box_3d_f32(vec3f(-60.0, 0.0, -60.0), vec3f(60.0, 1.6, 60.0));
    return box_ray_interval_3d(layer, scene.camera, ray, 0.1, 40.0);
}

// Returns where a view ray enters and leaves the space that flames can reach. The first value is
// larger if it misses.
fn fire_span(ray: vec3f) -> vec2f {
    if scene.has_fire == 0u {
        return vec2f(1.0, 0.0);
    }

    // Make room for flames that the capsule pushes aside.
    var box = flame_bounds(campfire_flame, campfire.flames);
    let is_parted = capsule_surface(scene, campfire_centre).distance < 3.0;
    let room = select(0.0, campfire_reach, is_parted);
    box.low -= room;
    box.high += room;
    return box_ray_interval_3d(box, scene.camera - campfire_centre, ray, 0.0, 100.0);
}

// Returns linear light as a camera shows it. Very bright orange turns yellow, as in photographs of
// fires.
fn expose(light: vec3f) -> vec3f {
    const spill = mat3x3f(
        0.930, 0.060, 0.020,
        0.045, 0.900, 0.030,
        0.025, 0.050, 0.950,
    );
    return tone_map_aces_narkowicz_vec3f(spill * light);
}

// Returns the ray through a place in the picture, from (0, 0) at the top left to (1, 1). One unit
// along it moves one metre in the view direction.
fn view_ray(place: vec2f) -> vec3f {
    // The first, second and last rows of the matrix point right, up and forward.
    let rows = transpose(scene.view_projection);
    let right = rows[0].xyz / dot(rows[0].xyz, rows[0].xyz);
    let up = rows[1].xyz / dot(rows[1].xyz, rows[1].xyz);
    return rows[3].xyz + (2.0 * place.x - 1.0) * right + (1.0 - 2.0 * place.y) * up;
}

// Returns the distance along the view direction to the nearest object in a pixel, in metres.
fn pixel_distance(pixel: vec2u) -> f32 {
    let place = min(pixel, textureDimensions(scene_depth) - 1u);
    var depth = 1.0;
    for (var i = 0u; i < textureNumSamples(scene_depth); i++) {
        depth = min(depth, textureLoad(scene_depth, place, i));
    }
    return view_distance(depth);
}

// Returns the distance along the view direction for a value from the depth buffer, in metres.
fn view_distance(depth: f32) -> f32 {
    // Undo the projection. Depth is `far / (far - near) * (1 - near / distance)`.
    let slope = dot(transpose(scene.view_projection)[2].xyz, transpose(scene.view_projection)[3].xyz);
    let offset = (scene.view_projection * vec4f(scene.camera, 1.0)).z;
    return offset / min(depth - slope, -1e-6);
}
