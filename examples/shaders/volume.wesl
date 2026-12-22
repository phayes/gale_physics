//! Draw flames over the finished scene in two passes.
//!
//! Run `march` at half resolution to collect light along each ray through the flame, stopping
//! at solid objects. Then run `blend` at full resolution to add the flames to the scene.
//! Draw three vertices with `screen_vertex` in each pass.

import gale_physics::effects::ember::{blackbody_brightness, blackbody_colour};
import gale_physics::effects::flame::{flame_bounds, flame_part, flame_sample};
import nibe_gpu::colour::tone_map::tone_map_aces_narkowicz_vec3f;
import nibe_gpu::geom::box::box_ray_interval_3d;
import nibe_gpu::hash::float::hash_to_unit_f32;
import nibe_gpu::hash::vector::pcg2d;
import nibe_gpu::light::medium::beer_lambert;
import package::campfire::{campfire, campfire_centre, campfire_flame, campfire_reach};
import package::scene::{Scene, capsule_surface};

@group(0) @binding(0) var<uniform> scene: Scene;
/// Depth of the finished scene.
@group(0) @binding(15) var scene_depth: texture_depth_multisampled_2d;
/// The outputs of `march`, read by `blend`.
@group(0) @binding(16) var gas_light: texture_2d<f32>;
@group(0) @binding(17) var gas_distance: texture_2d<f32>;

// Number of samples along each view ray.
const flame_steps = 64u;
// Optical depth per metre where the gas has density 1.
const flame_thickness = 4.0;

struct Gas {
    // RGB holds the flame's light. Alpha is the fraction of background light that gets through.
    @location(0) light: vec4f,
    // Object depth in metres along the camera's forward axis, clamped to the flame's box.
    // Zero marks a ray that misses the box.
    @location(1) distance: f32,
}

// Cover the whole picture with one triangle.
@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Collect the light of the flames in front of each block of 2 by 2 pixels.
@fragment
fn march(@builtin(position) position: vec4f) -> Gas {
    let cell = vec2u(position.xy);
    let block = cell * 2u;
    let ray = view_ray((vec2f(block) + 1.0) / vec2f(textureDimensions(scene_depth)));
    let span = fire_span(ray);
    if span.x >= span.y {
        return Gas(vec4f(0.0, 0.0, 0.0, 1.0), 0.0);
    }

    // Alternate between the nearest and farthest depths in a checkerboard pattern.
    // This gives `blend` samples for both thin blades of grass and the scene behind them.
    var range = vec2f(1.0, 0.0);
    for (var i = 0u; i < 4u; i++) {
        let depths = pixel_depths(block + vec2u(i & 1u, i >> 1u));
        range = vec2f(min(range.x, depths.x), max(range.y, depths.y));
    }
    let hit = view_distance(select(range.y, range.x, ((cell.x + cell.y) & 1u) == 0u));
    return Gas(collect(ray, vec2f(span.x, min(span.y, hit)), cell), clamp(hit, span.x, span.y));
}

// Returns the light of the flames along part of a view ray, and the share of the background that
// shows through.
fn collect(ray: vec3f, span: vec2f, pixel: vec2u) -> vec4f {
    // Start at a different place in the first step for each pixel, which hides the gaps between
    // samples. Keep the pattern still, so it doesn't shimmer.
    let start = hash_to_unit_f32(pcg2d(pixel).x);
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

// Draw to an sRGB view so blending happens in linear colour. Use source factor `one`
// and destination factor `src-alpha` to keep the visible fraction of the background.
@fragment
fn blend(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let ray = view_ray(position.xy / vec2f(textureDimensions(scene_depth)));
    let span = fire_span(ray);
    if span.x >= span.y {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // Weight the four nearest blocks by how close they are to this pixel on screen.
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
    var unmatched = 0.0;
    var unmatched_hit = 100.0;
    for (var i = 0u; i < samples; i++) {
        let hit = view_distance(textureLoad(scene_depth, vec2u(position.xy), i));
        if hit <= span.x {
            gas.a += 1.0;
            continue;
        }
        let apart = abs(stops - min(hit, span.y)) + 0.01 * hit;
        if all(apart > vec4f(0.06 * hit)) {
            unmatched += 1.0;
            unmatched_hit = min(unmatched_hit, hit);
            continue;
        }
        let weights = shares / (apart * apart);
        let mixed = lights[0] * weights.x + lights[1] * weights.y + lights[2] * weights.z + lights[3] * weights.w;
        gas += mixed / dot(weights, vec4f(1.0));
    }

    // A thin object may be missing from all four blocks. Trace one more ray for all
    // unmatched samples in this pixel, stopping at the nearest unmatched depth.
    if unmatched > 0.0 {
        gas += unmatched * collect(ray, vec2f(span.x, min(span.y, unmatched_hit)), vec2u(position.xy));
    }
    return gas / f32(samples);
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

// Compress bright colours for display. Let bright orange turn yellow as in a photograph.
fn expose(light: vec3f) -> vec3f {
    const spill = mat3x3f(
        0.930, 0.060, 0.020,
        0.045, 0.900, 0.030,
        0.025, 0.050, 0.950,
    );
    return tone_map_aces_narkowicz_vec3f(spill * light);
}

// Return the ray through `place`, from (0, 0) at top left to (1, 1) at bottom right.
// Each unit advances one metre along the camera's forward axis. Multiply by the ray's
// length to convert a depth interval to metres travelled along the ray.
fn view_ray(place: vec2f) -> vec3f {
    // The first, second and last rows of the matrix point right, up and forward.
    let rows = transpose(scene.view_projection);
    let right = rows[0].xyz / dot(rows[0].xyz, rows[0].xyz);
    let up = rows[1].xyz / dot(rows[1].xyz, rows[1].xyz);
    return rows[3].xyz + (2.0 * place.x - 1.0) * right + (1.0 - 2.0 * place.y) * up;
}

// Returns the smallest and the largest depth in a pixel.
fn pixel_depths(pixel: vec2u) -> vec2f {
    let place = min(pixel, textureDimensions(scene_depth) - 1u);
    var range = vec2f(1.0, 0.0);
    for (var i = 0u; i < textureNumSamples(scene_depth); i++) {
        let depth = textureLoad(scene_depth, place, i);
        range = vec2f(min(range.x, depth), max(range.y, depth));
    }
    return range;
}

// Returns the distance along the view direction for a value from the depth buffer, in metres.
fn view_distance(depth: f32) -> f32 {
    // Undo the projection. Depth is `far / (far - near) * (1 - near / distance)`.
    let slope = dot(transpose(scene.view_projection)[2].xyz, transpose(scene.view_projection)[3].xyz);
    let offset = (scene.view_projection * vec4f(scene.camera, 1.0)).z;
    return offset / min(depth - slope, -1e-6);
}
