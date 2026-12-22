//! Draw the sky and the sea.

import gale_physics::effects::ocean::{OceanSurface, ocean_fold, ocean_normal, ocean_surface_add};
import nibe_gpu::noise::gradient::gradient_noise_2d;
import package::ocean_sample::{displacement_at, stored_surface, tile_uv};
import package::ocean_scene::{OceanScene, View, foam_cells, foam_spacing, view_angle};

@group(0) @binding(0) var<uniform> scene: OceanScene;
@group(0) @binding(1) var<storage, read> view: View;
@group(0) @binding(2) var displacement: texture_2d_array<f32>;
@group(0) @binding(3) var slopes: texture_2d_array<f32>;
@group(0) @binding(4) var details: texture_2d_array<f32>;
@group(0) @binding(5) var lingering: texture_2d<f32>;
@group(0) @binding(6) var repeating: sampler;

const pi = 3.141592653589793;
const sun = vec3f(0.349, 0.299, -0.888);
const sunlight = vec3f(1.0, 0.86, 0.66);

// ---- Sky ----

// Returns the light from the sky without clouds, in linear RGB.
fn clear_sky(direction: vec3f) -> vec3f {
    let height = saturate(direction.y);
    let low = pow(1.0 - height, 5.0);
    let fair = mix(vec3f(0.16, 0.34, 0.66), vec3f(0.70, 0.80, 0.90), low);
    let grey = mix(vec3f(0.07, 0.09, 0.12), vec3f(0.33, 0.37, 0.40), pow(1.0 - height, 7.0));
    let facing = max(dot(direction, sun), 0.0);
    let glow = 0.35 * pow(facing, 12.0) + 0.25 * pow(facing, 80.0);
    return mix(fair, grey, 0.85 * scene.storm) + sunlight * glow * (1.0 - 0.7 * scene.storm);
}

fn sky(direction: vec3f) -> vec3f {
    let base = clear_sky(direction);
    let disc = smoothstep(0.99985, 0.99992, dot(direction, sun)) * (1.0 - scene.storm);

    // Project the clouds onto a flat layer that drifts with the wind.
    let place = direction.xz / max(direction.y + 0.06, 0.02) * 1.3 - scene.wind * scene.time * 0.0012;
    var cloud = 0.0;
    var size = 1.0;
    for (var i = 0u; i < 5u; i++) {
        cloud += gradient_noise_2d(place / size + f32(i) * 7.3, i) * size;
        size *= 0.5;
    }

    // Fair weather has separate white clouds. A storm covers the sky, darkest where the clouds
    // are thickest.
    let cover = smoothstep(0.12 - 0.72 * scene.storm, 0.55 - 0.75 * scene.storm, cloud);
    let heavy = mix(vec3f(0.24, 0.27, 0.31), vec3f(0.045, 0.055, 0.075), smoothstep(-0.35, 0.45, cloud));
    let lit = mix(vec3f(0.95, 0.93, 0.90), heavy, scene.storm);
    let fade = smoothstep(0.0, 0.18, direction.y);
    return mix(base + 12.0 * sunlight * disc, lit, cover * fade * 0.8);
}

// Returns linear RGB from 0 to 1 for the screen.
fn exposed(light: vec3f) -> vec4f {
    return vec4f(1.0 - exp(-1.5 * light), 1.0);
}

struct SkyPoint {
    @builtin(position) clip: vec4f,
    @location(0) direction: vec3f,
}

@vertex
fn sky_vertex(@builtin(vertex_index) i: u32) -> SkyPoint {
    let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0;
    let spread = tan(0.5 * view_angle) * vec2f(scene.aspect, 1.0);
    return SkyPoint(vec4f(corner, 0.0, 1.0), view.axes * vec3f(corner * spread, -1.0));
}

@fragment
fn paint_sky(point: SkyPoint) -> @location(0) vec4f {
    return exposed(sky(normalize(point.direction)));
}

// ---- Sea ----

// Square rings of patches surround the camera. Each ring is twice as wide and half as fine as
// the one inside it. A ring has 16 by 16 patches of 8 by 8 cells, without those that the
// finer ring covers. Match the numbers in `demo/ocean.js`.
const patch_cells = 8.0;
const ring_patches = 16u;
const finest_cell = 0.25;

struct WaterPoint {
    @builtin(position) clip: vec4f,
    @location(0) position: vec3f,
    @location(1) rest: vec2f,
}

fn ring_centre(cell: f32) -> vec2f {
    // Snap to the patches of the next ring, so its hole always fits.
    let snap = 2.0 * patch_cells * cell;
    return round(view.eye.xz / snap) * snap;
}

@vertex
fn water_vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> WaterPoint {
    let ring = instance / (ring_patches * ring_patches);
    let in_ring = instance % (ring_patches * ring_patches);
    let cell = finest_cell * f32(1u << ring);
    let patch_size = patch_cells * cell;
    let half_width = 0.5 * f32(ring_patches) * patch_size;
    let corner = ring_centre(cell) - half_width + patch_size * vec2f(vec2u(in_ring % ring_patches, in_ring / ring_patches));

    // Leave the middle to the finer ring.
    let inner = corner + 0.5 * patch_size - ring_centre(0.5 * cell);
    if ring > 0u && all(abs(inner) < vec2f(0.5 * half_width)) {
        return WaterPoint(vec4f(0.0, 0.0, 2.0, 1.0), vec3f(0.0), vec2f(0.0));
    }

    // Towards the outer edge, slide every second point onto its neighbour. There the mesh
    // matches the coarser ring without cracks.
    let step = vec2u(vertex % 9u, vertex / 9u);
    var rest = corner + cell * vec2f(step);
    let from_eye = abs(rest - view.eye.xz);
    let blend = saturate((max(from_eye.x, from_eye.y) / cell - 40.0) / 14.0);
    rest -= cell * blend * vec2f(step & vec2u(1u));

    let moved = displacement_at(displacement, rest, cell * (1.0 + blend));
    let position = vec3f(rest.x, 0.0, rest.y) + moved;
    return WaterPoint(view.clip * vec4f(position, 1.0), position, rest);
}

// Returns the pattern of thin bubbles and gaps in foam, from 0 to about 1. Patterns finer
// than `width` metres are left out.
fn foam_pattern(rest: vec2f, width: f32) -> f32 {
    let bend = 0.35 * vec2f(gradient_noise_2d(rest * 1.1, 5u), gradient_noise_2d(rest * 1.1, 6u));
    let place = rest + bend;
    let wide = abs(gradient_noise_2d(place * 1.3, 7u)) * 2.6;
    let fine = abs(gradient_noise_2d(place * 4.1, 8u)) * 2.6;
    let finest = abs(gradient_noise_2d(place * 11.0, 9u)) * 2.6;
    let detail = 0.42 * mix(0.45, wide, saturate(0.5 / width))
        + 0.36 * mix(0.45, fine, saturate(0.16 / width))
        + 0.22 * mix(0.45, finest, saturate(0.06 / width));
    return detail;
}

@fragment
fn paint_water(point: WaterPoint) -> @location(0) vec4f {
    // Add up the slopes and stretch of all tiles. The roughness is the part of the slopes that
    // is too fine to see from here.
    var surface = OceanSurface();
    var roughness = 0.0;
    for (var tile = 0u; tile < 3u; tile++) {
        let uv = tile_uv(point.rest, tile);
        let part_slopes = textureSample(slopes, repeating, uv, tile);
        let part_details = textureSample(details, repeating, uv, tile);
        surface = ocean_surface_add(surface, stored_surface(part_slopes, part_details));
        roughness += max(part_details.y - dot(part_slopes.xy, part_slopes.xy), 0.0);
    }
    let foam_size = foam_spacing * f32(foam_cells);
    let stored_foam = textureSample(lingering, repeating, point.rest / foam_size).x;
    let width = max(length(fwidth(point.rest)), 1e-4);

    let to_eye = view.eye - point.position;
    let distance = length(to_eye);
    let towards = to_eye / distance;
    let fold = ocean_fold(surface);

    // Turn normals that face away back to the edge, where the wave hides them.
    var normal = ocean_normal(surface);
    normal = select(normal, -normal, normal.y < 0.0);
    normal = normalize(normal + towards * max(0.03 - dot(normal, towards), 0.0));
    let facing = clamp(dot(normal, towards), 0.02, 1.0);

    // Rough water seen at a low angle reflects less than a mirror would.
    let slope = sqrt(roughness);
    let mirror = 0.02 + 0.98 * pow(1.0 - facing, 5.0 * exp(-2.69 * slope)) / (1.0 + 22.7 * slope * sqrt(slope));
    var bounce = reflect(-towards, normal);
    bounce.y = abs(bounce.y) + 0.35 * slope;
    let reflected = clear_sky(normalize(bounce));

    // The sun's glint widens with the roughness.
    let middle = normalize(towards + sun);
    let across = max(dot(normal, middle), 1e-3);
    let spread = 0.5 * roughness + 0.0008;
    let squared = across * across;
    let glint = min(0.05 * exp(-(1.0 / squared - 1.0) / spread) / (pi * spread * squared * squared), 8.0);

    // Light shines through crests between the eye and the sun, and brightens high water.
    let speed_squared = dot(scene.wind, scene.wind);
    let crest = saturate(0.4 + 0.5 * point.position.y / (0.028 * speed_squared + 0.4));
    let flat_sun = normalize(vec3f(sun.x, 0.0, sun.z));
    let through = pow(max(-dot(towards, flat_sun), 0.0), 2.0) * crest * crest * (1.0 - facing);
    let deep = mix(vec3f(0.008, 0.045, 0.072), vec3f(0.010, 0.034, 0.045), scene.storm);
    let green = mix(vec3f(0.05, 0.30, 0.26), vec3f(0.05, 0.20, 0.17), scene.storm);
    let body = deep * (0.7 + 0.9 * crest) + green * (0.18 * crest * crest * max(dot(normal, sun), 0.0) + 0.9 * through);
    var light = mix(body, reflected, mirror) + sunlight * glint * (1.0 - 0.85 * scene.storm);

    // New foam covers folding crests everywhere. Near the camera, older foam remains behind them.
    if scene.has_foam == 1u {
        let fresh = saturate((0.64 - fold) / sqrt(0.07 + 3.0 * roughness));
        let from_middle = abs(point.rest - (vec2f(view.foam_first) + 0.5 * f32(foam_cells)) * foam_spacing);
        let inside = 1.0 - smoothstep(0.38, 0.48, max(from_middle.x, from_middle.y) / foam_size);
        let amount = max(fresh, stored_foam * inside);
        if amount > 0.01 {
            let cover = saturate((amount - 0.75 * foam_pattern(point.rest, width)) / 0.4) * saturate(2.0 * amount);
            let brightness = mix(0.72 + 0.28 * max(dot(normal, sun), 0.0), 0.22 + 0.20 * normal.y * normal.y, scene.storm);
            light = mix(light, vec3f(0.93, 0.96, 0.98) * brightness, cover);
        }
    }

    // Fade into the sky above the horizon.
    let haze = 1.0 - exp(-distance / mix(7000.0, 2200.0, scene.storm));
    let level = normalize(vec3f(-towards.x, 0.0, -towards.z));
    return exposed(mix(light, clear_sky(level), haze));
}
