//! Prepare the ship's textures at startup. Split each image into layers and make smaller
//! copies for distant views.
//!
//! Each layer comes from one square cell in a grid with `columns` cells per row. Each hull
//! image fills a single wide layer.

import nibe_gpu::colour::transfer::srgb_decode_vec3f;

@group(0) @binding(0) var colour_picture: texture_2d<f32>;
@group(0) @binding(1) var normal_picture: texture_2d<f32>;

// The green channel stores roughness and the blue channel indicates metal.
@group(0) @binding(2) var rough_picture: texture_2d<f32>;
@group(0) @binding(3) var packed: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(4) var larger: texture_2d_array<f32>;

override columns = 1u;

// Find the source pixel for this layer and location, scaling the coordinates if the image and
// layer resolutions differ.
fn picked(picture: texture_2d<f32>, id: vec3u) -> vec4f {
    let layers = vec2u(columns, (textureNumLayers(packed) + columns - 1u) / columns);
    let size = textureDimensions(packed);
    let place = vec2u(id.z % columns, id.z / columns) * size + id.xy;
    return textureLoad(picture, place * textureDimensions(picture) / (layers * size), 0);
}

// Store the square root of linear RGB to preserve detail in dark tones. Keep roughness in the
// fourth channel.
@compute @workgroup_size(8, 8)
fn pack_colours(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy < textureDimensions(packed)) {
        let colour = srgb_decode_vec3f(picked(colour_picture, id).rgb);
        textureStore(packed, id.xy, id.z, vec4f(sqrt(colour), picked(rough_picture, id).g));
    }
}

// Store two components of the surface normal and the metal channel.
@compute @workgroup_size(8, 8)
fn pack_surfaces(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy < textureDimensions(packed)) {
        textureStore(packed, id.xy, id.z, vec4f(picked(normal_picture, id).xy, picked(rough_picture, id).b, 1.0));
    }
}

@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(packed)) {
        return;
    }
    let first = 2u * id.xy;
    let last = textureDimensions(larger) - 1u;
    let sum = textureLoad(larger, first, id.z, 0) + textureLoad(larger, min(first + vec2u(1u, 0u), last), id.z, 0)
        + textureLoad(larger, min(first + vec2u(0u, 1u), last), id.z, 0) + textureLoad(larger, min(first + 1u, last), id.z, 0);
    textureStore(packed, id.xy, id.z, 0.25 * sum);
}
