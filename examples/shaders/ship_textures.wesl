//! Pack the ship's pictures into texture layers with smaller copies, once at the start.
//!
//! Each source picture holds one square cell per layer, in rows of `columns`. The hull's
//! pictures hold a single wide one.

@group(0) @binding(0) var colour_picture: texture_2d<f32>;
@group(0) @binding(1) var normal_picture: texture_2d<f32>;

// Roughness in green and metal in blue.
@group(0) @binding(2) var rough_picture: texture_2d<f32>;
@group(0) @binding(3) var packed: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(4) var larger: texture_2d_array<f32>;

override columns = 1u;

// Read the texel of a picture that belongs to a texel of a layer. Pictures can have a smaller
// scale than the layer.
fn picked(picture: texture_2d<f32>, id: vec3u) -> vec4f {
    let layers = vec2u(columns, (textureNumLayers(packed) + columns - 1u) / columns);
    let size = textureDimensions(packed);
    let place = vec2u(id.z % columns, id.z / columns) * size + id.xy;
    return textureLoad(picture, place * textureDimensions(picture) / (layers * size), 0);
}

// Store the square root of the linear colour, which keeps dark tones smooth, and the roughness.
@compute @workgroup_size(8, 8)
fn pack_colours(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy < textureDimensions(packed)) {
        let screen = picked(colour_picture, id).rgb;
        let linear = select(pow((screen + 0.055) / 1.055, vec3f(2.4)), screen / 12.92, screen < vec3f(0.04045));
        textureStore(packed, id.xy, id.z, vec4f(sqrt(linear), picked(rough_picture, id).g));
    }
}

// Store the two slopes of the bumps and whether the surface is metal.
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
