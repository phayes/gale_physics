//! Average each 2 by 2 block into one texel. These half-size copies reduce shimmer on distant
//! water.

@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var displacement: texture_storage_2d_array<rgba32float, write>;
@group(0) @binding(2) var surface: texture_storage_2d_array<rgba16float, write>;

fn average(id: vec3u) -> vec4f {
    let first = 2u * id.xy;
    return 0.25 * (textureLoad(source, first, id.z, 0) + textureLoad(source, first + vec2u(1u, 0u), id.z, 0)
        + textureLoad(source, first + vec2u(0u, 1u), id.z, 0) + textureLoad(source, first + 1u, id.z, 0));
}

@compute @workgroup_size(8, 8)
fn shrink_displacement(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy < textureDimensions(displacement)) {
        textureStore(displacement, id.xy, id.z, average(id));
    }
}

@compute @workgroup_size(8, 8)
fn shrink_surface(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy < textureDimensions(surface)) {
        textureStore(surface, id.xy, id.z, average(id));
    }
}
