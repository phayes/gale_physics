//! Find where every rope of the ship runs, for drawing.

import package::ship_state::{
    RopePoint,
    cloth_points,
    first_cloth_body,
    mirrored_hull,
    mounted,
    rope_places,
    rope_points,
    sheet_points,
    sheets
};

// Returns the place of a rope's end in the ship's axes, on the hull, a spar or a sail.
fn held(body: u32, point: vec3f) -> vec3f {
    if body >= first_cloth_body && body < mirrored_hull {
        let index = body - first_cloth_body;
        return sheets[index / sheet_points].origin + cloth_points[index].position + point;
    }
    return mounted(body, point, true);
}

@compute @workgroup_size(64)
fn place_ropes(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&rope_points) {
        return;
    }
    let rope = rope_points[id.x];
    let place = mix(held(rope.a, rope.a_point), held(rope.b, rope.b_point), rope.share) + rope.offset;
    rope_places[id.x] = vec4f(place, 1.0);
}
