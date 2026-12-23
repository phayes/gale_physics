//! Position the ship's ropes for drawing, including the loose ends of broken ropes.

import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::ship_state::{
    RopePoint,
    bodies,
    cloth_points,
    first_cloth_body,
    hull_body,
    mirrored_hull,
    mounted,
    rope_places,
    rope_points,
    scene,
    sheet_points,
    sheets,
    ship,
    spar_count,
    torn
};

// Return the rope attachment's position in ship coordinates. It can move with the hull, a spar
// or a sail.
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
    let start = held(rope.a, rope.a_point);
    let end = held(rope.b, rope.b_point);
    if !has_parted(rope) {
        rope_places[id.x] = vec4f(mix(start, end, rope.share) + rope.offset, 0.0);
        return;
    }

    // Keep each half attached at one end. Strong winds lift the loose ends and whip them up
    // and down.
    let is_second = rope.share > 0.5;
    let hanging = min(rope.share, 1.0 - rope.share) * min(distance(start, end), 24.0);
    let felt = scene.wind - ship.now.velocity.xz;
    let lift = length(felt) / 150.0 * felt;
    let whip = 0.15 * length(lift) * sin(9.0 * scene.time - 0.8 * hanging + f32(rope.tether % 16u));
    let along = normalize(vec3f(lift.x, whip - 1.0, lift.y));
    let place = select(start, end, is_second) + hanging * quat_rotate(quat_conjugate(ship.now.pose.orientation), along);
    rope_places[id.x] = vec4f(place, select(1.0, 2.0, is_second));
}

// A rope with no simulated tension breaks when either supporting spar tears free.
fn has_parted(rope: RopePoint) -> bool {
    if rope.tether != hull_body {
        return ship.parted[rope.tether] == 1u;
    }
    return (rope.a < spar_count && bodies[rope.a].broken == torn) || (rope.b < spar_count && bodies[rope.b].broken == torn);
}
