//! Position the ship's ropes for drawing, including the loose ends of broken ropes.

import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::ship_state::{
    RopePoint,
    cloth_points,
    first_cloth_body,
    hull_body,
    mirrored_hull,
    mounted,
    pins,
    pulls,
    rope_places,
    rope_points,
    scene,
    sheet_points,
    sheets,
    ship,
    wreck_of
};

// Return true if a rope attachment is a point on a sail or flag.
fn is_cloth(body: u32) -> bool {
    return body >= first_cloth_body && body < mirrored_hull;
}

// Return the rope attachment's position in ship coordinates. It can move with the hull, a spar
// or a sail.
fn held(body: u32, point: vec3f) -> vec3f {
    if is_cloth(body) {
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
    var rope = rope_points[id.x];

    // A rope that carries a sail along its edge follows the cloth. Where the sail tears off,
    // return to the straight line between the rope's own ends.
    if rope.pin != hull_body && rope.a == rope.b && pulls[rope.pin].w == 0.0 {
        let pin = pins[rope.pin];
        rope = RopePoint(pin.a_point, pin.a, pin.b_point, pin.b, vec3f(0.0), pin.share, rope.tether, hull_body, rope.length);
    }
    let start = held(rope.a, rope.a_point);
    let end = held(rope.b, rope.b_point);
    if !has_parted(rope, distance(start, end)) {
        rope_places[id.x] = vec4f(mix(start, end, rope.share) + rope.offset, 0.0);
        return;
    }

    // Keep each half attached at one end. Strong winds lift the loose ends and whip them up
    // and down.
    let is_second = rope.share > 0.5;
    let hanging = min(rope.share, 1.0 - rope.share) * min(distance(start, end), min(rope.length, 24.0));
    let felt = scene.wind - ship.now.velocity.xz;
    let lift = length(felt) / 150.0 * felt;
    let whip = 0.15 * length(lift) * sin(9.0 * scene.time - 0.8 * hanging + f32(rope.tether % 16u));
    let along = normalize(vec3f(lift.x, whip - 1.0, lift.y));
    let place = select(start, end, is_second) + hanging * quat_rotate(quat_conjugate(ship.now.pose.orientation), along);
    rope_places[id.x] = vec4f(place, select(1.0, 2.0, is_second));
}

// Draw a simulated rope as broken when it snaps, and a corner rope when the
// corner tears free. Other ropes part if their ends are on separate pieces of
// the ship. If either end is on cloth, also check whether the distance
// between the ends (`span`, in metres) exceeds the rope's stretch limit.
fn has_parted(rope: RopePoint, span: f32) -> bool {
    if rope.tether != hull_body {
        return ship.parted[rope.tether] == 1u;
    }
    if rope.pin != hull_body {
        return pulls[rope.pin].w == 0.0;
    }
    let is_too_far = (is_cloth(rope.a) || is_cloth(rope.b)) && span > 1.25 * rope.length + 2.0;
    return rope.a != rope.b && (is_too_far || wreck_at(rope.a) != wreck_at(rope.b));
}

// Identify the piece of the ship carrying this end of the rope. For a sail, use the
// first attachment that still holds. A sail with no attachments gets its own ID so
// ropes between it and the ship break as it drifts away.
fn wreck_at(body: u32) -> u32 {
    if !is_cloth(body) {
        return wreck_of(body);
    }
    let index = (body - first_cloth_body) / sheet_points;
    let sheet = sheets[index];
    for (var pin = sheet.first_pin; pin < sheet.first_pin + sheet.pin_count; pin++) {
        if pulls[pin].w != 0.0 {
            return wreck_of(pins[pin].a);
        }
    }
    return first_cloth_body + index;
}
