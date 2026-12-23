//! The shape of the ship's hull, as half its width at each height and distance along it.

import nibe_gpu::math::consts::tau;
import nibe_gpu::math::interpolation::bilinear_f32;

// Match `hull_widths` in `misc/tall_ship/pack_demo.py`.
const first_place = vec2f(-26.0, -5.0);
const last_place = vec2f(26.0, 9.0);
const table_size = vec2i(128, 64);

@group(0) @binding(8) var<storage, read> hull_widths: array<f32>;

fn width_entry(place: vec2i) -> f32 {
    let inside = clamp(place, vec2i(0), table_size - 1);
    return hull_widths[inside.y * table_size.x + inside.x];
}

// Return half the hull's width in metres at `along` and `height` in the ship's axes.
fn half_width(along: f32, height: f32) -> f32 {
    let cell = (vec2f(along, height) - first_place) / (last_place - first_place) * vec2f(table_size - 1);
    let first = vec2i(floor(cell));
    return bilinear_f32(
        width_entry(first),
        width_entry(first + vec2i(1, 0)),
        width_entry(first + vec2i(0, 1)),
        width_entry(first + 1),
        fract(cell),
    );
}

/// Returns whether a point in the ship's axes lies inside the hull.
@must_use
public fn is_inside_hull(place: vec3f) -> bool {
    return place.y > first_place.y && abs(place.z) < last_place.x && abs(place.x) < half_width(place.z, place.y);
}

/// Returns how high the ship raises the water, in metres, `across` and `along` from her centre
/// at a speed ahead in m/s. This is a drawing of the waves that a hull makes, not a simulation.
@must_use
public fn wake_height(across: f32, along: f32, speed: f32) -> f32 {
    let pace = max(speed, 0.0);
    let behind_bow = 23.0 - along;
    let side = abs(across);
    if behind_bow < -6.0 || behind_bow > 110.0 || side > 60.0 || pace < 0.5 {
        return 0.0;
    }

    // The water piles up at the bow and runs off in a ridge on both sides.
    let lift = 0.030 * pace * pace;
    let ridge = side - 1.5 - 0.42 * max(behind_bow, 0.0);
    let wide = 1.1 + 0.05 * max(behind_bow, 0.0);
    let bow = lift * exp(-ridge * ridge / (wide * wide)) * smoothstep(-5.0, 2.0, behind_bow) * exp(-max(behind_bow, 0.0) / 35.0);

    // Waves that travel along with the ship follow her sides and trail behind the stern.
    let length = 0.64 * pace * pace;
    let beside = side - half_width(clamp(along, -23.0, 23.0), 0.0);
    let trail = 0.45 * lift * cos(tau * behind_bow / length) * exp(-max(beside, 0.0) / 6.0) * smoothstep(0.0, 6.0, behind_bow)
        * exp(-behind_bow / 60.0);
    return bow + trail;
}

/// Returns roughly how far a point in the ship's axes is from the side of the hull at its own
/// height, in metres. The result is negative inside.
@must_use
public fn hull_gap(place: vec3f) -> f32 {
    // Points below the waterline of a rising bow still count as beside it.
    let height = clamp(place.y, -1.0, 6.0);
    let along = clamp(place.z, -23.0, 24.0);
    let beside = abs(place.x) - half_width(along, height);
    let beyond = abs(place.z - along);
    return length(vec2f(max(beside, 0.0), beyond)) + min(beside, 0.0);
}
