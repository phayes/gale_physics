//! Look up the hull's half-width and the heights of the deck and rails for collisions and
//! drawing the sea around the ship.

import gale_physics::collision::surface::SurfaceSample_3d;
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

// The heights of the deck and of the rails follow the widths in the buffer, one row each.
const deck_row = 64;
const rail_row = 65;

fn height_along(row: i32, along: f32) -> f32 {
    let cell = clamp((along - first_place.x) / (last_place.x - first_place.x), 0.0, 1.0) * f32(table_size.x - 1);
    let first = min(i32(cell), table_size.x - 2);
    let start = row * table_size.x + first;
    return mix(hull_widths[start], hull_widths[start + 1], cell - f32(first));
}

/// Returns an approximate distance and normal for the deck or hull side in ship coordinates.
/// Inside the hull, the nearer surface wins. Outside, distances near edges can be too short.
/// The sample excludes rails and objects on deck. Beyond the ends or below the hull the normal
/// is zero.
@must_use
public fn hull_surface(place: vec3f) -> SurfaceSample_3d {
    let above = place.y - height_along(deck_row, place.z);
    let beside = abs(place.x) - half_width(place.z, min(place.y, height_along(deck_row, place.z)));
    let beyond = max(abs(place.z) - 23.0, first_place.y - place.y);
    if beyond > 0.0 {
        return SurfaceSample_3d(beyond, vec3f(0.0), vec3f(0.0));
    }
    if above > beside {
        return SurfaceSample_3d(above, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    }
    return SurfaceSample_3d(beside, vec3f(select(-1.0, 1.0, place.x >= 0.0), 0.0, 0.0), vec3f(0.0));
}

/// Estimates where the segment crosses the rail as seen from above. Returns a fraction from 0
/// at `start` to 1 at `end`, or -1 if no crossing is found. Use `side` = 1 for port (left
/// facing the bow) or -1 for starboard (right).
@must_use
public fn rail_crossing(start: vec3f, end: vec3f, side: f32) -> f32 {
    var share = 0.5;
    for (var i = 0; i < 3; i++) {
        let along = mix(start.z, end.z, share);
        let rail = side * half_width(along, height_along(deck_row, along));
        let across = end.x - start.x;
        if abs(across) < 1e-3 || abs(along) > 23.0 {
            return -1.0;
        }
        share = (rail - start.x) / across;
        if share < 0.0 || share > 1.0 {
            return -1.0;
        }
    }
    return share;
}

/// Returns the vertical distance above the rail and an upward normal. At least 1.5 m below the
/// rail, the normal is zero so the hull side handles contact.
@must_use
public fn rail_surface(place: vec3f) -> SurfaceSample_3d {
    let above = place.y - height_along(rail_row, place.z);

    // A spar further down lies against the side instead.
    let normal = select(vec3f(0.0), vec3f(0.0, 1.0, 0.0), above > -1.5);
    return SurfaceSample_3d(above, normal, vec3f(0.0));
}

/// Returns whether a point in the ship's axes lies inside the hull.
@must_use
public fn is_inside_hull(place: vec3f) -> bool {
    return place.y > first_place.y && abs(place.z) < last_place.x && abs(place.x) < half_width(place.z, place.y);
}

/// Returns the wake height in metres for drawing. Give `across` and `along` in metres from the
/// ship's centre and forward `speed` in m/s. These waves do not affect the ship's motion.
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

/// Estimates the distance in metres to the hull side at the point's height. Use ship
/// coordinates. Negative values indicate the inside of the hull.
@must_use
public fn hull_gap(place: vec3f) -> f32 {
    // Points below the waterline of a rising bow still count as beside it.
    let height = clamp(place.y, -1.0, 6.0);
    let along = clamp(place.z, -23.0, 24.0);
    let beside = abs(place.x) - half_width(along, height);
    let beyond = abs(place.z - along);
    return length(vec2f(max(beside, 0.0), beyond)) + min(beside, 0.0);
}
