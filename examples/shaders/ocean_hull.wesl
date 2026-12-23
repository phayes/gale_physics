//! Define the motorboat's hull and engine and the size and mass of the barrels.
//!
//! Measure positions in metres from each object's centre of mass. On the boat, the bow points
//! along -z, y points up and x points right.

import gale_physics::dynamics::rigid_body::RigidBody_3d;
import gale_physics::effects::floating::FloatingPart;

/// Half the hull length in metres. The bow is at `-half_length` and the stern at
/// `half_length`.
public const half_length = 3.5;

/// The 2500 kg boat has the least resistance to changes in spin about its z axis.
/// This makes it easier to roll the boat from side to side than to tip it end to end.
public const boat_body = RigidBody_3d(1.0 / vec3f(9000.0, 9500.0, 2500.0), 1.0 / 2500.0);

/// Number of boxes in `boat_part`.
public const boat_parts = 8u;

/// Where the propeller pushes, and its greatest force in newtons.
public const propeller = vec3f(0.0, -0.45, 3.4);
public const engine_force = 4500.0;

/// Barrels in the water, and their size in metres.
public const barrels = 7u;
public const barrel_radius = 0.29;
public const barrel_length = 0.88;
public const barrel_body = RigidBody_3d(1.0 / vec3f(9.0, 5.0, 9.0), 1.0 / 95.0);

/// Number of boxes in `barrel_part`.
public const barrel_parts = 3u;

/// Returns hull box `index` from 0 to 7. Each of four sections has a left and a right box,
/// starting at the bow.
@must_use
public fn boat_part(index: u32) -> FloatingPart {
    let section = f32(index / 2u);
    let side = f32(index % 2u) * 2.0 - 1.0;
    let width = select(0.95, 0.6, section == 0.0);
    return FloatingPart(
        vec3f(0.5 * width * side, 0.1, 1.7 * section - 2.55),
        vec3f(width, 0.9, 1.7),
        vec3f(1.0, 1.0, 0.05),
        vec3f(0.6, 2.0, 0.03),
    );
}

/// Returns barrel box `index` from 0 to 2, starting at the bottom along the barrel's y axis.
@must_use
public fn barrel_part(index: u32) -> FloatingPart {
    let height = barrel_length / f32(barrel_parts);
    return FloatingPart(
        vec3f(0.0, height * (f32(index) - 1.0), 0.0),
        vec3f(1.77 * barrel_radius, height, 1.77 * barrel_radius),
        vec3f(0.8),
        vec3f(1.5),
    );
}

// Return 0 from the stern to `z = 0.6`, then increase to 1 at the bow.
fn towards_bow(z: f32) -> f32 {
    return saturate((0.6 - z) / (0.6 + half_length));
}

/// Returns half the width of the hull at its rim.
@must_use
public fn hull_half_width(z: f32) -> f32 {
    return 1.15 * (1.0 - pow(towards_bow(z), 2.6)) + 0.02;
}

/// Returns the bottom and rim heights in metres at position `z` along the hull.
@must_use
public fn hull_heights(z: f32) -> vec2f {
    let bow = towards_bow(z);
    return vec2f(-0.55 + 0.75 * bow * bow * bow, 0.55 + 0.4 * bow * bow);
}

/// Returns half the width of the hull at a height from 0 at the keel to 1 at the rim.
@must_use
public fn hull_section(z: f32, height: f32) -> f32 {
    return hull_half_width(z) * pow(saturate(height), 0.375);
}

/// Returns the deck height in metres at `z`. The deck rises at the bow and sits lower where
/// people stand.
@must_use
public fn deck_height(z: f32) -> f32 {
    return hull_heights(z).y - mix(0.5, 0.06, smoothstep(-1.0, -1.15, z));
}

/// Returns true if `place` is inside the hull, where the sea must not show.
@must_use
public fn inside_hull(place: vec3f) -> bool {
    let heights = hull_heights(place.z);
    let height = (place.y - heights.x) / (heights.y - heights.x);
    return abs(place.z) < half_length && height > 0.0 && height < 1.0
        && abs(place.x) < 0.99 * hull_section(place.z, height);
}

/// Returns the horizontal distance from the outline of the hull in metres, negative inside it.
/// This is an estimate that is best near the sides.
@must_use
public fn hull_distance(place: vec3f) -> f32 {
    let beside = abs(place.x) - hull_half_width(clamp(place.z, -half_length, half_length));
    let beyond = abs(place.z) - half_length;
    return max(beside, beyond) + 0.4 * max(min(beside, beyond), 0.0);
}
