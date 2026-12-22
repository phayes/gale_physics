//! Draw the ocean demo's boat and barrels.
//!
//! Each instance draws a box or a curved surface divided into a `sheet_size` grid.

import gale_physics::dynamics::rigid_body::{RigidPose_3d, RigidState_3d, rigid_point_position_3d};
import nibe_gpu::math::consts::tau;
import nibe_gpu::math::vector::normalize_or_vec3f;
import nibe_gpu::transforms::quaternion::quat_rotate;
import package::ocean_hull::{
    barrel_length,
    barrel_radius,
    deck_height,
    half_length,
    hull_half_width,
    hull_heights,
    hull_section
};
import package::ocean_scene::{OceanScene, View};
import package::ocean_sky::{clear_sky, exposed, in_haze, sun, sunlight};

@group(0) @binding(0) var<uniform> scene: OceanScene;
@group(0) @binding(1) var<storage, read> view: View;
@group(0) @binding(2) var<storage, read> objects: array<RigidState_3d>;

// Match `SHEET_VERTICES` and `BOAT_INSTANCES` in `demo/ocean.js`.
const sheet_size = vec2u(48u, 16u);

const white = vec3f(0.80, 0.79, 0.74);
const wood = vec3f(0.36, 0.19, 0.085);
const steel = vec3f(0.35, 0.37, 0.39);
const glass = vec3f(0.02, 0.035, 0.045);
const leather = vec3f(0.30, 0.10, 0.05);
const black = vec3f(0.025, 0.028, 0.032);

struct Block {
    centre: vec3f,
    half_size: vec3f,
    // How far the top leans back, in metres.
    lean: f32,
    colour: vec3f,
}

// The console, windscreen, seats, bench and engine.
const blocks = array<Block, 9>(
    Block(vec3f(0.42, 0.30, -0.75), vec3f(0.36, 0.33, 0.26), 0.10, white),
    Block(vec3f(0.0, 0.88, -1.15), vec3f(0.86, 0.24, 0.02), 0.30, glass),
    Block(vec3f(0.42, 0.28, 0.25), vec3f(0.25, 0.22, 0.24), 0.0, leather),
    Block(vec3f(0.42, 0.62, 0.48), vec3f(0.25, 0.24, 0.05), 0.08, leather),
    Block(vec3f(-0.42, 0.28, 0.25), vec3f(0.25, 0.22, 0.24), 0.0, leather),
    Block(vec3f(-0.42, 0.62, 0.48), vec3f(0.25, 0.24, 0.05), 0.08, leather),
    Block(vec3f(0.0, 0.24, 2.45), vec3f(0.84, 0.20, 0.30), 0.0, leather),
    Block(vec3f(0.0, 0.72, 3.72), vec3f(0.21, 0.30, 0.30), 0.10, black),
    Block(vec3f(0.0, -0.10, 3.70), vec3f(0.07, 0.65, 0.13), 0.0, steel),
);

struct Point {
    @builtin(position) clip: vec4f,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) own: vec3f,
    @location(3) @interpolate(flat) kind: u32,
    @location(4) @interpolate(flat) colour: vec3f,
}

// The boat's first five instances draw curved surfaces. The remaining ones draw boxes.
const kind_hull = 0u;
const kind_transom = 1u;
const kind_deck = 2u;
const kind_rail_right = 3u;
const kind_rail_left = 4u;
const kind_box = 5u;
const kind_barrel = 100u;

// Returns a point on a curved sheet. `uv` runs from 0 to 1 in both directions.
fn sheet_point(kind: u32, uv: vec2f) -> vec3f {
    // Place vertices closer together near the bow to follow its tight curve.
    let z = half_length * (2.0 * pow(uv.x, 1.4) - 1.0);
    let heights = hull_heights(z);
    let side = 2.0 * uv.y - 1.0;
    switch kind {
        case kind_hull {
            let height = pow(abs(side), 1.7);
            return vec3f(sign(side) * hull_section(z, height), mix(heights.x, heights.y, height), z);
        }
        case kind_transom {
            let ends = hull_heights(half_length);
            return vec3f(side * hull_section(half_length, uv.x), mix(ends.x, ends.y, uv.x), half_length);
        }
        case kind_deck {
            let deck = deck_height(z);
            let height = (deck - heights.x) / (heights.y - heights.x);
            return vec3f(side * 0.96 * hull_section(z, height), deck, z);
        }
        case kind_rail_right, kind_rail_left {
            let turn = tau * uv.y;
            let across = select(-1.0, 1.0, kind == kind_rail_right);
            return vec3f(across * (hull_half_width(z) + 0.045 * cos(turn)), heights.y + 0.04 * sin(turn), z);
        }
        default {
            // A barrel, with its sides bulging in the middle and flat ends sunk into the rim.
            let along = uv.x * 1.2 - 0.1;
            let height = barrel_length * (clamp(along, 0.0, 1.0) - 0.5);
            let from_middle = 2.0 * height / barrel_length;
            let bulge = 1.0 - 0.14 * from_middle * from_middle;
            let hoop = 0.012 * smoothstep(0.045, 0.03, abs(abs(height) - 0.26)) + 0.012 * smoothstep(0.38, 0.40, abs(height));
            let end = saturate(1.0 - max(-along, along - 1.0) * 10.0);
            let radius = (barrel_radius * bulge + hoop) * end;
            let sunk = sign(height) * 0.035 * smoothstep(0.98, 0.9, end);
            return vec3f(radius * cos(tau * uv.y), height - sunk, radius * sin(tau * uv.y));
        }
    }
}

// Return the position and face normal at one vertex of the box's twelve triangles.
fn box_point(vertex: u32) -> array<vec3f, 2> {
    let face = vertex / 6u;
    let axis = face / 2u;
    let side = f32(face % 2u) * 2.0 - 1.0;
    var corners = array<vec2f, 6>(
        vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    );
    let corner = corners[vertex % 6u];
    var place = vec3f(0.0);
    var normal = vec3f(0.0);
    place[axis] = side;
    normal[axis] = side;
    place[(axis + 1u) % 3u] = corner.x;
    place[(axis + 2u) % 3u] = corner.y;
    return array(place, normal);
}

fn on_screen(pose: RigidPose_3d, own: vec3f, normal: vec3f, kind: u32, colour: vec3f) -> Point {
    let position = rigid_point_position_3d(pose, own);
    return Point(view.clip * vec4f(position, 1.0), position, quat_rotate(pose.orientation, normal), own, kind, colour);
}

fn sheet_vertex(pose: RigidPose_3d, kind: u32, vertex: u32) -> Point {
    let cell = vec2u((vertex / 6u) % sheet_size.x, vertex / 6u / sheet_size.x);
    let corner = vertex % 6u;
    let step = vec2u(u32(corner == 1u || corner >= 4u), u32(corner == 2u || corner == 3u || corner == 5u));
    let uv = vec2f(cell + step) / vec2f(sheet_size);

    // Find the normal from two neighbours inside the sheet.
    let own = sheet_point(kind, uv);
    let small = 0.002;
    let across_u = sheet_point(kind, saturate(uv + vec2f(small, 0.0))) - sheet_point(kind, saturate(uv - vec2f(small, 0.0)));
    let across_v = sheet_point(kind, saturate(uv + vec2f(0.0, small))) - sheet_point(kind, saturate(uv - vec2f(0.0, small)));
    let normal = normalize_or_vec3f(cross(across_u, across_v), vec3f(0.0, 1.0, 0.0));
    return on_screen(pose, own, normal, kind, vec3f(0.0));
}

@vertex
fn boat_vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Point {
    if instance < kind_box {
        return sheet_vertex(objects[0].pose, instance, vertex);
    }

    // A box needs only the first 36 vertices.
    if vertex >= 36u {
        return Point(vec4f(0.0, 0.0, 2.0, 1.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), kind_box, vec3f(0.0));
    }
    let block = blocks[instance - kind_box];
    let corner = box_point(vertex);
    var own = block.centre + block.half_size * corner[0];
    own.z += 0.5 * block.lean * corner[0].y;
    return on_screen(objects[0].pose, own, corner[1], kind_box, block.colour);
}

@vertex
fn barrel_vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Point {
    return sheet_vertex(objects[instance + 1u].pose, kind_barrel, vertex);
}

// Returns the colour of the surface.
fn paint(point: Point) -> vec3f {
    let own = point.own;
    switch point.kind {
        case kind_hull, kind_transom {
            let heights = hull_heights(own.z);
            let below = heights.y - own.y;
            let stripe = smoothstep(0.24, 0.25, below) * smoothstep(0.35, 0.34, below);
            let bottom = smoothstep(-0.02, -0.03, own.y);
            return mix(mix(white, vec3f(0.02, 0.055, 0.13), stripe), vec3f(0.26, 0.025, 0.02), bottom);
        }
        case kind_deck {
            // Planks run along the boat.
            let plank = abs(fract(own.x / 0.12) - 0.5) * 0.12;
            return wood * mix(0.35, 1.0, smoothstep(0.002, 0.006, 0.06 - plank));
        }
        case kind_rail_right, kind_rail_left {
            return wood * 0.8;
        }
        case kind_barrel {
            let hoop = max(smoothstep(0.045, 0.035, abs(abs(own.y) - 0.26)), smoothstep(0.38, 0.39, abs(own.y)));
            let stave = abs(fract(atan2(own.z, own.x) / tau * 18.0) - 0.5);
            let side = wood * 1.3 * mix(0.45, 1.0, smoothstep(0.49, 0.44, stave));
            return mix(side, steel * 0.45, hoop * step(0.22, length(own.xz)));
        }
        default {
            return point.colour;
        }
    }
}

@fragment
fn paint_object(point: Point) -> @location(0) vec4f {
    let to_eye = view.eye - point.position;
    let distance = length(to_eye);
    let towards = to_eye / distance;
    var normal = normalize(point.normal);
    normal = select(normal, -normal, dot(normal, towards) < 0.0);

    // Light from the sun, from the sky above and from the sea below.
    let colour = paint(point);
    let fair = 1.0 - 0.92 * scene.storm;
    let from_sun = 1.6 * sunlight * fair * max(dot(normal, sun), 0.0);
    let up = 0.5 + 0.5 * normal.y;
    let from_sky = mix(vec3f(0.05, 0.09, 0.11), clear_sky(vec3f(0.0, 1.0, 0.0), scene.storm) + 0.25 * fair + 0.10, up);

    // Darken the deck where the sides of the boat block the sky.
    let is_deck = point.kind == kind_deck;
    let open = select(1.0, mix(1.0, 0.55, smoothstep(-1.1, -0.9, point.own.z)), is_deck);
    var light = colour * (from_sun * open + from_sky * open);

    // Varnish, paint and glass reflect the sky at low angles.
    let mirror = 0.04 + 0.5 * pow(1.0 - max(dot(normal, towards), 0.0), 5.0);
    let bounce = reflect(-towards, normal);
    light += mirror * clear_sky(bounce, scene.storm) * smoothstep(-0.2, 0.2, bounce.y);
    light += 1.5 * sunlight * fair * pow(max(dot(normal, normalize(towards + sun)), 0.0), 160.0);
    return exposed(in_haze(light, towards, distance, scene.storm));
}
