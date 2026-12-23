//! Draw the ship's ropes as thin strips that face the camera.

import package::ocean_scene::view_angle;
import package::ship_look::{Surface, in_scene, lit, scene, shadow_clip, sun_direction, view};

struct Segment {
    first: u32,
    second: u32,
    // Half the thickness of the rope in metres.
    radius: f32,
    // 1 for tarred ropes and 0 for bare hemp.
    is_tarred: u32,
}

@group(0) @binding(3) var<storage, read> places: array<vec4f>;
@group(0) @binding(4) var<storage, read> segments: array<Segment>;

struct Point {
    @builtin(position) clip: vec4f,
    @location(0) position: vec3f,
    // From -1 to 1 across the strip.
    @location(1) @interpolate(perspective, centroid) across: f32,
    @location(2) sideways: vec3f,
    // Share of the strip's width that the rope covers.
    @location(3) cover: f32,
    @location(4) @interpolate(flat) is_tarred: u32,
}

fn strip_corner(vertex: u32) -> vec2f {
    var corners = array<vec2f, 6>(
        vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(0.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    );
    return corners[vertex];
}

// Return the segment's end. Different `w` values mark opposite halves of a broken rope.
// Collapse the segment between them to leave a visible gap.
fn segment_end(segment: Segment) -> vec3f {
    let is_whole = places[segment.first].w == places[segment.second].w;
    return places[select(segment.first, segment.second, is_whole)].xyz;
}

@vertex
fn line_vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Point {
    let segment = segments[instance];
    let start = in_scene(places[segment.first].xyz);
    let end = in_scene(segment_end(segment));
    let corner = strip_corner(vertex);
    let middle = mix(start, end, corner.x);
    let to_eye = view.eye - middle;
    let sideways = normalize(cross(end - start, to_eye) + 1e-9);

    // Keep thin ropes at least one pixel wide and reduce their opacity to suggest their width.
    let pixel = 2.0 * tan(0.5 * view_angle) * length(to_eye) / scene.picture_height;
    let half_width = max(segment.radius, 0.6 * pixel);
    let position = middle + corner.y * half_width * sideways;
    return Point(
        view.clip * vec4f(position, 1.0),
        position,
        corner.y,
        sideways,
        segment.radius / half_width,
        segment.is_tarred,
    );
}

@vertex
fn line_shadow(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> @builtin(position) vec4f {
    let segment = segments[instance];
    let start = in_scene(places[segment.first].xyz);
    let end = in_scene(segment_end(segment));
    let corner = strip_corner(vertex);
    let sideways = normalize(cross(end - start, sun_direction) + 1e-9);
    return shadow_clip(mix(start, end, corner.x) + corner.y * segment.radius * sideways);
}

@fragment
fn paint_line(point: Point) -> @location(0) vec4f {
    // Vary the normal across the strip to make the rope look round.
    let towards = normalize(view.eye - point.position);
    let side = 0.95 * clamp(point.across, -1.0, 1.0);
    let normal = normalize(side * normalize(point.sideways) + sqrt(1.0 - side * side) * towards);
    let colour = select(vec3f(0.30, 0.21, 0.12), vec3f(0.035, 0.028, 0.022), point.is_tarred == 1u);
    let light = lit(Surface(colour, normal, 0.85, 0.0, 0.9, 0.0), point.position);
    return vec4f(light.rgb, point.cover);
}
