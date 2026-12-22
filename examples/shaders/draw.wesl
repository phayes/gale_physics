//! Draw the ground, capsule and simulated objects from the latest state buffers. The
//! vertex shaders build the geometry without advancing the simulation.

import gale_physics::strands::blade::blade_curve;
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::curve::bezier::{quadratic_bezier_point_vec3f, quadratic_bezier_tangent_vec3f};
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::transforms::quaternion::quat_rotate;
import package::grass::blade_shape;
import package::leaves::Leaf;
import package::rain::Drop;
import package::scene::{Scene, random};
import package::sparks::Spark;

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage> blade_states: array<SpringState_vec2f>;
@group(0) @binding(2) var<storage> leaf_states: array<Leaf>;
@group(0) @binding(3) var<storage> spark_states: array<Spark>;
@group(0) @binding(4) var<storage> drop_states: array<Drop>;

// Keep the world position for haze and the projected position for rasterization.
struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) colour: vec4f,
    @location(1) point: vec3f,
}

// Match the clear colour in the demo so the ground fades into the background.
const sky = vec3f(0.60, 0.72, 0.82);
// Direction towards the light in world space.
const sun = vec3f(0.48, 0.72, 0.50);

// Project a world point and pass its colour and opacity to the fragment shader.
fn vertex(point: vec3f, colour: vec3f, alpha: f32) -> Vertex {
    return Vertex(scene.view_projection * vec4f(point, 1.0), vec4f(colour, alpha), point);
}

// Returns one of six triangle vertices for a square spanning -1 to 1 on each axis.
fn corner(index: u32) -> vec2f {
    const corners = array<vec2f, 6>(
        vec2f(-1.0, -1.0),
        vec2f(1.0, -1.0),
        vec2f(-1.0, 1.0),
        vec2f(-1.0, 1.0),
        vec2f(1.0, -1.0),
        vec2f(1.0, 1.0),
    );
    return corners[index];
}

// Cover the field with a 120 m square at ground level.
@vertex
fn ground_vertex(@builtin(vertex_index) index: u32) -> Vertex {
    let point = corner(index) * 60.0;
    return vertex(vec3f(point.x, 0.0, point.y), vec3f(0.17, 0.20, 0.10), 1.0);
}

// Wrap 24 columns of triangles around the upright capsule. Of the 17 rows, eight cover
// each rounded end and one connects the ends.
@vertex
fn capsule_vertex(@builtin(vertex_index) index: u32) -> Vertex {
    let square = index / 6u;
    let place = 0.5 * (corner(index % 6u) + 1.0) + vec2f(f32(square % 24u), f32(square / 24u));
    let upper = place.y > 8.5;
    let around = 6.2831853 * place.x / 24.0;
    let up = 3.1415927 * ((place.y - select(0.0, 1.0, upper)) / 16.0 - 0.5);
    let normal = vec3f(cos(up) * cos(around), sin(up), cos(up) * sin(around));
    let centre = select(scene.capsule_a, scene.capsule_b, upper);
    let light = 0.45 + 0.55 * max(dot(normal, sun), 0.0);
    return vertex(centre + normal * scene.capsule_radius, vec3f(0.85, 0.42, 0.25) * light, 1.0);
}

// Draw each blade as a camera-facing strip of seven vertices. Narrow the strip to a
// single point at the tip.
@vertex
fn grass_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) blade: u32) -> Vertex {
    let shape = blade_shape(blade);
    let curve = blade_curve(shape, blade_states[blade].position);
    let t = f32(index / 2u) / 3.0;
    let point = quadratic_bezier_point_vec3f(curve, t);
    let tangent = quadratic_bezier_tangent_vec3f(curve, t);
    let across = normalize_or_zero_vec3f(cross(tangent, scene.camera - point));
    let half_width = 0.007 * (1.0 - t) * select(-1.0, 1.0, index % 2u == 1u);

    // Vary the green by blade, shade the root and brighten blades as they lean.
    let tint = random(blade, 0u, 9u);
    let green = mix(vec3f(0.24, 0.42, 0.10), vec3f(0.52, 0.62, 0.20), tint.x);
    let lean = length(blade_states[blade].position) / shape.length;
    return vertex(point + across * half_width, green * mix(0.25, 1.0, t) * (0.8 + 0.5 * lean), 1.0);
}

// Rotate a 7 by 11 cm rectangle with the leaf and light both faces.
@vertex
fn leaf_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    let leaf = leaf_states[id];
    let place = corner(index) * vec2f(0.035, 0.055);
    let point = leaf.position + quat_rotate(leaf.orientation, vec3f(place.x, 0.0, place.y));
    let normal = quat_rotate(leaf.orientation, vec3f(0.0, 1.0, 0.0));
    let tint = random(id, 0u, 10u);
    let colour = mix(vec3f(0.80, 0.30, 0.08), vec3f(0.90, 0.68, 0.15), tint.x);

    // Collapse expired leaves to a point so they disappear until the next fall.
    let size = select(0.0, 1.0, leaf.time_left > 0.0);
    return vertex(mix(leaf.position, point, size), colour * (0.55 + 0.45 * abs(dot(normal, sun))), 1.0);
}

// Returns a vertex of a camera-facing streak. The head sits at `position` and the tail
// extends back by the distance covered in `seconds` at the current velocity.
fn streak(index: u32, position: vec3f, velocity: vec3f, seconds: f32, half_width: f32) -> vec3f {
    let place = corner(index);
    let across = normalize_or_zero_vec3f(cross(velocity, scene.camera - position));
    let tail = velocity * seconds * (0.5 * place.y - 0.5);
    return position + tail + across * (half_width * place.x);
}

// Show 20 ms of travel and fade from yellow to red as the spark cools.
@vertex
fn spark_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    let spark = spark_states[id];
    let point = streak(index, spark.position, spark.velocity, 0.02, 0.008);
    let heat = clamp(spark.time_left / 1.5, 0.0, 1.0);
    return vertex(point, mix(vec3f(0.9, 0.2, 0.02), vec3f(1.0, 0.9, 0.5), heat), min(heat * 3.0, 1.0));
}

// Draw 20 ms of travel as a translucent streak and hide expired drops.
@vertex
fn rain_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    let drop = drop_states[id];
    let point = streak(index, drop.position, drop.velocity, 0.02, 0.004);
    return vertex(point, vec3f(0.85, 0.92, 1.0), select(0.0, 0.5, drop.time_left > 0.0));
}

// Apply the same distance haze to every object in the scene.
@fragment
fn paint(input: Vertex) -> @location(0) vec4f {
    // Blend distant colours towards the sky while preserving opacity.
    let haze = 1.0 - exp(-0.018 * distance(input.point, scene.camera));
    return vec4f(mix(input.colour.rgb, sky, haze), input.colour.a);
}
