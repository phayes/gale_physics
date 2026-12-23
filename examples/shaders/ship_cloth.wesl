//! Draw the ship's sails and flags.

import nibe_gpu::math::vector::normalize_or_vec3f;
import package::ship_look::{Surface, in_scene, lit, repeating, shadow_clip, turned_to_scene, view};
import package::ship_state::{ClothPoint, Sheet, sheet_points};

@group(0) @binding(5) var<storage, read> cloth_points: array<ClothPoint>;
@group(0) @binding(6) var<storage, read> sheets: array<Sheet>;
@group(0) @binding(7) var<storage, read> uvs: array<vec2f>;

@group(1) @binding(7) var cloth_colours: texture_2d_array<f32>;

struct Point {
    @builtin(position) clip: vec4f,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) layer: u32,
}

const first_flag_layer = 5u;

fn stored(sheet: u32, column: u32, row: u32) -> vec3f {
    return cloth_points[sheet * sheet_points + row * sheets[sheet].columns + column].position;
}

// Return the column and row of a corner. The two triangles of a cell meet along the diagonal
// that ends at the last point, where the edges of a triangular sail run in one line.
fn corner_of(sheet: u32, vertex: u32) -> vec3u {
    let cells = vec2u(sheets[sheet].columns, sheets[sheet].rows) - 1u;
    let cell = vertex / 6u;
    var steps = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 0u), vec2u(1u, 1u), vec2u(0u, 0u), vec2u(1u, 1u), vec2u(0u, 1u));
    let place = vec2u(cell % cells.x, cell / cells.x) + steps[vertex % 6u];
    return vec3u(place, u32(cell < cells.x * cells.y));
}

// Draw one instance per sheet, with six vertices per cell of the largest.
@vertex
fn cloth_vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) sheet: u32) -> Point {
    let corner = corner_of(sheet, vertex);
    if corner.z == 0u {
        return Point(vec4f(0.0, 0.0, 2.0, 1.0), vec3f(0.0), vec3f(0.0), vec2f(0.0), 0u);
    }

    // Take the normal from the neighbours on both sides.
    let last = vec2u(sheets[sheet].columns, sheets[sheet].rows) - 1u;
    let low = max(corner.xy, vec2u(1u)) - 1u;
    let high = min(corner.xy + 1u, last);
    let along_row = stored(sheet, high.x, corner.y) - stored(sheet, low.x, corner.y);
    let along_column = stored(sheet, corner.x, high.y) - stored(sheet, corner.x, low.y);
    let normal = normalize_or_vec3f(cross(along_row, along_column), vec3f(1.0, 0.0, 0.0));

    let position = in_scene(sheets[sheet].origin + stored(sheet, corner.x, corner.y));
    let uv = uvs[sheet * sheet_points + corner.y * sheets[sheet].columns + corner.x];
    return Point(view.clip * vec4f(position, 1.0), position, turned_to_scene(normal), uv, sheets[sheet].layer);
}

@vertex
fn cloth_shadow(@builtin(vertex_index) vertex: u32, @builtin(instance_index) sheet: u32) -> @builtin(position) vec4f {
    let corner = corner_of(sheet, vertex);
    if corner.z == 0u {
        return vec4f(0.0, 0.0, 2.0, 1.0);
    }
    return shadow_clip(in_scene(sheets[sheet].origin + stored(sheet, corner.x, corner.y)));
}

@fragment
fn paint_cloth(point: Point) -> @location(0) vec4f {
    let colour = textureSample(cloth_colours, repeating, point.uv, point.layer);
    let towards = view.eye - point.position;
    var normal = normalize(point.normal);
    normal = select(-normal, normal, dot(normal, towards) >= 0.0);

    // Canvas and flags glow when the sun is behind them.
    let through = select(0.55, 0.7, point.layer >= first_flag_layer);
    return lit(Surface(colour.rgb * colour.rgb, normal, 0.9, 0.0, 1.0, through), point.position);
}
