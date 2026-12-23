//! Draw the hull, the poles supporting the sails, the guns and the small rigging parts.

import gale_physics::dynamics::rigid_body::rigid_point_position_3d;
import nibe_gpu::transforms::quaternion::quat_rotate;
import package::ship_look::{Surface, bumped, in_scene, lit, repeating, shadow_clip, turned_to_scene, view};
import package::ship_state::{Body, ClothPoint, Sheet, body_count, first_cloth_body, hull_body, sheet_points};

// One instance of a model part. Fixed parts and spars share one instance. Each vertex
// identifies the body it moves with.
struct Copy {
    // Rows of the matrix that scales, rotates and positions the part.
    rows: mat3x4f,
    body: u32,
}

@group(0) @binding(3) var<storage, read> bodies: array<Body>;
@group(0) @binding(4) var<storage, read> copies: array<Copy>;
@group(0) @binding(5) var<storage, read> cloth_points: array<ClothPoint>;
@group(0) @binding(6) var<storage, read> sheets: array<Sheet>;

@group(1) @binding(3) var small_colours: texture_2d_array<f32>;
@group(1) @binding(4) var small_surfaces: texture_2d_array<f32>;
@group(1) @binding(5) var hull_colours: texture_2d<f32>;
@group(1) @binding(6) var hull_surfaces: texture_2d<f32>;

const hull_layer = 255u;
const lantern_layer = 16u;

struct Corner {
    @location(0) place: vec4f,
    @location(1) normal: vec4f,
    // Texture layer, amount of shade in recesses and body index.
    @location(2) look: vec4u,
    @location(3) uv: vec2f,
}

struct Point {
    @builtin(position) clip: vec4f,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) open: f32,
    @location(4) @interpolate(flat) layer: u32,
}

// Return the position and normal in the scene.
fn placed(corner: Corner, copy: Copy) -> array<vec3f, 2> {
    var place = vec4f(corner.place.xyz, 1.0) * copy.rows;
    var normal = vec4f(corner.normal.xyz, 0.0) * copy.rows;
    var body = copy.body;
    if corner.look.z < body_count {
        body = corner.look.z;
    }
    if body < body_count {
        let pose = bodies[body].now.pose;
        place = rigid_point_position_3d(pose, place);
        normal = quat_rotate(pose.orientation, normal);
    } else if body >= first_cloth_body && body != hull_body {
        let index = body - first_cloth_body;
        place += sheets[index / sheet_points].origin + cloth_points[index].position;
    }
    return array(in_scene(place), turned_to_scene(normalize(normal)));
}

@vertex
fn mesh_vertex(corner: Corner, @builtin(instance_index) instance: u32) -> Point {
    let point = placed(corner, copies[instance]);
    let open = f32(corner.look.y) / 255.0;
    return Point(view.clip * vec4f(point[0], 1.0), point[0], point[1], corner.uv, open, corner.look.x);
}

@vertex
fn mesh_shadow(corner: Corner, @builtin(instance_index) instance: u32) -> @builtin(position) vec4f {
    return shadow_clip(placed(corner, copies[instance])[0]);
}

@fragment
fn paint_mesh(point: Point, @builtin(front_facing) is_front: bool) -> @location(0) vec4f {
    let place_x = dpdx(point.position);
    let place_y = dpdy(point.position);
    let uv_x = dpdx(point.uv);
    let uv_y = dpdy(point.uv);

    // The hull has a texture of its own. The other parts share a stack of small ones.
    var colour = vec4f(0.0);
    var bumps = vec4f(0.0);
    if point.layer == hull_layer {
        colour = textureSampleGrad(hull_colours, repeating, point.uv, uv_x, uv_y);
        bumps = textureSampleGrad(hull_surfaces, repeating, point.uv, uv_x, uv_y);
    } else {
        colour = textureSampleGrad(small_colours, repeating, point.uv, point.layer, uv_x, uv_y);
        bumps = textureSampleGrad(small_surfaces, repeating, point.uv, point.layer, uv_x, uv_y);
    }
    var normal = normalize(point.normal);
    normal = select(-normal, normal, is_front);
    normal = bumped(normal, 2.0 * bumps.xy - 1.0, place_x, place_y, uv_x, uv_y);
    let surface = Surface(colour.rgb * colour.rgb, normal, colour.a, bumps.z, point.open, 0.0);
    let light = lit(surface, point.position);
    if point.layer == lantern_layer {
        return vec4f(1.0, 0.72, 0.35, 1.0);
    }
    return light;
}
