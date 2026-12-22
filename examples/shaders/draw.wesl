//! Draw the ground, capsule and simulated objects from the latest state buffers. The
//! vertex shaders build the geometry without advancing the simulation.

import gale_physics::dynamics::particle::ParticleState_3d;
import gale_physics::effects::ember::{blackbody_brightness, blackbody_colour};
import gale_physics::effects::grass::{GrassShape, grass_curve};
import gale_physics::effects::vegetation::{VegetationCell, vegetation_bend};
import gale_physics::effects::ripples::RippleCell;
import nibe_gpu::animation::spring::{SpringState_vec2f, SpringState_vec3f};
import nibe_gpu::colour::transfer::srgb_encode_vec3f;
import nibe_gpu::curve::bezier::{quadratic_bezier_point_vec3f, quadratic_bezier_tangent_vec3f};
import nibe_gpu::diff::stencil::central_gradient_2d;
import nibe_gpu::geom::triangle::triangle_normal;
import nibe_gpu::math::interpolation::bilinear_vec2f;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::memory::index::flatten_2d;
import nibe_gpu::transforms::quaternion::{quat_from_rotation_vector, quat_rotate};
import package::campfire::{campfire_centre, campfire_covers, campfire_light_centre, campfire_radius};
import package::embers::{Ember, coldest_ember};
import package::ferns::{frond_base, frond_stem};
import package::flag::{flag_columns, flag_corner, flag_rows};
import package::grass::blade_shape;
import package::hair::points_per_strand;
import package::leaves::Leaf;
import package::lighting::{compress_light, day_sky, firelight, lit_colour, sky_colour, sun};
import package::meadow::{meadow_grid_place, meadow_length, meadow_size};
import package::obstacles::snow_drawn_height;
import package::pond::{
    pond_covers,
    pond_level,
    pond_low,
    pond_size,
    pond_spacing,
    pond_wall,
    pond_wall_thickness
};
import package::rain::Drop;
import package::rock::{rock_centre, rock_covers, rock_surface};
import package::scene::{Scene, meadow_share, random};
import package::snow::{snow_covers, snow_first, snow_level, snow_nearest_cell, snow_size, snow_spacing};
import package::swing::{points_per_swing, swing_has_knot, swing_origin, swing_radius};
import package::tree::{TreePoint, first_leafy_point, tree_parent, tree_radius};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage> blade_states: array<SpringState_vec2f>;
@group(0) @binding(2) var<storage> leaf_states: array<Leaf>;
@group(0) @binding(3) var<storage> ember_states: array<Ember>;
@group(0) @binding(4) var<storage> drop_states: array<Drop>;
@group(0) @binding(5) var<storage> swing_points: array<ParticleState_3d>;
@group(0) @binding(6) var<storage> hair_points: array<ParticleState_3d>;
@group(0) @binding(7) var<storage> frond_bends: array<SpringState_vec3f>;
@group(0) @binding(8) var<storage> tree_points: array<TreePoint>;
@group(0) @binding(9) var<storage> flag_points: array<ParticleState_3d>;
@group(0) @binding(10) var<storage> pond_cells: array<RippleCell>;
@group(0) @binding(12) var<storage> meadow_cells: array<VegetationCell>;

struct Vertex {
    @builtin(position) position: vec4f,
    // Colour in daylight, and opacity.
    @location(0) daylight: vec4f,
    // Position in world space, for haze and firelight.
    @location(1) point: vec3f,
    // Colour without any light or shadow on it.
    @location(2) colour: vec3f,
    // Surface normal for firelight, or zero to catch it from all sides.
    @location(3) normal: vec3f,
    // 1 for things that give off their own light, otherwise 0.
    @location(4) glow: f32,
}

// Returns a vertex of a thin object, such as a blade of grass, that catches light from all sides.
fn vertex(point: vec3f, colour: vec3f, alpha: f32) -> Vertex {
    return Vertex(scene.view_projection * vec4f(point, 1.0), vec4f(colour, alpha), point, colour, vec3f(0.0), 0.0);
}

// Returns a vertex of an opaque surface. Multiply its colour by `light` to get the colour in daylight.
fn surface_vertex(point: vec3f, normal: vec3f, colour: vec3f, light: f32) -> Vertex {
    return Vertex(scene.view_projection * vec4f(point, 1.0), vec4f(colour * light, 1.0), point, colour, normal, 0.0);
}

// Returns a vertex of a flat sheet that looks the same from both sides.
fn sheet_vertex(point: vec3f, normal: vec3f, colour: vec3f, light: f32) -> Vertex {
    let faces_fire = dot(normal, campfire_light_centre() - point) >= 0.0;
    return surface_vertex(point, select(-normal, normal, faces_fire), colour, light);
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
    return surface_vertex(vec3f(point.x, 0.0, point.y), vec3f(0.0, 1.0, 0.0), vec3f(0.17, 0.20, 0.10), 1.0);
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
    return surface_vertex(centre + normal * scene.capsule_radius, normal, vec3f(0.85, 0.42, 0.25), light);
}

// Blend the four meadow samples around the root and convert their bend to this blade's length
// and orientation.
fn meadow_bend(shape: GrassShape) -> vec2f {
    let place = meadow_grid_place(shape.root.xz);
    let low = min(vec2u(place), meadow_size - 2u);
    let first = flatten_2d(low, meadow_size);
    let bend = bilinear_vec2f(
        meadow_cells[first].sway.position,
        meadow_cells[first + 1u].sway.position,
        meadow_cells[first + meadow_size.x].sway.position,
        meadow_cells[first + meadow_size.x + 1u].sway.position,
        place - vec2f(low),
    );
    return vegetation_bend(shape, bend, meadow_length);
}

// Draw each blade as a camera-facing strip of seven vertices. Narrow the strip to a
// single point at the tip.
@vertex
fn grass_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) blade: u32) -> Vertex {
    let shape = blade_shape(blade);
    let share = meadow_share(scene, shape.root);
    var bend = blade_states[blade].position;
    if share > 0.0 {
        bend = mix(bend, meadow_bend(shape), share);
    }
    let curve = grass_curve(shape, bend);
    let t = f32(index / 2u) / 3.0;
    let point = quadratic_bezier_point_vec3f(curve, t);
    let tangent = quadratic_bezier_tangent_vec3f(curve, t);
    let across = normalize_or_zero_vec3f(cross(tangent, scene.camera - point));
    let half_width = 0.007 * (1.0 - t) * select(-1.0, 1.0, index % 2u == 1u);

    // Shrink blades that would grow through the pool, the snow or the rock to a point.
    if is_covered(shape.root.xz) {
        return vertex(shape.root, vec3f(0.0), 1.0);
    }

    // Vary the green by blade, shade the root and brighten blades as they lean.
    let tint = random(blade, 0u, 9u);
    let green = mix(vec3f(0.24, 0.42, 0.10), vec3f(0.52, 0.62, 0.20), tint.x);
    let lean = length(bend) / shape.length;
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
    return sheet_vertex(mix(leaf.position, point, size), normal, colour, 0.55 + 0.45 * abs(dot(normal, sun)));
}

// Returns a vertex of a camera-facing streak. The head sits at `position` and the tail
// extends back by the distance covered in `seconds` at the current velocity.
fn streak(index: u32, position: vec3f, velocity: vec3f, seconds: f32, half_width: f32) -> vec3f {
    let place = corner(index);
    let across = normalize_or_zero_vec3f(cross(velocity, scene.camera - position));
    let tail = velocity * seconds * (0.5 * place.y - 0.5);
    return position + tail + across * (half_width * place.x);
}

// Show 20 ms of travel, or a short dash for a slow ember. Colour it by its temperature and fade it
// out as it goes dark.
@vertex
fn ember_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    let ember = ember_states[id];
    let motion = ember.velocity + vec3f(0.0, 0.01, 0.0);
    let point = streak(index, ember.position, motion, max(0.02, 0.012 / length(motion)), 0.004);
    let light = blackbody_colour(ember.temperature) * blackbody_brightness(ember.temperature, 1150.0);
    let colour = srgb_encode_vec3f(compress_light(light + vec3f(0.12, 0.01, 0.0)));
    let alpha = smoothstep(coldest_ember, coldest_ember + 150.0, ember.temperature);
    var result = vertex(point, colour, alpha);
    result.glow = 1.0;
    return result;
}

// Draw the campfire's five leaning logs, then ten stones around it. Every part wraps a grid of 8
// by 5 squares around an axis, which starts at one end of the log or at the bottom of the stone.
@vertex
fn campfire_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) part: u32) -> Vertex {
    let square = index / 6u;
    let place = 0.5 * (corner(index % 6u) + 1.0) + vec2f(f32(square % 8u), f32(square / 8u));
    let around = 6.2831853 * place.x / 8.0;
    let shape = random(part, 0u, 25u);

    if part < 5u {
        // Lean the log over the middle of the fire.
        let turn = 6.2831853 * (f32(part) + 0.4 * shape.x) / 5.0;
        let out = vec3f(cos(turn), 0.0, sin(turn));
        let foot = campfire_centre + 1.35 * campfire_radius * out - vec3f(0.0, 0.03, 0.0);
        let top = campfire_centre + campfire_radius * (mix(1.3, 1.8, shape.y) * vec3f(0.0, 1.0, 0.0) - 0.3 * out);
        let axis = normalize(top - foot);
        let side = normalize(cross(axis, vec3f(0.0, 1.0, 0.0)));
        let radial = cos(around) * side + sin(around) * cross(axis, side);

        // Close both ends with a flat disc and collapse the last row.
        const along = array<f32, 6>(0.0, 0.0, 0.5, 1.0, 1.0, 1.0);
        const width = array<f32, 6>(0.0, 1.0, 1.0, 1.0, 0.0, 0.0);
        let row = u32(place.y);
        let point = mix(foot, top, along[row]) + radial * (0.18 * campfire_radius * width[row]);
        let quad_row = square / 8u;
        let normal = select(select(radial, axis, quad_row >= 3u), -axis, quad_row == 0u);

        // Char the upper half of the wood.
        let wood = mix(vec3f(0.34, 0.25, 0.17), vec3f(0.10, 0.08, 0.07), along[row]);
        return surface_vertex(point, normal, wood, 0.5 + 0.5 * max(dot(normal, sun), 0.0));
    }

    // Vary the size, height and colour of the stones.
    let turn = 6.2831853 * (f32(part) + 0.5 * shape.x) / 10.0;
    let up = 3.1415927 * (place.y / 5.0 - 0.5);
    let normal = vec3f(cos(up) * cos(around), sin(up), cos(up) * sin(around));
    let size = campfire_radius * mix(0.32, 0.48, shape.y) * vec3f(1.0, 0.75, 1.0);
    let centre = campfire_centre + 1.8 * campfire_radius * vec3f(cos(turn), 0.0, sin(turn));
    let grey = mix(vec3f(0.36, 0.35, 0.33), vec3f(0.52, 0.50, 0.46), shape.z);
    return surface_vertex(centre + normal * size, normal, grey, 0.45 + 0.55 * max(dot(normal, sun), 0.0));
}

// Draw 20 ms of travel as a translucent streak and hide expired drops.
@vertex
fn rain_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    let drop = drop_states[id];
    let point = streak(index, drop.position, drop.velocity, 0.02, 0.004);
    return vertex(point, vec3f(0.85, 0.92, 1.0), select(0.0, 0.5, drop.time_left > 0.0));
}

// Returns a vertex of a camera-facing strip from `a` to `b`. Set `radii.x` and
// `radii.y` to half the strip width at `a` and `b`, respectively.
fn strip(index: u32, a: vec3f, b: vec3f, radii: vec2f) -> vec3f {
    let place = corner(index);
    let t = 0.5 * place.y + 0.5;
    let point = mix(a, b, t);
    let across = normalize_or_zero_vec3f(cross(b - a, scene.camera - point));
    return point + across * (place.x * mix(radii.x, radii.y, t));
}

// Brighten one edge and darken the other to make a flat strip look round.
fn round_light(index: u32) -> f32 {
    return 0.8 + 0.25 * corner(index).x;
}

// Extend the pole from the ground to 10 cm above the flag's top corner.
@vertex
fn flagpole_vertex(@builtin(vertex_index) index: u32) -> Vertex {
    let foot = vec3f(flag_corner.x, 0.0, flag_corner.z);
    let point = strip(index, foot, flag_corner + vec3f(0.0, 0.1, 0.0), vec2f(0.035));
    return vertex(point, vec3f(0.42, 0.33, 0.24) * round_light(index), 1.0);
}

// Join each rope point to the next with a strip. Reserve an 8 by 12 grid of squares for
// a round knot at each point. A radius of zero hides the knot on plain stretches of rope.
@vertex
fn swing_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    const straw = vec3f(0.72, 0.58, 0.36);
    let centre = swing_origin + swing_points[id].position;
    if index < 6u {
        let next = swing_origin + swing_points[min(id + 1u, points_per_swing - 1u)].position;
        return vertex(strip(index, centre, next, vec2f(swing_radius(1u))), straw * round_light(index), 1.0);
    }

    // Shade spiral grooves around the knot to suggest coils of rope.
    let square = index / 6u - 1u;
    let place = 0.5 * (corner(index % 6u) + 1.0) + vec2f(f32(square % 12u), f32(square / 12u));
    let around = 6.2831853 * place.x / 12.0;
    let up = 3.1415927 * (place.y / 8.0 - 0.5);
    let normal = vec3f(cos(up) * cos(around), sin(up), cos(up) * sin(around));
    let radius = select(0.0, swing_radius(id), swing_has_knot(id));
    let groove = 0.85 + 0.15 * cos(3.1415927 * (place.y + place.x / 3.0));
    let light = 0.5 + 0.5 * max(dot(normal, sun), 0.0);
    return surface_vertex(centre + radius * normal, normal, straw * groove, light);
}

// Taper each strand towards its tip. Repeat the last
// point so adjacent strands stay separate.
@vertex
fn hair_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    let along = id % points_per_strand;
    let next = id + select(1u, 0u, along == points_per_strand - 1u);
    let widths = 0.006 * (1.0 - vec2f(f32(along), f32(along) + 1.0) / f32(points_per_strand));
    let point = strip(index, scene.capsule_b + hair_points[id].position, scene.capsule_b + hair_points[next].position, widths);
    let tint = random(id / points_per_strand, 0u, 16u);
    return vertex(point, mix(vec3f(0.16, 0.08, 0.04), vec3f(0.42, 0.24, 0.12), tint.x), 1.0);
}

// Draw a frond as a stalk with leaflets on both sides, longest in the middle.
@vertex
fn fern_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) frond: u32) -> Vertex {
    let stem = frond_stem(frond);
    let base = frond_base(frond);

    // Shrink ferns that would grow through the pool, the snow or the rock to a point.
    if is_covered(base.xz) {
        return vertex(base, vec3f(0.0), 1.0);
    }
    let turn = quat_from_rotation_vector(frond_bends[frond].position);
    let tip = base + quat_rotate(turn, stem.direction) * stem.length;
    let tint = random(frond, 0u, 17u);
    let green = mix(vec3f(0.12, 0.34, 0.10), vec3f(0.26, 0.48, 0.14), tint.x);
    let part = index / 6u;
    if part == 0u {
        return vertex(strip(index, base, tip, vec2f(0.010, 0.003)), green * 0.7, 1.0);
    }

    // Draw seven pairs of leaflets, one triangle on each side of the stalk per pair.
    let t = f32(part) / 7.5;
    let level = normalize_or_zero_vec3f(cross(stem.direction, vec3f(0.0, 1.0, 0.0)));
    let side = quat_rotate(turn, level) * (stem.length * 0.75 * t * (1.05 - t));
    let centre = mix(base, tip, t);
    let outer = index % 3u == 2u;
    let out = select(-1.0, 1.0, index % 6u >= 3u) * select(0.0, 1.0, outer);
    let along = (tip - base) * select(0.035 * (2.0 * f32(index % 3u) - 1.0), 0.03, outer);
    return vertex(centre + side * out + along, green * (0.8 + 0.3 * t), 1.0);
}

// Draw a strip from the parent to this point and scatter 150 leaves along it on leafy branches.
@vertex
fn tree_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) point: u32) -> Vertex {
    let parent = tree_parent(point);
    let start = tree_points[parent].pose.translation;
    let pose = tree_points[point].pose;
    if index < 6u {
        let widths = vec2f(min(tree_radius(parent), 2.0 * tree_radius(point)), tree_radius(point));
        return vertex(strip(index, start, pose.translation, widths), vec3f(0.36, 0.26, 0.17) * round_light(index), 1.0);
    }

    // Rotate the leaves with the branch. On bare wood, shrink each leaf to a point.
    let leaf = index / 6u;
    let form = random(point, leaf, 18u);
    let place = corner(index % 6u) * vec2f(0.045, 0.075) * select(0.0, 1.0, point >= first_leafy_point);
    let rest_normal = normalize_or_zero_vec3f(form - 0.5);
    let rest_across = normalize_or_zero_vec3f(cross(rest_normal, vec3f(0.31, 0.89, 0.33)));
    let normal = quat_rotate(pose.rotation, rest_normal);
    let across = quat_rotate(pose.rotation, rest_across);
    let from_wood = mix(0.05, 0.5, random(point, leaf, 14u).x);
    let centre = mix(start, pose.translation, form.x) + from_wood * normal;
    let colour = mix(vec3f(0.20, 0.40, 0.10), vec3f(0.42, 0.56, 0.16), form.y);
    let corner_point = centre + across * place.x + cross(normal, across) * place.y;
    return sheet_vertex(corner_point, normal, colour, 0.6 + 0.4 * abs(dot(normal, sun)));
}

// Draw the cloth square below and to the right of each point. On the last row or
// column, collapse the square to avoid reading past the edge.
@vertex
fn flag_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    let cell = vec2u(id % flag_columns, id / flag_columns);
    let step = select(vec2u(1u), vec2u(0u), cell + 1u == vec2u(flag_columns, flag_rows));
    let right = id + step.x;
    let below = id + step.y * flag_columns;
    let place = vec2u(corner(index) * 0.5 + 0.5);
    let point = flag_points[id + place.x * step.x + place.y * step.y * flag_columns].position;

    // Light both sides, and colour the flag in three bands.
    let normal = triangle_normal(flag_points[id].position, flag_points[right].position, flag_points[below].position);
    let middle = cell.y >= 5u && cell.y < 10u;
    let colour = select(vec3f(0.78, 0.16, 0.14), vec3f(0.94, 0.90, 0.80), middle);
    return sheet_vertex(flag_corner + point, normal, colour, 0.5 + 0.5 * abs(dot(normal, sun)));
}

// Return the height relative to still water in metres. Repeat the nearest cell beyond the pool
// walls.
fn pond_height(cell: vec2i) -> f32 {
    let inside = vec2u(clamp(cell, vec2i(0), vec2i(pond_size) - 1));
    return pond_cells[flatten_2d(inside, pond_size)].height;
}

// Join the cell centres to form the water surface. Extend the outer vertices by half a cell so
// the mesh reaches the walls.
@vertex
fn pond_vertex(@builtin(vertex_index) index: u32) -> Vertex {
    let square = index / 6u;
    let across = pond_size.x - 1u;
    let cell = vec2i(vec2u(square % across, square / across) + vec2u(corner(index % 6u) * 0.5 + 0.5));
    let to_wall = select(vec2f(0.0), vec2f(0.5), cell == vec2i(pond_size) - 1)
        - select(vec2f(0.0), vec2f(0.5), cell == vec2i(0));
    let place = pond_low + (vec2f(cell) + 0.5 + to_wall) * pond_spacing;
    let point = vec3f(place.x, pond_level + pond_height(cell), place.y);

    // Slopes tilt the normal, which changes how much sky and sun the water reflects.
    let slope = central_gradient_2d(
        pond_height(cell - vec2i(1, 0)),
        pond_height(cell + vec2i(1, 0)),
        pond_height(cell - vec2i(0, 1)),
        pond_height(cell + vec2i(0, 1)),
        vec2f(pond_spacing),
    );
    let normal = normalize(vec3f(-slope.x, 1.0, -slope.y));
    let view = normalize(scene.camera - point);
    let mirror = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    let glint = pow(max(dot(normal, normalize(view + sun)), 0.0), 80.0);
    let deep = vec3f(0.05, 0.20, 0.24);
    let daylight = mix(deep * (0.6 + 0.5 * dot(normal, sun)), day_sky, mirror) + 0.6 * glint;

    // Water mirrors a fire as a bright glint and otherwise shows little of its light.
    let to_fire = normalize(campfire_light_centre() - point);
    let fire_glint = pow(max(dot(normal, normalize(view + to_fire)), 0.0), 60.0);
    var result = surface_vertex(point, vec3f(0.0), deep + 0.9 * fire_glint, 1.0);
    result.daylight = vec4f(daylight, 1.0);
    return result;
}

// Draw one box per wall around the pool.
@vertex
fn pond_wall_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) side: u32) -> Vertex {
    // Build opposite faces in pairs along x, y and z, with the negative face first.
    let face = index / 6u;
    let direction = select(-1.0, 1.0, face % 2u == 1u);
    let flat_place = corner(index % 6u);
    var place = vec3f(direction, flat_place);
    var normal = vec3f(direction, 0.0, 0.0);
    if face / 2u == 1u {
        place = place.yxz;
        normal = normal.yxz;
    } else if face / 2u == 2u {
        place = place.yzx;
        normal = normal.yzx;
    }
    let wall = pond_wall(side);
    let point = wall.centre + place * wall.half_size;
    return surface_vertex(point, normal, vec3f(0.46, 0.44, 0.40), 0.55 + 0.45 * max(dot(normal, sun), 0.0));
}

// Join the snow cell centres and add a row of vertices at ground level around the perimeter to
// close the sides.
@vertex
fn snow_vertex(@builtin(vertex_index) index: u32) -> Vertex {
    let square = index / 6u;
    let across = u32(snow_size.x) + 1u;
    let offset = vec2i(vec2u(square % across, square / across) + vec2u(corner(index % 6u) * 0.5 + 0.5)) - 1;
    let cell = snow_first + offset;
    let inside = snow_nearest_cell(cell);

    // Align the top and bottom of each side at the edge, half a cell past the last centre.
    let to_edge = select(vec2f(0.0), vec2f(0.5), offset >= snow_size - 1)
        - select(vec2f(0.0), vec2f(0.5), offset <= vec2i(0));
    let place = (vec2f(inside) + 0.5 + to_edge) * snow_spacing;
    let is_side = any(cell != inside);
    let point = vec3f(place.x, select(snow_drawn_height(scene, cell), 0.0, is_side), place.y);

    // Reduce the sunlight in deeper tracks to give them a blue tint.
    let slope = central_gradient_2d(
        snow_drawn_height(scene, cell - vec2i(1, 0)),
        snow_drawn_height(scene, cell + vec2i(1, 0)),
        snow_drawn_height(scene, cell - vec2i(0, 1)),
        snow_drawn_height(scene, cell + vec2i(0, 1)),
        vec2f(snow_spacing),
    );
    var normal = normalize(vec3f(-slope.x, 1.0, -slope.y));
    var open_sky = 1.0 - 1.5 * max(snow_level - point.y, 0.0);

    // Use outward horizontal normals for the vertical sides around the mesh.
    let place_in_mesh = vec2i(vec2u(square % across, square / across));
    let outwards = vec2i(place_in_mesh == snow_size) - vec2i(place_in_mesh == vec2i(0));
    if any(outwards != vec2i(0)) {
        normal = normalize(vec3f(f32(outwards.x), 0.0, f32(outwards.y)));
        open_sky = 1.0;
    }
    let light = max(dot(normal, sun), 0.0) * open_sky;
    const sunlit = vec3f(0.95, 0.96, 0.98);
    var result = surface_vertex(point, normal, sunlit, 1.0);
    result.daylight = vec4f(mix(vec3f(0.42, 0.50, 0.64), sunlit, light), 1.0);
    return result;
}

// Build a mesh with 48 columns and 24 rows. Start each vertex one metre from the centre.
// Step towards the centre by the estimated distance to the surface. A negative distance
// moves the vertex back out if it crossed the surface.
@vertex
fn rock_vertex(@builtin(vertex_index) index: u32) -> Vertex {
    let square = index / 6u;
    let place = 0.5 * (corner(index % 6u) + 1.0) + vec2f(f32(square % 48u), f32(square / 48u));
    let around = 6.2831853 * place.x / 48.0;
    let up = 3.1415927 * (place.y / 24.0 - 0.5);
    let direction = vec3f(cos(up) * cos(around), sin(up), cos(up) * sin(around));
    var point = rock_centre + direction;
    for (var i = 0u; i < 16u; i++) {
        point -= direction * rock_surface(point).distance;
    }

    let normal = rock_surface(point).normal;
    return surface_vertex(point, normal, vec3f(0.50, 0.49, 0.47), 0.35 + 0.65 * max(dot(normal, sun), 0.0));
}

// Return whether an enabled pond, its walls, snow, rock or campfire covers this position.
fn is_covered(place: vec2f) -> bool {
    return pond_covers(scene, place, pond_wall_thickness)
        || snow_covers(scene, place)
        || rock_covers(scene, place)
        || campfire_covers(scene, place);
}

// Light every object in the scene and apply the same distance haze.
@fragment
fn paint(input: Vertex) -> @location(0) vec4f {
    let normal = normalize_or_zero_vec3f(input.normal);
    let lit = lit_colour(scene, input.daylight.rgb, input.colour, firelight(scene, input.point, normal));
    let colour = mix(lit, input.daylight.rgb, input.glow);

    // Blend distant colours towards the sky while preserving opacity.
    let haze = 1.0 - exp(-0.018 * distance(input.point, scene.camera));
    return vec4f(mix(colour, sky_colour(scene), haze), input.daylight.a);
}
