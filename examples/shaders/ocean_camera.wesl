//! Place the ocean demo's camera, and the grid of foam around it.

import nibe_gpu::transforms::frame::look_at_basis;
import nibe_gpu::transforms::projection::perspective_matrix_infinite_reversed;
import package::ocean_sample::displacement_at;
import package::ocean_scene::{OceanScene, View, foam_cells, foam_spacing, view_angle};

@group(0) @binding(0) var<uniform> scene: OceanScene;
@group(0) @binding(1) var<storage, read_write> view: View;
@group(0) @binding(2) var displacement: texture_2d_array<f32>;

// Returns the height of the sea at a fixed place.
fn height_at(place: vec2f) -> f32 {
    var rest = place;
    for (var i = 0u; i < 4u; i++) {
        rest = place - displacement_at(displacement, rest, 0.5).xz;
    }
    return displacement_at(displacement, rest, 0.5).y;
}

@compute @workgroup_size(1)
fn place_camera() {
    let target_point = vec3f(0.0, 2.0, 0.0);
    let angles = scene.view_angles;
    let away = vec3f(sin(angles.x) * cos(angles.y), sin(angles.y), cos(angles.x) * cos(angles.y));
    var eye = target_point + scene.view_distance * away;

    // Rise quickly ahead of a wave and sink slowly behind it.
    let needed = max(height_at(eye.xz) + 1.0 - eye.y, 0.0);
    let rate = select(0.8, 6.0, needed > view.lift);
    view.lift = select(mix(view.lift, needed, 1.0 - exp(-rate * scene.dt)), needed, scene.frame == 0u);
    eye.y += max(view.lift, needed - 0.6);

    let axes = look_at_basis(target_point - eye, vec3f(0.0, 1.0, 0.0));
    let turn = transpose(axes);
    let to_view = mat4x4f(vec4f(turn[0], 0.0), vec4f(turn[1], 0.0), vec4f(turn[2], 0.0), vec4f(-(turn * eye), 1.0));
    view.clip = perspective_matrix_infinite_reversed(view_angle, scene.aspect, 0.3) * to_view;
    view.axes = axes;
    view.eye = eye;

    view.old_foam_first = view.foam_first;
    view.foam_first = vec2i(floor(target_point.xz / foam_spacing)) - foam_cells / 2;
}
