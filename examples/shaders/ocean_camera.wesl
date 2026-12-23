//! Follow a boat or ship with the camera and keep the foam grid centred on her.

import gale_physics::dynamics::rigid_body::RigidState_3d;
import nibe_gpu::transforms::frame::look_at_basis;
import nibe_gpu::transforms::projection::perspective_matrix_infinite_reversed;
import nibe_gpu::transforms::quaternion::quat_rotate;
import package::ocean_sample::displacement_at;
import package::ocean_scene::{OceanScene, View, foam_cells, foam_spacing, view_angle};

@group(0) @binding(0) var<uniform> scene: OceanScene;
@group(0) @binding(1) var<storage, read_write> view: View;
@group(0) @binding(2) var displacement: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read> objects: array<RigidState_3d>;

// These settings suit the motorboat. The ship's page replaces them. `bow` is the direction of
// the bow along the hull's z axis and `target_height` is where to look, in metres above the
// centre of mass. The camera catches up with turns and heaving over the two times in seconds,
// and stays `clearance` metres above the waves.
override bow = -1.0;
override target_height = 1.0;
override turn_seconds = 1.5;
override heave_seconds = 0.7;
override clearance = 1.0;

// Returns the height of the sea at a fixed place.
fn height_at(place: vec2f) -> f32 {
    var rest = place;
    for (var i = 0u; i < 4u; i++) {
        rest = place - displacement_at(displacement, rest, 0.5).xz;
    }
    return displacement_at(displacement, rest, 0.5).y;
}

// Return the fraction of the remaining gap to close this frame. After `seconds`, about 63% of
// the initial gap closes for a fixed target. Snap to the target on the first frame.
fn ease(seconds: f32) -> f32 {
    return select(1.0 - exp(-scene.dt / seconds), 1.0, scene.frame == 0u);
}

@compute @workgroup_size(1)
fn place_camera() {
    // Start again behind the boat when the demo is reset.
    let boat = objects[0].pose;
    if scene.frame == 0u {
        view.ahead = vec2f(0.0, bow);
        view.look_at = boat.position + vec3f(0.0, target_height, 0.0);
        view.lift = 0.0;
    }

    // Follow the boat closely, but ride out its pitching and quick turns.
    let ahead = quat_rotate(boat.orientation, vec3f(0.0, 0.0, bow)).xz;
    if length(ahead) > 0.3 {
        view.ahead = normalize(mix(view.ahead, normalize(ahead), ease(turn_seconds)) + 1e-6);
    }
    let height = mix(view.look_at.y, boat.position.y + target_height, ease(heave_seconds));
    view.look_at = vec3f(boat.position.x, height, boat.position.z);

    // Turn the camera around the boat.
    let angles = scene.view_angles;
    let behind = -view.ahead;
    let beside = vec2f(behind.y, -behind.x);
    let level = cos(angles.x) * behind + sin(angles.x) * beside;
    let away = vec3f(level.x * cos(angles.y), sin(angles.y), level.y * cos(angles.y));
    var eye = view.look_at + scene.view_distance * away;

    // Rise quickly ahead of a wave and sink slowly behind it.
    let needed = max(height_at(eye.xz) + clearance - eye.y, 0.0);
    view.lift = mix(view.lift, needed, ease(select(1.25, 0.17, needed > view.lift)));
    eye.y += max(view.lift, needed - 0.6);

    let axes = look_at_basis(view.look_at - eye, vec3f(0.0, 1.0, 0.0));
    let turn = transpose(axes);
    let to_view = mat4x4f(vec4f(turn[0], 0.0), vec4f(turn[1], 0.0), vec4f(turn[2], 0.0), vec4f(-(turn * eye), 1.0));
    view.clip = perspective_matrix_infinite_reversed(view_angle, scene.aspect, 0.3) * to_view;
    view.axes = axes;
    view.eye = eye;

    view.old_foam_first = view.foam_first;
    view.foam_first = vec2i(floor(view.look_at.xz / foam_spacing)) - foam_cells / 2;
}
