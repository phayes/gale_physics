//! Update the foam around the ship: that of the breaking crests and that of her wake.

import gale_physics::dynamics::rigid_body::RigidState_3d;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::ocean_lingering::{lingering_foam, scene};
import package::ocean_sample::displacement_at;
import package::ship_hull::hull_gap;

@group(0) @binding(6) var new_foam: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var<storage, read> hulls: array<RigidState_3d>;
@group(0) @binding(9) var displacement: texture_2d_array<f32>;

// Seconds until about a third of the wake's foam is left.
const wake_seconds = 16.0;

@compute @workgroup_size(8, 8)
fn step_ship_foam(@builtin(global_invocation_id) id: vec3u) {
    let texel = vec2i(id.xy);
    let cell = lingering_foam(texel);

    // Find this patch of water beside the hull.
    let hull = hulls[0];
    let water = vec3f(cell.rest.x, 0.0, cell.rest.y) + displacement_at(displacement, cell.rest, 0.8);
    let beside = quat_rotate(quat_conjugate(hull.pose.orientation), water - hull.pose.position);

    // The bow throws up foam along the sides, and the stern leaves a trail of it.
    let pace = saturate(length(hull.velocity.xz) / 5.0);
    let gap = max(hull_gap(beside), 0.0);
    let bow = smoothstep(2.0, 18.0, beside.z) * exp(-gap / 1.1);
    let stern = smoothstep(-16.0, -21.0, beside.z) * smoothstep(-28.0, -24.0, beside.z) * smoothstep(4.6, 2.0, abs(beside.x));
    let ridge = abs(abs(beside.x) - 1.5 - 0.42 * max(23.0 - beside.z, 0.0));
    let spray = 0.8 * smoothstep(1.2, 0.2, ridge) * smoothstep(-2.0, 21.0, beside.z) * smoothstep(27.0, 24.0, beside.z);
    let churned = pace * max(max(1.1 * bow, spray), max(0.95 * stern, 0.6 * exp(-gap / 0.5)));
    let wake = max(cell.old.y * exp(-scene.dt / wake_seconds), churned);
    textureStore(new_foam, texel, vec4f(cell.foam, wake, 0.0, 0.0));
}
