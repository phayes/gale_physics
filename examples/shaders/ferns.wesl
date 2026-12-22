//! Let fern fronds sway in the wind and bend around the capsule and rock.
//! Each frond springs back independently.
//!
//! Each invocation simulates one frond. Allocate 32 bytes per frond and start the buffer at
//! zero for ferns at rest.

import gale_physics::collision::surface::surface_nearest_3d;
import gale_physics::dynamics::spring::SpringParams;
import gale_physics::effects::plant::{PlantContactLimits, PlantStem, plant_contact, plant_step};
import gale_physics::fields::wind::wind_velocity;
import nibe_gpu::animation::spring::SpringState_vec3f;
import nibe_gpu::transforms::quaternion::{quat_from_rotation_vector, quat_identity, quat_rotate};
import package::rock::rock_surface;
import package::scene::{Scene, capsule_surface, field_size, random};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> frond_bends: array<SpringState_vec3f>;

const fronds_per_fern = 9u;
const frond_radius = 0.02;
const wind_drag_rate = 1.6;

/// Returns the base of a frond in world space, in metres. All fronds of a fern share it.
@must_use
public fn frond_base(frond: u32) -> vec3f {
    let place = random(frond / fronds_per_fern, 0u, 12u);
    return vec3f(place.x - 0.5, 0.0, place.y - 0.5) * (0.8 * field_size);
}

/// Returns the shape of a frond at rest. The fronds of a fern point outward in a ring.
@must_use
public fn frond_stem(frond: u32) -> PlantStem {
    let form = random(frond, 0u, 13u);
    let angle = 6.2831853 * (f32(frond % fronds_per_fern) + 0.5 * form.x) / f32(fronds_per_fern);
    let lean = mix(0.45, 0.95, form.y);
    let direction = vec3f(sin(lean) * cos(angle), cos(lean), sin(lean) * sin(angle));
    return PlantStem(direction, mix(0.45, 0.8, form.z), 1.2);
}

// Update one frond per invocation. The last workgroup may extend past the buffer.
@compute @workgroup_size(64)
fn step_ferns(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&frond_bends) {
        return;
    }
    let stem = frond_stem(id.x);
    let base = frond_base(id.x);

    // Longer fronds sway more slowly.
    let wind = wind_velocity(base + stem.direction * stem.length, scene.wind);
    let spring = SpringParams(5.0 / stem.length, 0.18);
    var state = plant_step(stem, frond_bends[id.x], quat_identity, wind_drag_rate * wind, spring, scene.dt);

    // Check the middle of the frond for contact first. Use
    // the resulting bend to check the tip.
    for (var i = 1u; i <= 2u; i++) {
        let t = 0.5 * f32(i);
        let point = base + quat_rotate(quat_from_rotation_vector(state.position), stem.direction) * (t * stem.length);
        var surface = capsule_surface(scene, point);
        if scene.has_rock != 0u {
            surface = surface_nearest_3d(surface, rock_surface(point));
        }
        let limits = PlantContactLimits(0.3, 12.0);
        state = plant_contact(stem, state, quat_identity, t, frond_radius, surface, limits);
    }
    frond_bends[id.x] = state;
}
