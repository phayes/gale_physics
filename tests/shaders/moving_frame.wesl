// Slide crates around the hold of a ship that rolls and pitches. Loose dust floats among
// them. The ship already includes the crates' mass, so it feels only what they do beyond
// riding along.

import gale_physics::dynamics::moving_frame::{
    moving_frame_3d,
    moving_frame_acceleration_3d,
    moving_frame_rigid_load_3d,
    moving_frame_rigid_step_3d
};
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
import gale_physics::dynamics::rigid_body::{RigidBody_3d, RigidLoad_3d, RigidState_3d};

struct Hold {
    before: RigidState_3d,
    after: RigidState_3d,
    dt: f32,
}

@group(0) @binding(0) var<uniform> hold: Hold;
@group(0) @binding(1) var<storage, read_write> crates: array<RigidState_3d>;
@group(0) @binding(2) var<storage, read_write> riding_loads: array<RigidLoad_3d>;
@group(0) @binding(3) var<storage, read_write> dust: array<ParticleState_3d>;

const box = RigidBody_3d(1.0 / vec3f(8.0, 10.0, 6.0), 1.0 / 50.0);

@compute @workgroup_size(64)
fn step_hold(@builtin(global_invocation_id) id: vec3u) {
    let frame = moving_frame_3d(hold.before, hold.after, vec3f(0.0, -9.81, 0.0), hold.dt);
    if id.x < arrayLength(&crates) && id.x < arrayLength(&riding_loads) {
        riding_loads[id.x] = moving_frame_rigid_load_3d(crates[id.x], box, frame);
        crates[id.x] = moving_frame_rigid_step_3d(crates[id.x], box, RigidLoad_3d(), frame, hold.dt);
    }
    if id.x < arrayLength(&dust) {
        let speck = dust[id.x];
        let acceleration = moving_frame_acceleration_3d(frame, speck.position, speck.velocity);
        dust[id.x] = particle_step_3d(speck, acceleration, vec3f(0.0), 2.0, hold.dt);
    }
}
