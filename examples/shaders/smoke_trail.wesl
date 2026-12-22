//! Let thin trails of smoke rise from the tips of the campfire's flames. They follow the wind and
//! the hot air, and slide around solid objects.
//!
//! Start with a zeroed buffer of `puffs_per_trail` entries per trail. Run after `step_campfire`.

import gale_physics::collision::contact::contact_project_3d;
import package::campfire::{campfire, campfire_air, campfire_centre, campfire_flame};
import package::obstacles::obstacle_surface;
import package::scene::{Scene, random};

/// One puff of a trail. Each array element occupies 16 bytes.
public struct Puff {
    /// Centre in world space, in metres.
    position: vec3f,
    /// Time since release in seconds. Negative before the first release.
    age: f32,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> puffs: array<Puff>;

/// Number of puffs in each trail. The buffer holds one trail after another.
public const puffs_per_trail = 64u;

/// Time in seconds until a puff is released again.
public const smoke_life = 5.0;

// Radius of a puff in metres for contact with objects.
const contact_radius = 0.05;

// Move one puff with the air, or release it again at the end of its life.
@compute @workgroup_size(64)
fn step_smoke(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&puffs) {
        return;
    }
    var puff = puffs[id.x];

    // Stagger the first releases evenly over one lifetime. A negative age counts down
    // the time until release.
    if puff.age == 0.0 {
        puff.age = -(f32(id.x % puffs_per_trail) + 0.5) * smoke_life / f32(puffs_per_trail);
    }
    let is_waiting = puff.age < 0.0;
    puff.age += scene.dt;
    if puff.age < 0.0 {
        puffs[id.x] = puff;
        return;
    }

    // Move a newly released puff only for the time since release, with a minimum of
    // 0.0001 s so zero remains the marker for an unused slot.
    var dt = scene.dt;
    if is_waiting || puff.age >= smoke_life {
        puff.age = max(select(puff.age - smoke_life, puff.age, is_waiting), 1e-4);
        puff.position = source(id.x / puffs_per_trail);
        dt = puff.age;
    }

    // Move at the local air velocity and slide along surfaces without friction.
    let moved = puff.position + campfire_air(scene, puff.position) * dt;
    let surface = obstacle_surface(scene, moved, 0.0);
    let resolved = contact_project_3d(moved, puff.position, contact_radius, surface, 0.0, 0.1, dt);
    puffs[id.x] = Puff(resolved.position, puff.age);
}

// Returns where a trail starts. It wanders a little, so the trails don't look like straight lines.
fn source(trail: u32) -> vec3f {
    let lean = campfire.flames.lean.position;
    let height = 0.8 * campfire_flame.height / sqrt(1.0 + dot(lean, lean));
    let place = random(trail, 0u, 26u);

    // Complete whole cycles in both directions so the source doesn't jump when time wraps at 100.
    let turns = vec2f(f32(13u + 5u * trail), f32(17u + 7u * trail)) * campfire.flames.time / 100.0;
    let wander = 0.12 * sin(6.2831853 * (turns + place.xy));
    return campfire_centre + vec3f(lean.x * height + wander.x, height, lean.y * height + wander.y);
}
