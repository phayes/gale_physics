//! Update the flames, pops and firelight. Dispatch one workgroup per frame before updating
//! the embers, smoke and leaves.

import gale_physics::effects::flame::{flame_light, flame_push, flame_step};
import nibe_gpu::hash::integer::pcg;
import nibe_gpu::rand::distribution::poisson;
import package::campfire::{Campfire, campfire_centre, campfire_flame, campfire_reach, campfire_wind};
import package::scene::{Scene, capsule_surface};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> fire: Campfire;

@compute @workgroup_size(1)
fn step_campfire() {
    // Pop about 1.5 times a second. Each pop lights up the surroundings for a moment.
    fire.pops = poisson(pcg(scene.frame), 1.5 * scene.dt);
    fire.pop_total += fire.pops;
    fire.flash = select(fire.flash * exp(-9.0 * scene.dt), 1.0, fire.pops > 0u);

    // Move the flames with the wind and with the capsule when it passes close by.
    let middle = campfire_centre + vec3f(0.0, 0.5 * campfire_flame.height, 0.0);
    let air = campfire_wind(scene, middle) + flame_push(capsule_surface(scene, middle), campfire_reach);
    fire.flames = flame_step(fire.flames, campfire_flame, air, scene.dt);

    // Convert the light's offset from the fire bed to a world position for drawing.
    let light = flame_light(campfire_flame, fire.flames);
    fire.glow_time += scene.dt;
    fire.light_radius = light.radius;
    fire.light_centre = campfire_centre + light.centre;
    fire.light_strength = 7.0 * light.strength + 6.0 * fire.flash;

    // Shrink the capsule's shadow while it covers part of the light. The shadow is gone once the
    // capsule reaches the centre of the light.
    let covered = clamp(1.0 - capsule_surface(scene, fire.light_centre).distance / light.radius, 0.0, 1.0);
    fire.shadow_radius = mix(scene.capsule_radius, -light.radius, covered);
}
