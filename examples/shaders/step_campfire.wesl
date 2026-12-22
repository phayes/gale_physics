//! Make the campfire crackle and lean with the wind. Run once per frame, before the effects that
//! read the fire.

import gale_physics::effects::ember::pop_step;
import nibe_gpu::hash::integer::pcg;
import package::campfire::{Campfire, campfire_centre, campfire_rise, campfire_wind};
import package::scene::Scene;

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> fire: Campfire;

@compute @workgroup_size(1)
fn step_campfire() {
    // Pop about 1.5 times a second. Each pop lights up the surroundings for a moment.
    fire.pops = pop_step(fire.pops, 1.5, scene.dt, pcg(scene.frame));
    fire.pop_total += fire.pops.count;
    fire.flash = select(fire.flash * exp(-9.0 * scene.dt), 1.0, fire.pops.count > 0u);

    // Follow the wind half a metre above the fire bed, up to about 60 degrees from upright.
    let wind = campfire_wind(scene, campfire_centre + vec3f(0.0, 0.5, 0.0)).xz;
    let target_lean = wind / max(campfire_rise, length(wind) / 1.7);
    fire.lean = mix(target_lean, fire.lean, exp(-6.0 * scene.dt));
}
