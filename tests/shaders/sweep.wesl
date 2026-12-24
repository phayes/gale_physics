// Stop fast discs, spheres and boxes at a thin fence.

import gale_physics::collision::contact::{ContactMaterial, contact_resolve_2d, contact_resolve_3d};
import gale_physics::collision::surface::{
    SurfaceSample_2d,
    SurfaceSample_3d,
    surface_from_grad_2d,
    surface_from_grad_3d
};
import gale_physics::collision::sweep::{
    sweep_begin_2d,
    sweep_begin_3d,
    sweep_done_2d,
    sweep_done_3d,
    sweep_point_2d,
    sweep_point_3d,
    sweep_step_2d,
    sweep_step_3d
};
import gale_physics::dynamics::particle::{ParticleState_2d, ParticleState_3d, particle_step_2d, particle_step_3d};
import nibe_gpu::geom::box::{Box_3d_f32, box_from_centre_half_extents_3d, box_sweep_3d};
import nibe_gpu::sdf::gradient::{sdf_box_grad_2d, sdf_box_grad_3d};

@group(0) @binding(0) var<uniform> dt: f32;
@group(0) @binding(1) var<storage, read_write> discs: array<ParticleState_2d>;
@group(0) @binding(2) var<storage, read_write> pebbles: array<ParticleState_3d>;
@group(0) @binding(3) var<storage, read_write> parcels: array<ParticleState_3d>;

const pebble_radius = 0.01;
const pebble_margin = 0.01;
const stone = ContactMaterial(0.4, 0.5, 0.3, pebble_radius);
const fence_size = vec3f(2.0, 1.0, 0.015);
const parcel_size = 0.1;

fn fence_2d(point: vec2f) -> SurfaceSample_2d {
    return surface_from_grad_2d(sdf_box_grad_2d(point, fence_size.yz), vec2f(0.0));
}

fn fence_3d(point: vec3f) -> SurfaceSample_3d {
    return surface_from_grad_3d(sdf_box_grad_3d(point, fence_size), vec3f(0.0));
}

fn fly_2d(disc: ParticleState_2d, time: f32) -> ParticleState_2d {
    return particle_step_2d(disc, vec2f(-9.8, 0.0), vec2f(0.0), 0.1, time);
}

fn fly_3d(pebble: ParticleState_3d, time: f32) -> ParticleState_3d {
    return particle_step_3d(pebble, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.1, time);
}

fn throw_disc(start: ParticleState_2d) -> ParticleState_2d {
    var disc = start;
    var time = dt;
    let motion = fly_2d(disc, time).position - disc.position;
    var sweep = sweep_begin_2d(disc.position, motion, pebble_radius, pebble_margin);
    for (var i = 0u; i < 24u && !sweep_done_2d(sweep); i++) {
        let surface = fence_2d(sweep_point_2d(sweep));
        sweep = sweep_step_2d(sweep, surface);
        if sweep.hit {
            disc.velocity = fly_2d(disc, sweep.t * time).velocity;
            disc.position = sweep_point_2d(sweep);
            disc = contact_resolve_2d(disc, pebble_radius, surface, stone);
            time *= 1.0 - sweep.t;
            sweep = sweep_begin_2d(disc.position, time * disc.velocity, pebble_radius, pebble_margin);
        }
    }
    disc.velocity = fly_2d(disc, time).velocity;
    disc.position = sweep_point_2d(sweep);
    return contact_resolve_2d(disc, pebble_radius, fence_2d(disc.position), stone);
}

fn throw_pebble(start: ParticleState_3d) -> ParticleState_3d {
    var pebble = start;
    var time = dt;
    let motion = fly_3d(pebble, time).position - pebble.position;
    var sweep = sweep_begin_3d(pebble.position, motion, pebble_radius, pebble_margin);
    for (var i = 0u; i < 24u && !sweep_done_3d(sweep); i++) {
        let surface = fence_3d(sweep_point_3d(sweep));
        sweep = sweep_step_3d(sweep, surface);
        if sweep.hit {
            pebble.velocity = fly_3d(pebble, sweep.t * time).velocity;
            pebble.position = sweep_point_3d(sweep);
            pebble = contact_resolve_3d(pebble, pebble_radius, surface, stone);
            time *= 1.0 - sweep.t;
            sweep = sweep_begin_3d(pebble.position, time * pebble.velocity, pebble_radius, pebble_margin);
        }
    }
    pebble.velocity = fly_3d(pebble, time).velocity;
    pebble.position = sweep_point_3d(sweep);
    return contact_resolve_3d(pebble, pebble_radius, fence_3d(pebble.position), stone);
}

// Find the hits with a box test instead, then use the same contact function.
fn throw_parcel(start: ParticleState_3d) -> ParticleState_3d {
    var parcel = start;
    var time = dt;
    var motion = fly_3d(parcel, time).position - parcel.position;
    for (var i = 0u; i < 3u; i++) {
        let shape = box_from_centre_half_extents_3d(parcel.position, vec3f(parcel_size));
        let hit = box_sweep_3d(shape, motion, Box_3d_f32(-fence_size, fence_size));
        if all(hit.normal == vec3f(0.0)) {
            parcel.position += motion;
            break;
        }

        // Stop 0.1 mm short so rounding can't make the boxes overlap.
        let reached = max(hit.t - 1e-4 / abs(dot(motion, hit.normal)), 0.0);
        parcel.velocity = fly_3d(parcel, reached * time).velocity;
        parcel.position += reached * motion;
        let surface = SurfaceSample_3d(parcel_size, hit.normal, vec3f(0.0));
        parcel = contact_resolve_3d(parcel, parcel_size, surface, stone);
        time *= 1.0 - reached;
        motion = time * parcel.velocity;
    }
    parcel.velocity = fly_3d(parcel, time).velocity;
    return parcel;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(min(arrayLength(&discs), arrayLength(&pebbles)), arrayLength(&parcels)) {
        return;
    }
    discs[id.x] = throw_disc(discs[id.x]);
    pebbles[id.x] = throw_pebble(pebbles[id.x]);
    parcels[id.x] = throw_parcel(parcels[id.x]);
}
