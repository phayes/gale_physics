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

fn throw_disc(disc: ParticleState_2d) -> ParticleState_2d {
    var moved = particle_step_2d(disc, vec2f(-9.8, 0.0), vec2f(0.0), 0.1, dt);
    var time = dt;
    var sweep = sweep_begin_2d(disc.position, moved.position - disc.position, pebble_radius, pebble_margin);
    for (var i = 0u; i < 24u && !sweep_done_2d(sweep); i++) {
        let surface = fence_2d(sweep_point_2d(sweep));
        sweep = sweep_step_2d(sweep, surface);
        if sweep.hit {
            time *= 1.0 - sweep.t;
            moved.position = sweep_point_2d(sweep);
            moved = contact_resolve_2d(moved, pebble_radius, surface, stone);
            sweep = sweep_begin_2d(moved.position, time * moved.velocity, pebble_radius, pebble_margin);
        }
    }
    moved.position = sweep_point_2d(sweep);
    return contact_resolve_2d(moved, pebble_radius, fence_2d(moved.position), stone);
}

fn throw_pebble(pebble: ParticleState_3d) -> ParticleState_3d {
    var moved = particle_step_3d(pebble, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.1, dt);
    var time = dt;
    var sweep = sweep_begin_3d(pebble.position, moved.position - pebble.position, pebble_radius, pebble_margin);
    for (var i = 0u; i < 24u && !sweep_done_3d(sweep); i++) {
        let surface = fence_3d(sweep_point_3d(sweep));
        sweep = sweep_step_3d(sweep, surface);
        if sweep.hit {
            time *= 1.0 - sweep.t;
            moved.position = sweep_point_3d(sweep);
            moved = contact_resolve_3d(moved, pebble_radius, surface, stone);
            sweep = sweep_begin_3d(moved.position, time * moved.velocity, pebble_radius, pebble_margin);
        }
    }
    moved.position = sweep_point_3d(sweep);
    return contact_resolve_3d(moved, pebble_radius, fence_3d(moved.position), stone);
}

// Find the hits with a box test instead, then use the same contact function.
fn throw_parcel(parcel: ParticleState_3d) -> ParticleState_3d {
    var moved = particle_step_3d(parcel, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.1, dt);
    var motion = moved.position - parcel.position;
    var time = dt;
    moved.position = parcel.position;
    for (var i = 0u; i < 3u; i++) {
        let shape = box_from_centre_half_extents_3d(moved.position, vec3f(parcel_size));
        let hit = box_sweep_3d(shape, motion, Box_3d_f32(-fence_size, fence_size));
        if all(hit.normal == vec3f(0.0)) {
            moved.position += motion;
            break;
        }

        // Stop 0.1 mm short so rounding can't make the boxes overlap.
        let reached = max(hit.t - 1e-4 / abs(dot(motion, hit.normal)), 0.0);
        moved.position += reached * motion;
        moved = contact_resolve_3d(moved, parcel_size, SurfaceSample_3d(parcel_size, hit.normal, vec3f(0.0)), stone);
        time *= 1.0 - reached;
        motion = time * moved.velocity;
    }
    return moved;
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
