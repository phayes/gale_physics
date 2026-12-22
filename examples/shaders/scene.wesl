//! Share the same camera, wind and moving capsule across all effects. The ground lies
//! at y = 0 and the y axis points up.

import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d, surface_nearest_3d};
import gale_physics::fields::wind::Wind;
import nibe_gpu::hash::float::hash_to_unit_vec3f;
import nibe_gpu::hash::integer::pcg3d;
import nibe_gpu::sdf::gradient::sdf_capsule_grad_3d;

/// Uniform data for one frame. Measure distances in metres and time in seconds. Match
/// this layout when writing the buffer in `demo/main.js` and `demo/benchmark.js`.
public struct Scene {
    /// Transforms world positions to clip space for drawing.
    view_projection: mat4x4f,
    /// Camera position in world space, in metres.
    camera: vec3f,
    /// Time to simulate this frame, in seconds.
    dt: f32,
    /// Centre of the moving capsule's first rounded end, in metres.
    capsule_a: vec3f,
    /// Radius of the cylinder and both rounded ends, in metres.
    capsule_radius: f32,
    /// Centre of the second rounded end, in metres.
    capsule_b: vec3f,
    /// Frame number. Increment once per frame to vary new particles.
    frame: u32,
    /// Velocity of the user-controlled capsule in metres per second.
    capsule_velocity: vec3f,
    /// 1 while the pond is switched on, otherwise 0.
    has_pond: u32,
    /// Wind shared by all effects after advancing it once for this frame.
    wind: Wind,
    /// First cell of the snow window along x and z at the end of this frame.
    snow_window: vec2i,
    /// 1 while the snow is switched on, otherwise 0.
    has_snow: u32,
    /// 1 when distant blades use the meadow grid, otherwise 0.
    has_meadow: u32,
    /// 1 while the rock is switched on, otherwise 0.
    has_rock: u32,
    /// How dark the sky is, from 0 for day to 1 for night.
    night: f32,
    /// 1 while the campfire is switched on, otherwise 0.
    has_fire: u32,
    /// 1 while the mist is switched on, otherwise 0.
    has_mist: u32,
    /// How far the wind has carried the patches in the mist, wrapped like `wind.drift`, in metres.
    mist_drift: vec3f,
}

/// Uniform data for one fixed step of the pond, snow and mist simulations. A frame can contain zero
/// or more steps. Match this layout when writing the buffer in `demo/main.js`.
public struct GridStep {
    /// Time to simulate in this step, in seconds.
    dt: f32,
    /// Time in seconds from the end of this step to the end of the frame.
    seconds_ago: f32,
    /// Index of this step since the page opened, starting at 0. Use it to vary random events.
    index: u32,
    /// 1 while it rains, otherwise 0.
    raining: u32,
    /// First cell of the snow window along x and z at the end of the previous step.
    old_snow_window: vec2i,
    /// 1 in the first step after the pond's buffers were created, otherwise 0.
    is_new_pond: u32,
}

/// Returns the share of a blade's bend supplied by the meadow grid. Within 7 m of the camera
/// the blade uses only its own motion (0). From 7 to 9 m the share rises smoothly to 1. Beyond
/// 9 m the grid supplies the entire bend. Disabling the grid returns 0 everywhere.
@must_use
public fn meadow_share(scene: Scene, root: vec3f) -> f32 {
    return select(0.0, smoothstep(7.0, 9.0, distance(root, scene.camera)), scene.has_meadow != 0u);
}

/// Side length in metres of the square field centred at the origin.
public const field_size = 24.0;

/// Downward acceleration in metres per second squared.
public const gravity = vec3f(0.0, -9.8, 0.0);

/// Returns the capsule's signed distance, outward normal and velocity at a world-space
/// sample. The capsule translates without spinning, so every surface point shares its
/// velocity.
@must_use
public fn capsule_surface(scene: Scene, point: vec3f) -> SurfaceSample_3d {
    let grad = sdf_capsule_grad_3d(point, scene.capsule_a, scene.capsule_b, scene.capsule_radius);
    return surface_from_grad_3d(grad, scene.capsule_velocity);
}

/// Samples the capsule at `point`, `seconds_ago` seconds before the frame ends. For
/// several steps per frame, sample at each step so
/// collisions follow the capsule as it moves.
@must_use
public fn past_capsule_surface(scene: Scene, point: vec3f, seconds_ago: f32) -> SurfaceSample_3d {
    // Moving the sample forward has the same effect as moving the capsule back.
    return capsule_surface(scene, point + scene.capsule_velocity * seconds_ago);
}

/// Returns the ground or capsule sample with the smaller signed distance at `point`,
/// `seconds_ago` seconds before the frame ends. Ties favour the ground.
@must_use
public fn past_scene_surface(scene: Scene, point: vec3f, seconds_ago: f32) -> SurfaceSample_3d {
    let ground = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    return surface_nearest_3d(ground, past_capsule_surface(scene, point, seconds_ago));
}

/// Returns three repeatable random values from 0 up to 1 for an object `index`. Keep
/// `frame` fixed for a consistent appearance or vary it when a particle spawns. Give
/// unrelated uses distinct `purpose` values. The demo uses 1 through 27.
@must_use
public fn random(index: u32, frame: u32, purpose: u32) -> vec3f {
    return hash_to_unit_vec3f(pcg3d(vec3u(index, frame, purpose)));
}
