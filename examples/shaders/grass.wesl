//! Bend a field of grass in the wind and around a moving capsule and a rock.
//!
//! Allocate 16 bytes per blade and start the buffer at zero for upright, stationary
//! grass. Both simulation and drawing recover each blade's shape from its index.

import gale_physics::collision::surface::surface_nearest_3d;
import gale_physics::dynamics::spring::{SpringParams, spring_from_stiffness};
import gale_physics::effects::grass::{GrassContactLimits, GrassShape, grass_contact, grass_curve, grass_step};
import gale_physics::fields::wind::wind_velocity;
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;
import package::rock::rock_surface;
import package::scene::{Scene, capsule_surface, field_size, meadow_share, random};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> blades: array<SpringState_vec2f>;

// Treat each contact sample as a sphere with a radius of 1 cm.
const blade_radius = 0.01;

// For a blade of average length and mass 1, a steady horizontal wind of 12 m/s shifts the
// resting tip by 1.5 * 12 / 60 = 0.3 m, or 0.6 of the blade length.
const stiffness = 60.0;
const damping = 3.0;

/// Multiply wind velocity by this rate per second to get an average blade's acceleration.
public const wind_drag_rate = 1.5;
/// Mean blade length in metres, also used for meadow samples.
public const average_blade_length = 0.5;

/// Returns the spring settings shared by individual blades and meadow samples.
@must_use
public fn grass_spring() -> SpringParams {
    return spring_from_stiffness(stiffness, damping, 1.0);
}

/// Returns the fixed root, orientation and length for blade `index`. Separate random
/// draws keep placement independent of length and facing.
@must_use
public fn blade_shape(index: u32) -> GrassShape {
    let place = random(index, 0u, 1u);
    let form = random(index, 0u, 2u);
    let angle = 6.2831853 * form.x;
    return GrassShape(
        vec3f(place.x - 0.5, 0.0, place.y - 0.5) * field_size,
        mix(0.35, 0.65, form.y),
        vec3f(cos(angle), 0.0, sin(angle)),
        vec3f(-sin(angle), 0.0, cos(angle)),
        vec3f(0.0, 1.0, 0.0),
    );
}

// Update one blade per invocation. The last workgroup may extend past the buffer.
@compute @workgroup_size(64)
fn step_grass(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&blades) {
        return;
    }
    let shape = blade_shape(id.x);

    // Skip the individual update when the meadow grid supplies the entire bend.
    if meadow_share(scene, shape.root) >= 1.0 {
        return;
    }

    // Sample wind halfway up the upright blade. Scale the acceleration by blade length so the
    // same steady wind bends short and long blades through the same angle.
    let wind = wind_velocity(shape.root + vec3f(0.0, 0.5 * shape.length, 0.0), scene.wind);
    let pull = wind_drag_rate * shape.length / average_blade_length * wind;
    var blade = grass_step(shape, blades[id.x], pull, grass_spring(), scene.dt);

    // Resolve contact at t = 0.6 first, since it can move the tip before the second test.
    blade = touch_objects(shape, blade, 0.6);
    blade = touch_objects(shape, blade, 1.0);
    blades[id.x] = blade;
}

// Update the blade at curve position `t`. If the rock is enabled, use whichever surface
// has the smaller signed distance. The capsule wins a tie.
fn touch_objects(shape: GrassShape, blade: SpringState_vec2f, t: f32) -> SpringState_vec2f {
    // Rebuild the curve after each contact so the next sample uses the new bend.
    let point = quadratic_bezier_point_vec3f(grass_curve(shape, blade.position), t);
    var surface = capsule_surface(scene, point);
    if scene.has_rock != 0u {
        surface = surface_nearest_3d(surface, rock_surface(point));
    }
    let limits = GrassContactLimits(0.2 * shape.length, 8.0);
    return grass_contact(shape, blade, t, blade_radius, surface, limits);
}
