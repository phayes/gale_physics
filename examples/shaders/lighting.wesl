//! Light the scene by day, by moonlight and by the fire.

import gale_physics::effects::ember::blackbody_colour;
import nibe_gpu::colour::tone_map::tone_map_exponential_f32;
import nibe_gpu::colour::transfer::{srgb_decode_vec3f, srgb_encode_vec3f};
import nibe_gpu::light::attenuation::windowed_inverse_square_attenuation;
import package::campfire::campfire;
import package::scene::Scene;

/// Direction towards the sun in world space.
public const sun = vec3f(0.48, 0.72, 0.50);

/// Distance in metres at which the firelight has faded to nothing.
public const firelight_range = 14.0;

// Moonlight as a share of daylight, for red, green and blue.
const moonlight = vec3f(0.045, 0.065, 0.110);

/// Colour of the sky by day. Match `DAY_SKY` in `demo/main.js`.
public const day_sky = vec3f(0.60, 0.72, 0.82);
// Colour of the sky by night. Match `NIGHT_SKY` in `demo/main.js`.
const night_sky = vec3f(0.035, 0.050, 0.095);

/// Returns the colour of the sky, into which the distant ground fades.
@must_use
public fn sky_colour(scene: Scene) -> vec3f {
    return mix(day_sky, night_sky, scene.night);
}

/// Returns the light from the fire that a surface at `point` reflects, as linear RGB for a white
/// surface. Pass a zero `normal` for thin objects, such as grass, that catch light from all sides.
@must_use
public fn firelight(scene: Scene, point: vec3f, normal: vec3f) -> vec3f {
    let to_fire = campfire.light_centre - point;
    let distance_squared = dot(to_fire, to_fire);
    if scene.has_fire == 0u || distance_squared >= firelight_range * firelight_range {
        return vec3f(0.0);
    }
    let direction = to_fire / sqrt(max(distance_squared, 1e-6));
    let facing = select(max(dot(normal, direction), 0.0), 0.6, all(normal == vec3f(0.0)));

    // Use the colour of a warmer flame than a real one. Eyes and cameras adapt to firelight, so it
    // looks less red than it is.
    let fade = windowed_inverse_square_attenuation(distance_squared, firelight_range, 0.4);

    // By day, the exposure for sunlight leaves little of it to see.
    let exposure = mix(0.05, 1.0, scene.night);
    return blackbody_colour(2300.0) * (campfire.light_strength * exposure * facing * fade);
}

/// Returns the colour to draw for a surface, in the same encoding as its inputs. `daylight` is its
/// colour in sunlight and `colour` its colour without any shading. `fire` is the result of
/// `firelight`.
@must_use
public fn lit_colour(scene: Scene, daylight: vec3f, colour: vec3f, fire: vec3f) -> vec3f {
    // Light adds up only in linear colour.
    let ambient = srgb_decode_vec3f(daylight) * mix(vec3f(1.0), moonlight, scene.night);
    return srgb_encode_vec3f(ambient + srgb_decode_vec3f(colour) * compress_light(fire));
}

/// Returns nonnegative linear light compressed to the range from 0 to 1, so bright spots keep
/// their detail and colour.
@must_use
public fn compress_light(light: vec3f) -> vec3f {
    // Compress the strongest channel and scale the others with it. Compressing each on its own
    // would turn bright orange into yellow.
    let strongest = max(light.x, max(light.y, light.z));
    return light * (tone_map_exponential_f32(strongest) / max(strongest, 1e-6));
}
