//! Light from the sky and sun of the ocean demo, in linear RGB.

/// Direction to the sun.
public const sun = vec3f(0.349, 0.299, -0.888);

/// Colour of the sunlight.
public const sunlight = vec3f(1.0, 0.86, 0.66);

/// Returns the light from the sky without clouds. `storm` runs from 0 in fair weather to 1.
@must_use
public fn clear_sky(direction: vec3f, storm: f32) -> vec3f {
    let height = saturate(direction.y);
    let low = pow(1.0 - height, 5.0);
    let fair = mix(vec3f(0.16, 0.34, 0.66), vec3f(0.70, 0.80, 0.90), low);
    let grey = mix(vec3f(0.07, 0.09, 0.12), vec3f(0.33, 0.37, 0.40), pow(1.0 - height, 7.0));
    let facing = max(dot(direction, sun), 0.0);
    let glow = 0.35 * pow(facing, 12.0) + 0.25 * pow(facing, 80.0);
    return mix(fair, grey, 0.85 * storm) + sunlight * glow * (1.0 - 0.7 * storm);
}

/// Returns `light` faded into the sky above the horizon. `towards` is the unit vector to the camera,
/// which is `distance` metres away.
@must_use
public fn in_haze(light: vec3f, towards: vec3f, distance: f32, storm: f32) -> vec3f {
    let haze = 1.0 - exp(-distance / mix(7000.0, 2200.0, storm));
    let level = normalize(vec3f(-towards.x, 0.0, -towards.z));
    return mix(light, clear_sky(level, storm), haze);
}

/// Returns the colour on the screen, from 0 to 1.
@must_use
public fn exposed(light: vec3f) -> vec4f {
    return vec4f(1.0 - exp(-1.5 * light), 1.0);
}
