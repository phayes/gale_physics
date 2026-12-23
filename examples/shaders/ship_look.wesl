//! Light and shadow for everything drawn on the ship.

import gale_physics::dynamics::rigid_body::{RigidPose_3d, RigidState_3d, rigid_point_position_3d};
import nibe_gpu::transforms::quaternion::quat_rotate;
import package::ocean_scene::{OceanScene, View};
import package::ocean_sky::{clear_sky, exposed, in_haze, sun, sunlight};

@group(0) @binding(0) var<uniform> scene: OceanScene;
@group(0) @binding(1) var<storage, read> view: View;

/// The first entry holds the hull's position, orientation and motion.
@group(0) @binding(2) var<storage, read> hulls: array<RigidState_3d>;

@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_edges: sampler_comparison;
@group(1) @binding(2) var repeating: sampler;

/// How a surface reflects light.
public struct Surface {
    /// Surface colour in linear RGB.
    colour: vec3f,
    normal: vec3f,
    roughness: f32,
    /// 0 for paint, wood and cloth, 1 for bare metal.
    metal: f32,
    /// Share of the sky's light that corners and hollows let in.
    open: f32,
    /// Share of the light that shines through from behind.
    through: f32,
}

/// Direction to the sun.
public const sun_direction = sun;

// Shadow map half-width and height of its centre above the ship's centre, both in metres.
const shadow_reach = 44.0;
const middle_height = 20.0;

/// Returns where a point of the scene lies on the shadow map, in clip coordinates.
@must_use
public fn shadow_clip(position: vec3f) -> vec4f {
    let middle = hulls[0].pose.position + vec3f(0.0, middle_height, 0.0);
    let right = normalize(cross(vec3f(0.0, 1.0, 0.0), sun));
    let up = cross(sun, right);
    let offset = position - middle;
    let place = vec3f(dot(offset, right), dot(offset, up), dot(offset, sun)) / shadow_reach;

    // Nearer the sun means a greater depth, as in the picture itself.
    return vec4f(place.xy, 0.5 + 0.5 * place.z, 1.0);
}

/// Returns the fraction of sunlight reaching a point, from 0 to 1. Use the normal facing the
/// light to prevent a surface from casting a shadow on itself.
@must_use
public fn sun_reaches(position: vec3f, normal: vec3f) -> f32 {
    let place = shadow_clip(position + 0.05 * normal + 0.05 * sun);
    let uv = vec2f(0.5 + 0.5 * place.x, 0.5 - 0.5 * place.y);
    if any(abs(place.xy) > vec2f(0.99)) || place.z >= 1.0 || place.z <= 0.0 {
        return 1.0;
    }

    // Average over a few texels to soften the edge.
    let texel = 1.0 / vec2f(textureDimensions(shadow_map));
    var total = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let offset = 1.2 * vec2f(f32(x), f32(y)) * texel;
            total += textureSampleCompareLevel(shadow_map, shadow_edges, uv + offset, place.z);
        }
    }
    return total / 9.0;
}

/// Converts a position from ship coordinates to scene coordinates.
@must_use
public fn in_scene(place: vec3f) -> vec3f {
    return rigid_point_position_3d(hulls[0].pose, place);
}

/// Converts a direction from ship axes to scene axes.
@must_use
public fn turned_to_scene(direction: vec3f) -> vec3f {
    return quat_rotate(hulls[0].pose.orientation, direction);
}

/// Returns a surface normal tilted to match the texture. `bump` gives the slopes across and
/// down the texture. Supply the changes in position and texture coordinates between
/// neighbouring pixels.
@must_use
public fn bumped(normal: vec3f, bump: vec2f, place_x: vec3f, place_y: vec3f, uv_x: vec2f, uv_y: vec2f) -> vec3f {
    let across = cross(place_y, normal);
    let down = cross(normal, place_x);
    let tangent = across * uv_x.x + down * uv_y.x;
    let bitangent = across * uv_x.y + down * uv_y.y;
    let longest = max(dot(tangent, tangent), dot(bitangent, bitangent));
    if longest <= 1e-20 {
        return normal;
    }
    return normalize(normal + (tangent * bump.x - bitangent * bump.y) / sqrt(longest));
}

/// Returns the colour of a surface on the screen.
@must_use
public fn lit(surface: Surface, position: vec3f) -> vec4f {
    let to_eye = view.eye - position;
    let distance = length(to_eye);
    let towards = to_eye / distance;
    let normal = surface.normal;
    let fair = 1.0 - 0.92 * scene.storm;

    // Sunlight arrives from the front, and through thin cloth from behind.
    let facing = dot(normal, sun);
    let reached = sun_reaches(position, select(-normal, normal, facing >= 0.0));
    let from_sun = 2.3 * sunlight * fair * reached;
    let through = surface.through * max(-facing, 0.0) * vec3f(1.0, 0.86, 0.66);
    var light = surface.colour * (1.0 - surface.metal) * from_sun * (max(facing, 0.0) + through);

    // The sky lights a surface from above and the sea from below.
    let above = clear_sky(vec3f(0.0, 1.0, 0.0), scene.storm) + 0.25 * fair + 0.10;
    let around = mix(vec3f(0.07, 0.11, 0.13), above, 0.5 + 0.5 * normal.y) * surface.open;
    light += surface.colour * (1.0 - surface.metal) * around;

    // Smooth surfaces mirror the sky, and metals tint it.
    let grazing = pow(1.0 - max(dot(normal, towards), 0.0), 5.0);
    let smooth_share = 1.0 - surface.roughness;
    let mirror = mix(vec3f(0.04), surface.colour, surface.metal);
    let tint = mirror + (max(vec3f(smooth_share), mirror) - mirror) * grazing;
    let bounce = reflect(-towards, normal);
    let skyward = smoothstep(-0.3, 0.3, bounce.y);
    let reflected = mix(vec3f(0.03, 0.06, 0.08), clear_sky(vec3f(bounce.x, abs(bounce.y), bounce.z), scene.storm), skyward);
    light += tint * mix(around, reflected, smooth_share) * surface.open;

    // The sun's highlight, spread out by roughness.
    let middle = normalize(towards + sun);
    let width = max(surface.roughness * surface.roughness, 0.02);
    let squared = width * width;
    let across = max(dot(normal, middle), 0.0);
    let peak = across * across * (squared - 1.0) + 1.0;
    let glint = squared / (3.14159 * peak * peak) / (4.0 * max(dot(towards, middle), 0.3));
    light += tint * from_sun * min(glint, 20.0) * max(facing, 0.0);
    return exposed(in_haze(light, towards, distance, scene.storm));
}
