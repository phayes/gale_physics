# Smoke and fire

Gale draws small fires and wisps of smoke without simulating the air as a fluid. Each
effect keeps a few numbers and works out the rest where you look. This page shows how the
parts fit together.

## Choose the parts

| To make | Use | You store |
|---|---|---|
| Flames | [`effects::flame`](reference/effects/flame.md) | One small state per fire |
| Embers, sparks and pops | [`effects::ember`](reference/effects/ember.md) | A particle and a temperature per ember |
| Thin smoke | [`effects::smoke`](reference/effects/smoke.md) | A position and an age per puff |
| Hot air that lifts all of these | [`fields::plume`](reference/fields/plume.md) | Nothing |

A candle needs only flames, and a chimney only smoke. A campfire uses the first three
and the hot air.

## Update a campfire

In each frame, after advancing the wind:

1. Sample the wind halfway up the flames and pass it to
   [`flame_step`](reference/effects/flame.md#flame_step). If something moves through the
   fire, add [`flame_push`](reference/effects/flame.md#flame_push).
2. Build a [`Plume`](reference/fields/plume.md#plume) that leans like the flames: use the
   position in `FlameState.lean` as its `lean`, and `rise_speed` as its `speed`.
3. Draw the number of [pops](reference/effects/ember.md#pops) in this frame, and start a burst
   of embers for each.
4. Move the embers with
   [`particle_step_3d`](reference/dynamics/particle.md#particle_step_3d). Pass the wind plus
   [`plume_velocity`](reference/fields/plume.md#plume_velocity) as the velocity of the
   medium, then cool them with [`ember_cool`](reference/effects/ember.md#ember_cool).
5. Move the puffs of smoke by the same velocity. Smoke has no weight of its own.

Because everything shares the wind, a gust bends the flames, the sparks and the smoke
together. Leaves can use the plume too, and lift as they drift over the fire.

## Draw flames

Flames have no surface. Draw them after the solid parts of the scene:

1. For each pixel, find where the view ray enters and leaves the box around the flame.
   [`flame_bounds`](reference/effects/flame.md#flame_bounds) gives this box.
2. Stop the ray at the first solid object. Read its distance from the depth buffer.
3. Take samples along the ray and add up their light. The example for
   [`effects::flame`](reference/effects/flame.md) shows the loop.
4. Blend the result over the picture in linear colour.

Half the resolution is enough, because flames are soft. When you enlarge the
result, ignore neighbours that stopped at a different distance. Otherwise a rim of light
appears around objects. The
[volume example](https://github.com/phayes/gale_physics/tree/master/examples/shaders/volume.wesl)
does all of this.

Smoke puffs and embers are flat shapes that face the camera. Draw them with ordinary
blending.

## Choose colours and brightness

Hot things glow in a colour that depends only on their temperature.
[`blackbody_colour`](reference/effects/ember.md#blackbody_colour) returns that colour and
[`blackbody_brightness`](reference/effects/ember.md#blackbody_brightness) how bright it is.
For green or blue flames, replace the colour and keep the brightness.

The brightness covers a huge range. Apply a tone map, or the middle of the fire turns into
a flat patch. If orange turns yellow too early, compress the brightest channel and scale
the other two with it.

## Light the scene

[`flame_light`](reference/effects/flame.md#flame_light) describes the fire as a small round
light that flickers and moves with the flames. Calculate it once per frame and give it to
the lights of your engine. If your engine has shadows for such lights, they dance with the
fire. Leave out the fire's own logs, which would block the light at its source.

After a pop, brighten the light for a moment.

## Cast shadows

If your engine has no shadows for the fire, use the distance functions that you already
have for collisions. Nibe's `light::soft_shadow` steps from a lit point towards the fire and
watches how closely it passes the objects. This gives soft edges that sharpen where an
object touches the ground.

Write a function that returns the distance to the nearest object, and call it in the loop:

```wesl
import gale_physics::effects::flame::FlameLight;
import nibe_gpu::light::soft_shadow::{
    soft_shadow_begin, soft_shadow_done, soft_shadow_point, soft_shadow_step, soft_shadow_visibility,
};
import nibe_gpu::sdf::primitives::{sdf_capsule_3d, sdf_sphere};

// Replace this with your own objects. Take the smallest of their distances.
fn scene_distance(point: vec3f) -> f32 {
    let person = sdf_capsule_3d(point, vec3f(1.0, 0.3, 0.0), vec3f(1.0, 1.4, 0.0), 0.3);
    return min(person, sdf_sphere(point - vec3f(-1.5, 0.2, 0.5), 0.5));
}

// Returns 0 in full shadow and 1 in full light. Multiply the firelight at `point` by it.
fn fire_visibility(point: vec3f, fire: vec3f, light: FlameLight) -> f32 {
    let centre = fire + light.centre;
    let far = distance(point, centre);

    // Make the shortest step long enough to reach the fire within 48 steps. A ray that runs out of
    // steps counts as lit.
    var ray = soft_shadow_begin(point, centre, light.radius, 0.05, max(0.05, far / 47.0), far);
    for (var i = 0u; i < 48u && !soft_shadow_done(ray); i++) {
        ray = soft_shadow_step(ray, scene_distance(soft_shadow_point(ray)));
    }
    return soft_shadow_visibility(ray);
}
```

- **Leave out the fire's logs and stones**, and the ground if it is flat.
- **Only calculate shadows where the firelight is visible.** Skip them by day and far from
  the fire.
- **Skip rays that hit nothing.** Most rays pass far from every object. Test them against a
  box around each object first, extended by the light's radius, and only step through the
  distances if one is hit.
- **Work out one shadow per vertex for grass.** Many blades overlap on the screen, so one
  shadow per pixel costs much more.

Grass, leaves and other things without a distance function receive shadows but don't cast
them. Shadows of thin walls can be too light, above all where the steps are longer than the
wall is thick. The
[shadow example](https://github.com/phayes/gale_physics/tree/master/examples/shaders/shadow.wesl)
does all of this and includes a stored distance field.

## Keep it fast

- **Work out shared values once.** The light and the box around a flame are the same for
  every pixel.
- **Skip pixels that miss.** Most view rays never enter the box around a small fire.
- **Use fewer samples far away.** A distant fire covers few pixels and needs little detail.

## What this can't do

Smoke that billows, fireballs and flames taller than about 2 metres roll in ways that need
a simulation of the air. Fire doesn't spread or burn anything. Flames and smoke move around
objects, but the air behind an object doesn't swirl.
