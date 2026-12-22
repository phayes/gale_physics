# Smoke, fire and mist

Gale draws small fires, wisps of smoke and low mist without simulating the air as a
fluid. Each effect keeps a few numbers and works out the rest where you look. This page
shows how the parts fit together.

## Choose the parts

| To make | Use | You store |
|---|---|---|
| Flames | [`effects::flame`](reference/effects/flame.md) | One small state per fire |
| Embers, sparks and pops | [`effects::ember`](reference/effects/ember.md) | A particle and a temperature per ember |
| Thin smoke | [`effects::smoke`](reference/effects/smoke.md) | A position and an age per puff |
| Ground mist | [`effects::mist`](reference/effects/mist.md) | A grid with 16 bytes per cell |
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
3. Call [`pop_step`](reference/effects/ember.md#pop_step) once, and start a burst of embers
   for each pop.
4. Move the embers with
   [`particle_step_3d`](reference/dynamics/particle.md#particle_step_3d). Pass the wind plus
   [`plume_velocity`](reference/fields/plume.md#plume_velocity) as the velocity of the
   medium, then cool them with [`ember_cool`](reference/effects/ember.md#ember_cool).
5. Move the puffs of smoke by the same velocity. Smoke has no weight of its own.

Because everything shares the wind, a gust bends the flames, the sparks and the smoke
together. Leaves can use the plume too, and lift as they drift over the fire.

## Draw flames and mist

Flames and mist have no surface. Draw them after the solid parts of the scene:

1. For each pixel, find where the view ray enters and leaves the effect.
   [`flame_bounds`](reference/effects/flame.md#flame_bounds) gives a box around a flame. For
   mist, use a layer about three times as high as `Mist.height`.
2. Stop the ray at the first solid object. Read its distance from the depth buffer.
3. Take samples along the ray and add up their light. The example for
   [`effects::flame`](reference/effects/flame.md) shows the loop.
4. Blend the result over the picture in linear colour.

Half the resolution is enough, because flames and mist are soft. When you enlarge the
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

## Keep it fast

- **Work out shared values once.** The light and the box around a flame are the same for
  every pixel.
- **Skip pixels that miss.** Most view rays never enter the box around a small fire.
- **Use fewer samples far away.** A distant fire covers few pixels and needs little detail.

## What this can't do

Smoke that billows, fireballs and flames taller than about 2 metres roll in ways that need
a simulation of the air. Fire doesn't spread or burn anything. Flames and smoke move around
objects, but the air behind an object doesn't swirl.
