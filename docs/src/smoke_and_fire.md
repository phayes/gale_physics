# Smoke and fire

Use Gale to draw a candle, a smoking chimney or a campfire. You can sample the flame
and the rising air at any point without storing a grid of air velocities. For a campfire,
use the same wind to bend the flame and carry smoke and sparks downwind.

## Choose the parts

| To make | Use | You store |
|---|---|---|
| Flames | [`effects::flame`](reference/effects/flame.md) | One `FlameState` per flame |
| Embers, sparks and pops | [`effects::ember`][ember] | Particle state and temperature per ember |
| Thin smoke | [`effects::smoke`](reference/effects/smoke.md) | A position and an age per puff |
| Rising hot air | [`fields::plume`](reference/fields/plume.md) | No history between steps |

[ember]: reference/effects/ember.md

A candle can use just the flame effect and a chimney just the smoke effect.
The campfire below uses all four. Measure distances in metres, time in seconds and
temperatures in kelvin. The y axis points up.

## Update a campfire

Start each flame with a zeroed `FlameState` so it stands upright. Advance the wind
first, then update the fire once per simulation step.

1. Sample the wind halfway up the flame. If an object moves through the fire, add
   [`flame_push`](reference/effects/flame.md#flame_push) to that velocity. Pass the
   result to [`flame_step`](reference/effects/flame.md#flame_step) and save the new state.
2. Set up a [`Plume`](reference/fields/plume.md#plume), the column of hot air above the
   fire. Use the updated `state.lean.position` for `lean` and the flame's `rise_speed`
   for `speed`. Try the flame's radius for `radius` and 900 K for `heating`.
3. Pick a random number of [pops](reference/effects/ember.md#pops) once for the whole fire.
   Start a burst of embers for each pop.
4. At each ember, add [`plume_velocity`](reference/fields/plume.md#plume_velocity) to the
   local wind. Pass the sum as `medium_velocity` to
   [`particle_step_3d`](reference/dynamics/particle.md#particle_step_3d). At the new position,
   add [`plume_heating`](reference/fields/plume.md#plume_heating) to the surrounding air
   temperature. Use that air temperature in [`ember_cool`](reference/effects/ember.md#ember_cool).
5. Release smoke puffs at regular intervals. At each puff, add the wind and plume velocities
   and move the puff by that sum times the step length. Increase its age by the step length.

For both plume functions, subtract the centre of the fire from the sample position.
You can add the same upward velocity to the air that carries leaves over the fire.

## Draw flames

Draw solid objects first so you know which parts of the flame they hide.

1. For each pixel, find where the view ray enters and leaves the box around the flame.
   [`flame_bounds`](reference/effects/flame.md#flame_bounds) gives the box relative to
   the centre of the base. If you use `flame_part`, expand every side by `reach`.
2. Convert the depth buffer value to distance along the ray. Stop at the first solid
   object or the far side of the box, whichever comes first.
3. Sample the gas at regular intervals. If the flame parts around an object, sample at
   the point from `flame_part` and multiply the density by `share`. The
   [flame example](reference/effects/flame.md) shows how to accumulate light along the ray.
4. The example returns flame light in RGB and the fraction of background light that
   passes through in alpha. In linear colour, use `flame.rgb + flame.a * background`.

To save work, try drawing the flames at half resolution. When enlarging the result,
give more weight to nearby samples that stopped at a similar depth. This helps avoid
bright rims around objects. See the
[volume example](https://github.com/phayes/gale/tree/master/examples/shaders/volume.wesl)
for both passes.

Draw smoke puffs as soft ovals facing the camera and fast embers as short streaks.
For these shapes, alpha is opacity. Blend with `src * alpha + dst * (1 - alpha)`.

## Choose colours and brightness

For a glow driven by temperature, multiply the linear RGB from
[`blackbody_colour`](reference/effects/ember.md#blackbody_colour) by
[`blackbody_brightness`](reference/effects/ember.md#blackbody_brightness). Choose a
reference temperature from 800 to 6500 K where the brightness should be 1. For green
or blue flames, replace the colour and keep the brightness.

At 2000 K the glow is about 60 times as bright as at 1500 K. Use tone mapping to fit
that range on screen without losing detail in the centre. If orange turns yellow too
early, compress the brightest channel and scale the other two by the same factor.

## Light the scene

[`flame_light`](reference/effects/flame.md#flame_light) describes the fire as a small round
light that flickers and moves with the flames. Calculate it once per frame. Add its
`centre` to the world position of the flame's base, use its `radius` for soft shadows
and multiply your chosen brightness by `strength`. After a pop, brighten it briefly.
Exclude the fire's own logs from shadow casting so they don't block the light at its source.

## Cast shadows

If your engine has no shadows for the fire, use the distance functions that you already
have for collisions. Nibe's `light::soft_shadow` steps from a lit point towards the fire and
watches how closely it passes the objects. This gives soft edges that sharpen where an
object touches the ground.

At each step, return the smallest signed distance to the objects that cast shadows.
Distances are positive outside, zero on a surface and negative inside. In this example
`fire` is the world position of the flame's base. The loop allows 48 steps. If you
shorten it, any remaining path counts as clear, so a shadow can look too light.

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
- **Skip rays that miss every object box.** Expand each box by the light's radius first.
  An object just beside the ray can still hide part of the light.
- **Work out one shadow per vertex for grass.** Many blades overlap on the screen, so one
  shadow per pixel costs much more.

Grass, leaves and other things without a distance function receive shadows but don't cast
them. If thin walls cast faint shadows, try shorter steps. A step longer than the wall
is thick can skip it entirely. The
[shadow example](https://github.com/phayes/gale/tree/master/examples/shaders/shadow.wesl)
uses a stored distance field for the rock and computes distances to the pond walls
and capsule directly.

## Keep it fast

- **Work out shared values once.** The light and the box around a flame are the same for
  every pixel.
- **Skip pixels that miss.** Most view rays never enter the box around a small fire.
- **Use fewer samples far away.** A distant fire covers few pixels and needs little detail.

## What this can't do

These effects miss the rolling motion of billowing smoke, fireballs and flames taller
than about 2 metres. Fire doesn't spread or burn objects. You can part flames with
`flame_part` and slide smoke puffs along surfaces with `contact_project_3d`, but the
air behind an object doesn't swirl.

For smoke that billows and swirls, use [`solvers::gas`](reference/solvers/gas.md). It
needs a box of 3D textures and several passes per step, so it costs far more than a trail
of puffs.
