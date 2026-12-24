# Effects

An effect simulates a particular part of a scene, such as a patch of
grass or a flag. A gust bends the grass and sends a fold across the
flag. The same wind can drive both, even though each blade moves on
its own and the points of the flag pull on their neighbours.

The choice often depends on what the camera can see. Along a path,
individual blades can bend around a boot. Across a valley, a whole
field can ripple in the wind with just one simulated plant per grid cell.
On water, a pond can show the wake of a passing object. On the open sea,
[buoyancy](https://en.wikipedia.org/wiki/Buoyancy) lifts a boat on the
waves, but the boat leaves no wake.

Effects react to the scene and never push back on it automatically.
You can pass forces between effects yourself, as when a sail pulls on
a mast. Each rope, sheet of cloth, rigged tree or set of rigging must
fit in one workgroup.

## Modules

- grass
- vegetation
- plant
- rigged_tree
- soft_ground
- ripples
- ocean
- floating
- rope
- cloth
- soft_body
- rigging
- flame
- ember
- smoke

## Colour a flame

The same colours that make a cooling ember fade to red can give a
flame a bright yellow centre and orange edges. For a flame with a peak
temperature of 2000 K, this gives the linear RGB colour at one point,
with brightness 1 at 1900 K. Measure `offset` in metres from the centre
of the flame's base.

```wesl
import gale_physics::effects::flame::{Flame, FlameState, flame_sample};
import gale_physics::effects::ember::{blackbody_brightness, blackbody_colour};

fn flame_colour(offset: vec3f, flame: Flame, state: FlameState) -> vec3f {
    let gas = flame_sample(offset, flame, state);
    if gas.density == 0.0 {
        return vec3f(0.0);
    }
    return blackbody_colour(gas.temperature) * blackbody_brightness(gas.temperature, 1900.0);
}
```

[Smoke and fire](../smoke_and_fire.md#draw-flames) shows how to combine
samples along a view ray, giving denser gas more weight.

## Build a scene

- [Ropes, cloth and plants](../connected_objects.md) covers strands, sheets and branches.
- [Water, tracks and fields of grass](../grids.md) shows how to keep a grid around a moving player.
- [Open sea](../open_sea.md) puts a boat on waves.
- [Tall ship](../tall_ship.md) adds masts, rigging and sails.
