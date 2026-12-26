# Roadmap

Gale makes scenes respond physically: grass bends around a character, leaves
blow about, water ripples. It is for effects made of many cheap elements that
react to a few moving shapes.

This page describes planned work, in order. It has no dates, and plans can
change. For what works today, read
[the book](https://phayes.github.io/gale/) and the source.

## What Gale is

- **Building blocks, not an engine.** Gale provides shader functions. Your
  application owns the buffers, dispatches, frame loop and rendering.
- **One-way.** Gameplay objects push effects around. Effects never push back.
- **Collision through signed distance fields.** A signed distance field gives
  the distance from any point to a surface. Gale does not accept triangle
  meshes. Converting them is a job for another tool, such as Pecania, a
  companion library for GPU meshes.
- **The simplest method that works.** Ropes, hair and cloth use XPBD, a method
  that moves points until their constraints are met. Grass, plants and rigged
  trees use damped springs, with one spring per joint in a rigged tree. Loose
  things, such as leaves and rain, need neither.
- **Little workgroup memory.** This fast memory is scarce, so solvers keep only
  what changes during a solve there.
- **General math goes in [Nibe](https://github.com/phayes/nibe).** Anything
  useful without physics belongs there.

## 1. Independent elements: done

Springs, particles, drag, wind, forces and contact, with demos of grass, leaves
and rain.

## 2. Connected elements: done

- Distance, bend and shape constraints, and the XPBD solver.
- Ropes, and cloth patches that fit in one workgroup.
- Plants, with one spring per stem or frond.
- Rigged trees, with several joints per branch, that output bone rotations.
- Demos of hair, ferns, a flag and a tree with a rope swing.

## 3. Surfaces that remember: done

- Water ripples and wakes.
- Footprints and tracks in snow, sand and mud.
- Vegetation grids, which let distant plants share one coarse grid instead of
  simulating every blade.
- Leaves that land on snow and float on water.
- Collision with distances stored in a grid, including what happens outside it.
- Demos of a pond, snow, a rock and a shared field of grass, where one moving
  shape disturbs grass, leaves, water and snow.

## 4. Smoke and fire

Done, without a fluid solver:

- Flames that lean with the wind and part around objects.
- Embers, pops and the hot air above a fire.
- Thin trails of smoke.
- A demo of a campfire that lights the scene at night and casts soft shadows.

Also done: the math for one cell of a 3D grid solver.

Next, build a demo of billowing smoke with it and measure its speed. Then use it for ground
mist that swirls behind moving objects, and extend it to fireballs and large fires. See the
[design](docs/design/smoke_solver.md),
[issue 1](https://github.com/phayes/gale/issues/1) for smoke and [issue 2](https://github.com/phayes/gale/issues/2) for fire.

## 5. Open sea

Done:

- Wind waves with sharp crests and foam, from calm to storm.
- Boats and barrels that float, tilt and drift.
- A demo with a boat to steer.
- Ships with masts, taut ropes and sails that push the hull.
- A demo of a tall ship to trim and steer, whose masts, ropes and sails break in a storm.

Next, add wakes and spray around boats. The ship's wake is only drawn, and disturbs nothing.
Breaking waves and splashes may follow, using a small 3D region of water around the camera.

## 6. Neighbours and swarms

- Finding nearby particles with a spatial grid. Large scenes need sorting and
  scanning across a whole dispatch, which belong in Nibe.
- Insect swarms, bird flocks and fish schools.

## 7. Soft objects

Done: shape matching, which pulls a group of points back towards its original shape, for soft
decorative objects of any size.

Next, add a demo.

## Across all stages: level of detail

Because gameplay never depends on an effect, distant effects can be much
cheaper. Gale should support full simulation nearby, less frequent updates or
shared fields further away, and simple wind animation in the distance. Resting
elements should cost almost nothing.

## Later, if something needs it

- Particle fluids, such as splashes and pouring water.
- Granular materials, such as flowing sand.
- Cloth larger than one workgroup, cloth that collides with itself, and tearing.

## Not planned

- Gameplay physics, stacking or networked determinism. Use an engine such as
  Rapier or Jolt.
- Effects that push back on gameplay objects.
- Several interchangeable solvers, or learned ones.
- A rigid-body engine, with stacking and contacts between bodies. Gale moves stiff
  objects only as part of its own effects, such as boats.

## Background

The original
[design proposal](https://github.com/phayes/nibe/blob/master/docs/dev/roadmap_gale_physics.md)
records the early reasoning and research. Where it disagrees with this page,
follow this page.
