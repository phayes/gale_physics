# Collisions

A collision changes how an object moves when it touches a surface. A drop
can bounce off a roof or slide down it. Friction slows the slide. If the
surface itself moves, friction can carry the drop along with it.

Gale tests round particles against surfaces in 2D and 3D. A
[signed distance function](https://en.wikipedia.org/wiki/Signed_distance_function)
can describe a curved obstacle, and a height map can describe terrain.
For a rigid object in 3D, you can test several points on the same object.
A falling log can tip when one end hits the ground. Rigid contacts have
friction but no bounce.

The contact functions look only at the end of a step. A fast drop can pass
right through a thin roof. Take shorter steps or search the whole path with
a [sweep](collision/sweep.md). [Building a frame](../building_a_frame.md#step-length)
helps you choose.

## Modules

- surface
- contact
- sweep

## Push leaves aside as a character walks past

A capsule is a cylinder with rounded ends. Here it stands in for a walking
character. Nibe gives the distance and its gradient at the leaf's new
position. Giving the capsule the character's velocity lets it knock the
leaf away even if the leaf was still.

```wesl
import gale_physics::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_physics::collision::surface::surface_from_grad_3d;
import gale_physics::dynamics::particle::ParticleState_3d;
import nibe_gpu::sdf::gradient::sdf_capsule_grad_3d;

fn brush_aside(leaf: ParticleState_3d, feet: vec3f, velocity: vec3f) -> ParticleState_3d {
    let low = feet + vec3f(0.0, 0.3, 0.0);
    let high = feet + vec3f(0.0, 1.5, 0.0);
    let sample = sdf_capsule_grad_3d(leaf.position, low, high, 0.3);
    let surface = surface_from_grad_3d(sample, velocity);
    return contact_resolve_3d(leaf, 0.04, surface, ContactMaterial(0.2, 0.5, 0.3, 0.04));
}
```

The dimensions are in metres. For contact, the leaf is a sphere with a
radius of 4 cm.
