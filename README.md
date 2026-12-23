<p align="center">
  <img src="misc/gale_logo.webp" alt="Gale logo: a weasel facing into the wind among blowing leaves" width="480">
</p>

# Gale

**Composable GPU visual physics for [WESL](https://wesl-lang.dev/) shaders.**

Gale is a library of shader functions for effects that respond physically to a
scene: grass that bends around a character, leaves in the wind, rain that
bounces, and a campfire that leans with every gust. You import functions into your own compute shaders. Your
application keeps control of the buffers, dispatches and rendering.

Effects react to gameplay objects, but never push back on them. If you need
gameplay physics, use an engine such as Rapier or Jolt.

**[Explore a windy meadow](https://phayes.github.io/gale_physics/demo/)**,
**[steer a boat through a storm](https://phayes.github.io/gale_physics/demo/ocean.html)** or
**[sail a tall ship, or wreck her](https://phayes.github.io/gale_physics/demo/ship.html)** in a
browser with WebGPU.

**Status:** early development. Expect breaking changes.

## Read the book

- [The Gale book](https://phayes.github.io/gale_physics/): what Gale does, and
  a first shader.
- [Building a frame](https://phayes.github.io/gale_physics/building_a_frame.html):
  units, the order of the steps, and limits on the time step.
- [Ropes, cloth and plants](https://phayes.github.io/gale_physics/connected_objects.html):
  which effect to choose, and how to set it up.
- [Water, tracks and fields of grass](https://phayes.github.io/gale_physics/grids.html):
  effects that belong to a place, and grids that follow the player.
- [Open sea](https://phayes.github.io/gale_physics/open_sea.html):
  waves to the horizon, and boats that float on them.
- [Tall ship](https://phayes.github.io/gale_physics/tall_ship.html):
  masts, ropes and sails that drive a ship through the waves.
- [Smoke and fire](https://phayes.github.io/gale_physics/smoke_and_fire.html):
  how to build and draw a campfire.
- Reference: [collision](https://phayes.github.io/gale_physics/reference/collision.html),
  [constraints](https://phayes.github.io/gale_physics/reference/constraints.html),
  [dynamics](https://phayes.github.io/gale_physics/reference/dynamics.html),
  [effects](https://phayes.github.io/gale_physics/reference/effects.html),
  [fields](https://phayes.github.io/gale_physics/reference/fields.html) and
  [solvers](https://phayes.github.io/gale_physics/reference/solvers.html).

## Use Gale

Gale builds on [Nibe](https://github.com/phayes/nibe) and
[workgroup](https://github.com/phayes/workgroup). Register all three packages
with the `wesl` compiler:

```rust
let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
for package in gale_physics::shader_packages() {
    resolver.add_package(package);
}
```

Then import functions by module path:

```wesl
import gale_physics::dynamics::spring::spring_from_stiffness;
```

Gale is tested with a [fork of wgpu](https://github.com/phayes/wgpu), at the commit
pinned in [`Cargo.toml`](Cargo.toml), and in Chrome. Released versions of wgpu are
not tested.

## See it move

[`examples/shaders/`](examples/shaders) holds complete compute shaders for grass,
leaves, rain, hair, ferns, a tree with a rope swing, a flag, a pond, snow, a rock and a
campfire that share a scene with one moving shape. Another set, whose names start with
`ocean_`, makes open sea with a boat and barrels. Those that start with `ship_` sail a tall
ship on the same sea. The [meadow](https://phayes.github.io/gale_physics/demo/),
[ocean](https://phayes.github.io/gale_physics/demo/ocean.html) and
[tall ship](https://phayes.github.io/gale_physics/demo/ship.html) demos run them in a browser
that supports WebGPU. To run them from your own checkout:

```sh
cargo run --example link_demo
python3 -m http.server 4180 --bind 127.0.0.1 --directory demo
```

Then open <http://localhost:4180>, <http://localhost:4180/ocean.html> or
<http://localhost:4180/ship.html>. To time the effects on your GPU, open
<http://localhost:4180/benchmark.html> while nothing else is using it.

## Develop

See the [contributor guide](docs/contributing/index.md). The
[roadmap](ROADMAP.md) describes where the project is heading.

## License

Licensed under either [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at
your option.
