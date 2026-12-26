# Contributing to Gale

Gale follows the conventions of Nibe, the library it builds on. Read these
Nibe guides first. They apply here except where this page differs:

- [Writing shader contracts](https://github.com/phayes/nibe/blob/master/docs/contributing/contracts.md):
  what to promise callers, and how to state numerical limits.
- [Style guide](https://github.com/phayes/nibe/blob/master/docs/contributing/style_guide.md):
  wording of comments and documentation.
- [Writing tests](https://github.com/phayes/nibe/blob/master/docs/contributing/testing.md):
  the niffer test format. Ignore the parts about templates.

With the usual side-by-side checkouts, the same files are in
`../nibe/docs/contributing/`.

## What differs from Nibe

- **No templates.** Write WESL directly in `shaders/`, with tests beside it in
  `*.test.wesl`. Write out 2D and 3D versions by hand and keep them together.
  Rigid bodies, constraints, solvers and connected effects such as ropes are 3D only for now.
- **No documentation tags.** Leave out Nibe's `@family` and `@variant` lines.
- **Links in comments** use a plain code span, such as `particle_step_3d`.

## What belongs in Gale

A function belongs in Gale when it describes physical behavior: a force, a
time step, a collision response, a constraint. Mathematics, geometry, noise and
distance functions belong in Nibe. When Gale needs something general that Nibe
lacks, add it to Nibe first.

Put a module for one kind of object, such as a blade of grass or a rope, in
`shaders/effects/`. The other folders hold the general building blocks. Effects
may import those, but never the reverse.

Gale functions:

- take and return plain values. A function that needs many filtered reads may also
  take a texture and a sampler as parameters. Document the formats, filter and edge
  rule they need;
- never take pointers and never declare buffers, textures, samplers or workgroup
  memory. Only modules in `effects/` may use shared memory, and only by borrowing it
  from `workgroup::scratch`. Say so in the module's introduction;
- take the time step as `dt`, in seconds;
- document the units of each parameter, and the range of inputs they support;
- return the state unchanged when an input gives no usable direction, such as
  a contact without a normal, and say so in their documentation.

## Add or change a function

1. Search Gale and Nibe for something that already does the job.
2. Write the function and its documentation in the module it belongs to.
3. Write tests beside it with independently derived expected values. Show the
   derivation in a comment. See [the rules for tests](../../AGENTS.md#make-each-test-able-to-fail).
4. Call every public function from `tests/shaders/<module>.wesl`. The linker
   drops unused functions, so one that nothing calls is never validated.
   Names must be unique across that directory. If `examples/shaders/` already has a
   file with the module's name, add a suffix, as in `grass_effect.wesl`.

## Write a folder overview

In `docs/overviews/<folder>.md`, start with a title, explain what the folder
is for and give a concrete example of when to use it. Under `## Modules`,
list each public module once as `- name`, most useful first. The book builder
turns the list into a table. Each description comes from the first sentence
of the module's `//!` comment, so make sure it makes sense on its own.

Start another `##` section for a short WESL example when modules work
together. Write links relative to `docs/src/reference/<folder>.md`.

## Check your change

Install [niffer](https://github.com/phayes/niffer) with:

```sh
cargo install --locked --git https://github.com/phayes/niffer niffer
```

Then run:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo doc --locked --all-features --no-deps
niffer check
niffer test
rust-script docs/scripts/build_docs.rs
mdbook build docs
```

The last two update the reference in `docs/src/reference/` from the comments in
`shaders/`. Commit the result. They need `cargo install rust-script mdbook`.

The book's first page shows the demo from `demo/`. To see it in a local copy of the
book, add the demo after each `mdbook build`:

```sh
cargo run --locked --example link_demo
cp -R demo target/book/
python3 -m http.server 4181 --bind 127.0.0.1 --directory target/book
```

Then open <http://localhost:4181>.

When a change to the book, the shaders or the demo reaches `master`, GitHub publishes
[the book](https://phayes.github.io/gale/) and the demo. Publishing fails if
the committed reference is out of date.

`niffer test` needs a GPU. To run one module's tests, pass its path, such as
`niffer test dynamics::spring`. Read the totals: skipped tests are not passes.
Report checks that could not run.

On Apple Silicon, a correct test occasionally fails, most often while another
program uses the GPU. Run one GPU test process at a time and follow
[Nibe's guidance on intermittent wrong results](https://github.com/phayes/nibe/blob/master/docs/known_issues.md#intermittent-wrong-results-on-apple-silicon).
Never weaken a test to hide such a failure.

## Work on Nibe at the same time

`Cargo.toml` pins Nibe to a commit. To try unreleased Nibe changes, create
`.cargo/config.toml`, which git ignores:

```toml
[patch."https://github.com/phayes/nibe"]
nibe_gpu = { path = "/path/to/nibe/crates/nibe_gpu" }
```

Cargo and niffer then use that checkout. Results with the patch are not final:
once the Nibe change is pushed, update both `rev` values in `Cargo.toml`,
delete the patch, and run every check again.
