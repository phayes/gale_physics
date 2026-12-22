# Agent instructions

Before working in this repository, read [the contributor guide](docs/contributing/index.md)
and follow its workflow. It links to the Nibe guides that also apply here.

Edit shaders in `shaders/` directly. Gale has no templates or generated shaders.

Search Nibe before writing a helper. A function that is useful without physics
belongs in Nibe: report it instead of adding it here. Use source code to
establish current behavior; the design proposal in Nibe describes plans.

## Make each test able to fail

A test is only useful if a bug in the code under test would make it fail.
Avoid tests that pass by construction:

- Don't compare a function with the call it delegates to. A Gale function that
  wraps a Nibe function must be checked against literal values or an
  independent closed form, not against the Nibe function.
- Don't assert facts that WGSL or the GPU already guarantee.
- Don't derive the expected value from the result being checked, and don't
  build inputs that leave the asserted property unchanged whatever the code does.
- When testing an end state, also check that something happened on the way. A
  blade that never moves also ends at rest.

If you find such a test, replace it with one that checks real behavior, or
remove it when other tests already cover that behavior.
