# Solvers

A solver works out how many parts move together. Use `xpbd` to keep the parts
of an object connected, and `gas` for smoke that billows and flows around
objects in a box of cells.

## Modules

- xpbd
- gas

## Keep parts together

A constraint solver adjusts an object's motion to keep its parts
together. Suppose a weight hangs from a cord. Gravity pulls the weight
down. If that stretches the cord, the solver moves the weight back
towards its support.

Gale uses extended position-based dynamics (XPBD). You choose how much
a link gives under load by setting its compliance, the inverse of
[stiffness](https://en.wikipedia.org/wiki/Stiffness). A metre of elastic
can stretch several centimetres under the same weight that barely
lengthens a steel wire.

For familiar connections in 3D, such as a hinge or a link in a strand,
start with the [constraints](constraints.md). Use the solver directly
for a rule of your own. For example, a bead sliding along a horizontal
rod should stay free to move along it even as the solver draws it back
towards the rod.

## Choose a correction

For a rod along the x axis, the bead's height and depth are two
independent errors. Use the scalar correction for each and leave x
alone. To pull the bead towards a single point instead, use the vector
correction for the full 3D offset.

For a rope with many links, one correction per link can leave visible
stretch. [Ropes, cloth and plants](../connected_objects.md#choose-the-number-of-steps)
explains how shorter steps help.
