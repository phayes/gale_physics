# Water, tracks and fields of grass

Some effects belong to a place and not to an object: ripples on a pond, footprints
in snow, a path trampled through a meadow. Gale simulates them on a grid of square
cells. This page explains what the grids have in common, and how to set one up.

## Choose an effect

| To make | Use | Reads neighbours | Bytes per cell |
|---|---|---|---|
| Ripples and wakes on still water | [`effects::ripples`](reference/effects/ripples.md) | Yes | 12 |
| Tracks and footprints in snow, sand or mud | [`effects::soft_ground`](reference/effects/soft_ground.md) | Yes | 20 |
| Low mist that parts around objects | [`effects::mist`](reference/effects/mist.md) | Yes | 16 |
| Large areas of distant grass and crops | [`effects::vegetation`](reference/effects/vegetation.md) | No | 24 |

Each function updates one cell. Your application owns the buffers and decides how
large the grid is, where it lies and when it runs.

## Use two buffers

A cell of water needs the heights of its neighbours from before the step. If it wrote
its result into the same buffer, the next cell would read a mix of old and new values.

Keep two buffers of the same size. Each dispatch reads one and writes every cell of the
other. Then they swap roles, and the next dispatch reads what the last one wrote. Draw
from the buffer that was written last.

`vegetation` never reads neighbours, so one buffer is enough for it.

## Run a fixed number of steps per second

Choose one time step for water and soft ground, such as 1/120 of a second, and keep it:

1. Add the time since the last frame to a counter.
2. Run a step and subtract its length, for as long as the counter holds a whole step.
3. Leave the rest for the next frame.

At 60 frames per second this gives two steps per frame, and at 144 often one or none.
Limit the number of steps in one frame, so a slow frame doesn't cause an even slower one.

The fixed step matters. Water can grow ever higher waves when its step changes, and
the same footstep would leave different tracks at different frame rates.

In each step, use the position that your objects had at the end of that step, not at the
end of the frame. Otherwise a fast object makes separate dents instead of a track.

`vegetation` follows its springs exactly and can take one step per frame. So can `mist`, as
long as the wind crosses at most a quarter of a cell in it.

## Choose the size of the cells

Small cells show more detail, but halving their size takes four times as many. For water
it also doubles the number of steps, because a wave can only cross part of a cell in each.

| Effect | Cell size |
|---|---|
| Water | At most an eighth of the shortest wave that matters |
| Soft ground | At most a quarter of the width of the smallest object |
| Mist | 0.15 to 0.3 m, and at most the width of the smallest object |
| Vegetation | 0.25 to 0.5 m for grass |

## Handle the edges

Cells at the edge of the grid lack a neighbour. Pass the cell itself in its place, or for
water its own height. The edge then acts as a wall: waves bounce back and
snow stays inside. Where water should seem to continue, add
[`ripple_edge_damping`](reference/effects/ripples.md#ripple_edge_damping) in a band along the
edge.

An object that pushes snow against such a wall piles it up high. Where the snow should fall
off the edge, pass `GroundCell(0.0, 0.0, ground_open, 0.0, 0.0)` to
[`ground_spread`](reference/effects/soft_ground.md#ground_spread) as the missing neighbour.
A cell of zeros doesn't work here, because it counts as covered by an object.

For mist, do pass a cell of zeros. It stands for an even layer that goes on beyond the edge.

## Follow the player

A grid that covers a whole landscape would be too large. Store only a window around the
player and move it along. Marks that leave the window are forgotten.

Moving the window doesn't need to copy any cells. Number the cells of the landscape, and
let each one always use the same place in the buffer: its number, divided by the size of
the window, gives a remainder. That is the slot. When the window moves by one cell, the
column that leaves makes room for the column that enters, and all the others stay where
they are.

The slots that enter still hold old marks from the other side of the window. So before
every read, check that the cell was already in the window when the buffer was written.
If not, treat it as untouched. This goes for neighbours too.

```wesl
import gale_physics::effects::soft_ground::{GroundCell, ground_open};
import nibe_gpu::memory::moving_grid::{moving_grid_contains_2d, moving_grid_slot_2d};

const size = vec2u(128u, 128u);

@group(0) @binding(0) var<storage> old_cells: array<GroundCell>;

// Read a cell of the landscape. `window` is the first cell of the window at the time when
// `old_cells` was written.
fn read(window: vec2i, cell: vec2i) -> GroundCell {
    if moving_grid_contains_2d(cell, window, size) {
        return old_cells[moving_grid_slot_2d(cell, size)];
    }
    return GroundCell(0.0, 0.0, ground_open, 0.0, 0.0);
}
```

To find the cell at a position, divide the position by the cell size and round down.
Move the window only in frames that run a step, because the first step carries the marks
from the old window into the new one.

The [snow example](https://github.com/phayes/gale_physics/tree/master/examples/shaders/snow.wesl)
puts this together.

## Let other effects use the surface

Leaves can land on snow and float on water. Blend the heights of the four cells around a
leaf, find the slope from their differences, and pass both to
[`surface_from_height_3d`](reference/collision/surface.md#surface_from_height_3d). The
result works with every contact function. The
[leaves example](https://github.com/phayes/gale_physics/tree/master/examples/shaders/leaves.wesl)
does this for both.
