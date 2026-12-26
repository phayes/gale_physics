# Design: cloth that tears

Status: steps 1 to 3 are built. Step 2 went over its 25% limit with the first settings, so the
documentation suggests better ones. See [the GPU measurements](#what-the-gpu-measurements-showed).
Step 4 was dropped, because the flag demo doesn't need to rip. It extends `effects::cloth`, for flags and sails
now and for the panels of a hot air balloon later.

## Summary

- **Links break for good when their tension passes the fabric's strength.** The solver already
  works out that tension, so this adds a comparison, not a new solver.
- **Each point stores one more word.** It records which of the point's links are cut and how strong the
  fabric is there. The application saves it between frames. Zero means whole cloth of normal strength.
- **Rips spread by themselves.** When a link breaks, its load moves to the links at the tip of the rip.
- **Strong lines stop rips.** Raise the strength along a hem, seam or rope.
- **Punctures use a swept ball.** One call cuts every link that a bullet, spike or branch passes.
- **Points are never split or added.** Drawing opens the slit halfway between two points.

The main limit is that strength holds only for one fixed step rate and grid. A CPU test, described below,
showed that the load that starts a rip changes with both. The effect is small enough to
tune around if the fabric stretches slightly.

## How tearing works

### Which links can break

Only links between neighbours along a row or column can break. The others follow from them:

- A **diagonal** link stops working when any side of its cell is cut.
- A **bending** link spans two neighbour links. It stops working when either one is cut.

### When a link breaks

`cloth_relax_xpbd` pulls each link once per step. The size of that pull, divided by `dt * dt`, is
the link's tension in newtons. A link breaks when

    tension > strength * scale * width

- `strength` is the fabric's strength in newtons per metre of rip.
- `scale` is the smaller of the two points' strength scales. A rip that runs into a strong line
  must break a link whose ends are both on that line.
- `width` is how much cloth the link carries, measured across it on the flat pattern.

The link still pulls during the step in which it breaks. From then on it does nothing. Squeezed links never
break. Neither does a link between two pins, because the solver has no tension for it.

Use tension instead of stretch. Each step solves every link once, so links stretch more than the
material says, and the extra stretch depends on the step rate.

Compare each step's tension directly. Averaging over 1/60 s gave almost the same ripping load, but
more links broke away from the rip.

## What the CPU test showed

The test copied the solver's pass order in Python, for a flat sheet 1 m square with 0.8 kg/m². The
sheet had a strength of 60 N/m and a notch cut a quarter of the way across. One edge was fixed and
the opposite edge was pulled harder and harder. The table gives the pull at which the notch started to run,
on a grid of 32 by 32 points.

| Stretch compliance | 600 steps/s | 1200 steps/s | 2400 steps/s |
|---|---|---|---|
| 1e-6, as the flag uses now | 26 N/m | 18 N/m | 14 N/m |
| **1e-3** | **30 N/m** | **25 N/m** | **30 N/m** |
| 4e-3 | 44 N/m | 50 N/m | Didn't run at 60 N/m |

- **Nearly rigid cloth tears more easily at higher step rates.** At low rates, the solver's own
  stretch spreads the load away from the tip of the notch.
- **A little real stretch hides most of that.** With 1e-3, a pull of 25 N/m stretches the cloth by about 2.5%.
- **The grid matters too.** With 1e-3 at 1200 steps/s, the notch ran at 35 N/m with 16 points per
  side, 25 with 32 and 23 with 48. A finer grid concentrates more load at the tip.
- **A light pull is safe.** At 5 N/m the notch never grew.
- **Strong seams work.** A band six times as strong stopped every rip under a final pull of 30 N/m.
  At 60 N/m the rip broke through at 1200 steps/s, because the band then carried the whole load alone.
- **Whole cloth breaks near its supports first.** At 1200 steps/s, an uncut sheet tore at a pull
  below 50 N/m, although its strength was 60. Reinforce pinned edges, as real sails do.

This was one flat scene with no wind, folds or collisions, and it used higher precision than a GPU. Repeat the
rate and grid comparison on the GPU before publishing any numbers.

## What the GPU measurements showed

These runs used the real solver on an M1 Max, with the same sheet and rising pull as the CPU test. The
tables give the pull in N/m at which the notch starts to run.

**The settings proposed above go over the 25% limit.** With stretch compliance 1e-3 and shear
compliance 1e-4, the pull varies by 39% across these grids at 1200 steps/s, and by 36% across step
rates on the 16 by 16 grid.

| Grid | 600 steps/s | 1200 steps/s | 2400 steps/s |
|---|---|---|---|
| 16 by 16 | 29.7 | 34.5 | 40.3 |
| 24 by 24 | | 28.5 | |
| 32 by 32 | 29.0 | 24.9 | 29.7 |

There are two causes:

- **The diagonal links were 10 times stiffer than the stretch links.** They carried load that the strength
  check never sees, and a higher step rate let them carry more.
- **A finer grid gathers more load at the tip of a rip.** The pull that starts a rip follows the square
  root of the point spacing, as crack theory predicts.

### Suggested settings

These are suggestions in the documentation. The solver doesn't enforce them.

1. Make the shear compliance 100 times the stretch compliance, for example 1e-1 and 1e-3.
2. Run at least 1200 steps per second.
3. When the grid changes, multiply `strength` by `sqrt(old_spacing / new_spacing)`.

Difference between the highest and lowest pull across grids of 15, 19, 27 and 31 points per side:

| Case | 1200 steps/s and above | Including 600 steps/s |
|---|---|---|
| Stretch compliance 1e-3, notch a quarter of the width | 8% | 29% |
| Notch about half the width | 6% | 25% |
| Pull built up 2.5 times more slowly | 19% | 50% |
| Three times softer | 6% | 13% |
| Three times stiffer | 25% | 75% |

What these settings don't settle:

- **Notch length hardly matters.** Quarter and half notches both start at about 13 N/m. With soft diagonals, load
  passes only a short way sideways, so a longer notch adds little at the tip.
- **Some links break away from the rip,** at most 8 before the sheet came apart. In 3 of the 76 runs
  the rip left its row.
- **The scene is still one flat sheet,** without wind, folds or collisions.

### What the documentation must tell callers

- Choose a grid and a fixed step rate first. Then tune `strength` by eye. It isn't a value to
  copy from a fabric datasheet.
- Give tearable cloth a stretch compliance around 1e-3. Heavier or finer grids may need another value.
- Run a fixed number of steps per second. The flag demo now takes ten steps per frame whatever the
  frame rate, so it has to change.

## Changes to `effects::cloth`

Existing callers can change, because Gale doesn't promise compatibility.

```wesl
public struct ClothOptions {
    max_pins: u32,   // Pins that record their pull, as now. Zero records none.
    tears: bool,     // Reserve one word per point and let links break.
}

public struct ClothMaterial {
    // ... existing fields ...
    strength: f32,   // Newtons per metre. Used only when the sheet can tear.
}

// Replaces `cloth_begin_with_pull`.
cloth_begin_with(columns: u32, rows: u32, cut: ClothCut, options: ClothOptions, ctx: WorkgroupContext) -> Cloth

// Save and restore a point's cuts and strength scale.
cloth_store_tears(cloth: Cloth, point: u32, tears: u32)
cloth_tears(cloth: Cloth, point: u32) -> u32

// Make the fabric at a point stronger or weaker. Scale 1 is normal.
cloth_tears_reinforced(tears: u32, scale: f32) -> u32

// Cut this point's links that pass within `radius` of a ball moving from `start` to `end`.
cloth_puncture(cloth: Cloth, point: u32, start: vec3f, end: vec3f, radius: f32)

// Which of a cell's four sides are cut, for drawing. Takes saved words, not a `Cloth`.
cloth_cell_cuts(corner: u32, right: u32, below: u32) -> vec4<bool>
```

`cloth_begin` stays, for sheets that neither tear nor record forces.

### The word for each point

| Bits | Meaning |
|---|---|
| 0 | The link to the next column is cut |
| 1 | The link to the next row is cut |
| 8 to 15 | Strength scale in sixteenths, up to 255/16. Zero means 1 |

A whole word per point uses more memory than packed bits, but it needs no atomics. During a pass, only
one invocation solves the link that starts at a given point, so only that invocation writes the word. A
barrier follows each pass, so later passes see the new cuts in the same step.

### Memory

Tearing raises the cost from 6 words per point to 7.

| Sheet | Points | Words | Fits in 16 KB (4,096 words) |
|---|---|---|---|
| Flag | 512 | 3,600 | Yes |
| Sail with 25 pins recorded | 506 | 3,650 | Yes |
| Balloon panel, 9 by 33 | 297 | 2,089 | Yes |

The allocator uses 8 of those words, so the largest tearable sheet has 581 points instead of 677.

### Changes to existing functions

- **`cloth_relax_xpbd`** skips cut links and breaks overloaded ones. A sheet that can't tear must
  take the same path as today.
- **`cloth_normal`** uses the point itself in place of a neighbour across a cut, as it already does at
  an edge. A flap then faces its own way in the wind. With no neighbours left along one direction, the result
  is zero, and callers already handle that.
- **`cloth_pull`** needs no change. A broken link to a pin stops adding to its pull.
- **Mass** stays the same. A cut doesn't remove cloth.

### Punctures

Call `cloth_puncture` for every point, between steps, when other points' positions are safe to read. It compares the ball's
path with each link using `segment_closest_parameters_3d` from Nibe. Positions are in 3D, so a bullet
pierces every layer of folded cloth in its way.

A ball narrower than half the point spacing can pass through a cell without touching a link. The documentation
must tell callers to use a radius of at least half the spacing.

## Drawing

Skipping torn cells would leave a gap one cell wide. Instead, draw each torn cell as four
quarters, one per corner:

- Along a whole side, the two quarters meet at its midpoint, as now.
- Along a cut side, each quarter ends half a cell from its own corner, in the direction its
  cloth already runs.
- In the middle, corners still joined around the cell share one centre point.

The slit opens cleanly and no cloth disappears. Rips follow rows and columns, so a diagonal rip
looks like stairs. A finer grid makes the steps smaller.

Keep this in the flag example until the sails need it too. Only `cloth_cell_cuts` goes in the library.

## Tests

| Check | Independent expectation |
|---|---|
| One link stretched by a known amount | Breaks just above the tension worked out by hand, holds just below |
| A hanging strip of cloth | Each link carries the weight below it, so only the top link breaks when strength sits between the two highest loads |
| A cut link | Its two halves fall freely, and match a free particle |
| Diagonal and bending links by a cut | Do nothing, checked for each side of a cell |
| Strength scale | Halving it halves the breaking tension, and zeroed storage means 1 |
| Squeezed link | Never breaks at a low strength |
| Notched sheet, light pull | The notch holds, and the sheet visibly stretched |
| Notched sheet, heavy pull | The rip crosses the weak cloth and stops at a strong line |
| Same sheet at 600 and 1200 steps/s | Ripping loads within 25% of each other |
| Puncture | Cuts exactly the links in reach, through two folded layers |
| Normals beside a cut | Match each side's own plane when the sides point different ways |
| Every workgroup size | The same links break |
| Sheet that can't tear | Gives the same results as before the change |

## Order of work

1. Breaking links and the saved word, with tests.
2. The step rate and grid comparison on the GPU. **Stop here and rethink if ripping loads differ by more than 25%.**
3. Strength scales, normals and punctures.
4. Dropped: a flag demo that rips.
5. Sails that rip in a storm, if wanted.

## Not included

- **Rips at any angle,** which would cut through cells and add points while running.
- **Cloth that collides with itself.** Torn flaps can pass through each other.
- **Fraying, and cloth weakened by earlier strain.**
- **Air leaking from a balloon.** It will need the open area of a rip, which can be added up from the
  gaps between cut points.

## Risks

- **Speed is unknown.** Tearable cloth reads extra words for every link. Compare the flag with and without tearing.
- **Sudden jerks.** A snapping flag or a hard collision can overload a link for a single step. If cloth tears when it
  shouldn't, require the overload to last for two steps, using a spare bit.
- **Loose scraps.** A point with all four links cut drifts away as a speck. The demo can fade it out. Scraps
  that travel far from the origin also lose precision.
