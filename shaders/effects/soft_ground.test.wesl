// The reference heights in the footprint tests come from a separate model in Python.

import gale_physics::effects::soft_ground::{
    GroundCell,
    GroundMaterial,
    ground_open,
    ground_press,
    ground_refill,
    ground_slump,
    ground_spread
};
import nibe_gpu::hash::float::hash_to_unit_vec3f;
import nibe_gpu::hash::integer::pcg3d;

// Two copies of a square grid. Each pass reads one and writes the other.
@group(1) @binding(0) var<storage, read_write> cells: array<GroundCell>;

const material = GroundMaterial(0.2, 0.25, 0.5, 10.0);

// Returns a cell that no object has pressed yet.
fn unpressed(height: f32, loose: f32, ceiling: f32, exit_distance: f32) -> GroundCell {
    return GroundCell(height, loose, ceiling, exit_distance, 0.0);
}

// Pressing from 0.1 to -0.1 displaces the whole 0.1 rim. A quarter of the untouched 0.1 below
// packs down. The remaining 0.075 brings the displaced amount to 0.175, added to the 0.01
// already loose.
@expects(vec4(true))
fn test_ground_press() -> vec4<bool> {
    let cell = ground_press(unpressed(0.1, 0.01, ground_open, 3.0), -0.1, material);
    return vec4(
        cell.height == -0.1 && cell.pressed == -0.1,
        abs(cell.loose - 0.185) < 1e-6,
        cell.ceiling == -0.1,
        cell.exit_distance == 3.0,
    );
}

// Sand sliding into a mark 0.1 deep keeps the old packing depth. Pressing from -0.04 to -0.1
// frees all 0.06. Pressing on to -0.14 packs a quarter of the new 0.04. If sliding alone
// lowered the surface to -0.12, packing starts there.
@expects(vec3(true))
fn test_ground_press_again() -> vec3<bool> {
    let fallen = GroundCell(-0.04, 0.0, ground_open, 0.0, -0.1);
    let same = ground_press(fallen, -0.1, material);
    let deeper = ground_press(fallen, -0.14, material);
    let slid = ground_press(GroundCell(-0.12, 0.0, ground_open, 0.0, -0.1), -0.14, material);
    return vec3(
        abs(same.loose - 0.06) < 1e-6 && same.pressed == -0.1,
        abs(deeper.loose - 0.09) < 1e-6 && deeper.pressed == -0.14,
        abs(slid.loose - 0.015) < 1e-6 && slid.pressed == -0.14,
    );
}

// The ground stops at its full depth of 0.2, which displaces 0.2 * 0.75 = 0.15. An object
// above the surface only sets the ceiling. When it leaves, the ceiling opens.
@expects(vec4(true))
fn test_ground_press_limits() -> vec4<bool> {
    let deep = ground_press(unpressed(0.0, 0.0, ground_open, 0.0), -5.0, material);
    let above = ground_press(unpressed(0.0, 0.0, ground_open, 0.0), 0.3, material);
    let left = ground_press(deep, ground_open, material);
    return vec4(
        deep.height == -0.2 && deep.ceiling == -0.2,
        abs(deep.loose - 0.15) < 1e-6,
        above.height == 0.0 && above.loose == 0.0 && above.ceiling == 0.3,
        left.height == -0.2 && left.ceiling == ground_open,
    );
}

// In the open, 15% of the 0.08 loose material settles, which is 0.012. Below the object there
// is only room for 0.005, so the cell fills up. Identical neighbours exchange equal amounts.
@expects(vec2(true))
fn test_ground_spread_settles() -> vec2<bool> {
    let below = unpressed(-0.1, 0.08, -0.095, 2.0);
    let covered = ground_spread(below, below, below, below, below);
    let open = unpressed(-0.1, 0.08, ground_open, 2.0);
    let uncovered = ground_spread(open, open, open, open, open);
    return vec2(
        covered.height == -0.095 && abs(covered.loose - 0.075) < 1e-6 && covered.exit_distance > 0.0,
        abs(uncovered.height + 0.088) < 1e-6 && abs(uncovered.loose - 0.068) < 1e-6
            && uncovered.exit_distance == 0.0,
    );
}

// An open cell keeps 85% of 0.4 loose, which is 0.34. Each open neighbour takes 0.1875 of that
// and the covered one takes nothing, so 0.4375 of it remains. An open neighbour with nothing
// loose gains 0.06375. A full neighbour gains nothing.
@expects(vec3(true))
fn test_ground_spread_drifts_between_open_cells() -> vec3<bool> {
    let loaded = unpressed(0.0, 0.4, ground_open, 0.0);
    let empty = unpressed(0.0, 0.0, ground_open, 0.0);
    let full = unpressed(-0.1, 0.0, -0.1, 0.0);
    let source = ground_spread(loaded, empty, empty, empty, full);
    let side = ground_spread(empty, empty, empty, empty, loaded);
    let covered = ground_spread(full, empty, loaded, empty, empty);
    return vec3(
        abs(source.height - 0.06) < 1e-6 && abs(source.loose - 0.14875) < 1e-6,
        side.height == 0.0 && abs(side.loose - 0.06375) < 1e-6,
        covered.loose == 0.0 && covered.height == -0.1,
    );
}

// The full cell is 1.5 cells from an exit. Each closer neighbour receives a quarter of its
// loose material times the distance difference, 1.5 - 0.7071 along x and 1.5 - 1 along z. The
// neighbour more than a cell farther away sends a full quarter of its 0.4 back.
//
// Its closest neighbours are 0.7071 cells from an exit along x and 1 along z. The distance u
// measured in a straight line solves (u - 0.7071)^2 + (u - 1)^2 = 1. The new distance lies
// halfway between the old one and u.
@expects(vec3(true))
fn test_ground_spread_moves_towards_exit() -> vec3<bool> {
    let here = unpressed(0.0, 0.8, 0.0, 1.5);
    let cell = ground_spread(
        here,
        unpressed(0.0, 0.0, 0.0, 0.70710678),
        unpressed(0.0, 0.4, 0.0, 3.0),
        unpressed(0.0, 0.0, 0.0, 1.0),
        here,
    );
    let kept = 0.8 * (1.0 - 0.25 * (1.5 - 0.70710678) - 0.125) + 0.1;
    let estimate = 0.5 * (1.70710678 + sqrt(2.0 - 0.29289322 * 0.29289322));
    return vec3(
        cell.height == 0.0,
        abs(cell.loose - kept) < 1e-6,
        abs(cell.exit_distance - 0.5 * (1.5 + estimate)) < 1e-6,
    );
}

// A covered cell next to four open ones gives each a quarter of 0.70710678 of its loose
// material in the first pass.
@expects(vec2(true))
fn test_ground_spread_first_pass() -> vec2<bool> {
    let full = unpressed(-0.1, 0.4, -0.1, 0.0);
    let open = unpressed(0.0, 0.0, ground_open, 0.0);
    let centre = ground_spread(full, open, open, open, open);
    let side = ground_spread(open, open, full, open, open);
    return vec2(abs(centre.loose - 0.11715729) < 1e-6, abs(side.loose - 0.070710678) < 1e-6);
}

// At a rate of 10 for 0.0693 s, half the excess height can slide, split into eighths for the
// neighbours. A slope of 0.5 across cells of width 0.1 allows differences of 0.05 across a side
// and 0.0707 across a corner. The cell at 0.4 loses (0.35 + 0.3292893) / 16 to the two lower
// cells.
@expects(vec3(true))
fn test_ground_slump_flows() -> vec3<bool> {
    let open = vec4f(ground_open);
    let dt = 0.069314718;
    let high = ground_slump(unpressed(0.4, 0.0, ground_open, 0.0), vec4f(0.0, 0.4, 0.4, 0.4), open, vec4f(0.4, 0.4, 0.0, 0.4), open, 0.1, material, dt);
    let low = ground_slump(unpressed(0.0, 0.0, ground_open, 0.0), vec4f(0.0, 0.4, 0.0, 0.0), open, vec4f(0.0), open, 0.1, material, dt);
    let gentle = ground_slump(unpressed(0.04, 0.0, ground_open, 0.0), vec4f(0.0), open, vec4f(0.0), open, 0.1, material, dt);
    return vec3(
        abs(high.height - 0.35754442) < 1e-6,
        abs(low.height - 0.021875) < 1e-6,
        gentle.height == 0.04,
    );
}

// Very slow sliding still moves material. At a rate of 1e-6 for 0.01 s, a cell at zero gains
// an eighth of 1e-8 from a neighbour 1 higher.
@expects(true)
fn test_ground_slump_slow() -> bool {
    let open = vec4f(ground_open);
    let slow = GroundMaterial(0.2, 0.0, 0.0, 1e-6);
    let cell = ground_slump(unpressed(0.0, 0.0, ground_open, 0.0), vec4f(1.0, 0.0, 0.0, 0.0), open, vec4f(0.0), open, 0.1, slow, 0.01);
    return abs(cell.height / 1.25e-9 - 1.0) < 1e-3;
}

// Each of two neighbours could supply 0.0219, but only 0.016 fits. Each fills one eighth of
// that space, 0.002. The same transfer must reduce the donor's height by 0.002.
@expects(vec2(true))
fn test_ground_slump_stops_at_object() -> vec2<bool> {
    let open = vec4f(ground_open);
    let dt = 0.069314718;
    let covered = unpressed(0.0, 0.0, 0.016, 0.0);
    let filled = ground_slump(covered, vec4f(0.4, 0.4, 0.0, 0.0), open, vec4f(0.0), open, 0.1, material, dt);
    let giver = ground_slump(unpressed(0.4, 0.0, ground_open, 0.0), vec4f(0.0, 0.4, 0.4, 0.4), vec4f(0.016, open.yzw), vec4f(0.4), open, 0.1, material, dt);
    return vec2(abs(filled.height - 0.004) < 1e-6, abs(giver.height - 0.398) < 1e-6);
}

// A rate of 2 for 0.34657 s halves both marks and rims. An object that rests on the mark
// keeps it down.
@expects(vec3(true))
fn test_ground_refill() -> vec3<bool> {
    let dt = 0.34657359;
    return vec3(
        abs(ground_refill(unpressed(-0.1, 0.0, ground_open, 0.0), 2.0, dt).height + 0.05) < 1e-6,
        abs(ground_refill(unpressed(0.1, 0.0, ground_open, 0.0), 2.0, dt).height - 0.05) < 1e-6,
        ground_refill(unpressed(-0.1, 0.0, -0.08, 0.0), 2.0, dt).height == -0.08,
    );
}

// A cell slid to -0.1 while nothing touched it, or while an object hung just above. Neither
// counts as a press. When it has filled up to -0.04 again, the first press back to -0.1
// packs a quarter of the 0.06.
@expects(vec2(true))
fn test_ground_press_ignores_sliding() -> vec2<bool> {
    let slid = unpressed(-0.1, 0.0, ground_open, 0.0);
    let open = ground_press(slid, ground_open, material);
    let hovering = ground_press(slid, -0.09, material);
    let filled = GroundCell(-0.04, 0.0, ground_open, 0.0, open.pressed);
    return vec2(
        open.pressed == 0.0 && hovering.pressed == 0.0,
        abs(ground_press(filled, -0.1, material).loose - 0.045) < 1e-6,
    );
}

// As the mark recovers, its packing threshold rises too. The fresh half can pack again. Contact
// keeps the threshold fixed even when the object rests on loose material above the old mark.
@expects(vec3(true))
fn test_ground_refill_packs_again() -> vec3<bool> {
    let dt = 0.34657359;
    let open = ground_refill(GroundCell(-0.1, 0.0, ground_open, 0.0, -0.1), 2.0, dt);
    let held = ground_refill(GroundCell(-0.1, 0.0, -0.1, 0.0, -0.1), 2.0, dt);
    let held_higher = ground_refill(GroundCell(-0.06, 0.0, -0.06, 0.0, -0.1), 2.0, dt);
    return vec3(
        abs(open.pressed + 0.05) < 1e-6 && abs(ground_press(open, -0.1, material).loose - 0.0375) < 1e-6,
        held.pressed == -0.1,
        held_higher.pressed == -0.1,
    );
}

// With no exit, the estimated distance must stop growing at 65536 cells.
@expects(true)
fn test_ground_spread_without_exit() -> bool {
    let far = unpressed(0.0, 0.1, 0.0, 65536.0);
    let cell = ground_spread(far, far, far, far, far);
    return cell.exit_distance == 65536.0 && abs(cell.loose - 0.1) < 1e-6;
}

fn at(copy: u32, p: vec2i, size: i32) -> u32 {
    return u32((i32(copy) * size + p.y) * size + p.x);
}

// Returns a neighbour, or the cell itself at the edge of the grid.
fn neighbour(copy: u32, p: vec2i, offset: vec2i, size: i32) -> GroundCell {
    let other = p + offset;
    let inside = all(other >= vec2i(0)) && all(other < vec2i(size));
    return cells[at(copy, select(p, other, inside), size)];
}

fn slumped(copy: u32, p: vec2i, size: i32, spacing: f32, ground: GroundMaterial, dt: f32) -> GroundCell {
    let a = neighbour(copy, p, vec2i(-1, 0), size);
    let b = neighbour(copy, p, vec2i(1, 0), size);
    let c = neighbour(copy, p, vec2i(0, -1), size);
    let d = neighbour(copy, p, vec2i(0, 1), size);
    let e = neighbour(copy, p, vec2i(-1, -1), size);
    let f = neighbour(copy, p, vec2i(1, -1), size);
    let g = neighbour(copy, p, vec2i(-1, 1), size);
    let h = neighbour(copy, p, vec2i(1, 1), size);
    return ground_slump(
        cells[at(copy, p, size)],
        vec4f(a.height, b.height, c.height, d.height),
        vec4f(a.ceiling, b.ceiling, c.ceiling, d.ceiling),
        vec4f(e.height, f.height, g.height, h.height),
        vec4f(e.ceiling, f.ceiling, g.ceiling, h.ceiling),
        spacing,
        ground,
        dt,
    );
}

fn spread_all(copy: u32, size: i32) {
    for (var y = 0; y < size; y++) {
        for (var x = 0; x < size; x++) {
            let p = vec2i(x, y);
            cells[at(1u - copy, p, size)] = ground_spread(
                cells[at(copy, p, size)],
                neighbour(copy, p, vec2i(-1, 0), size),
                neighbour(copy, p, vec2i(1, 0), size),
                neighbour(copy, p, vec2i(0, -1), size),
                neighbour(copy, p, vec2i(0, 1), size),
            );
        }
    }
}

// Sum settled and loose heights separately in the first copy. Multiplying each sum by one
// cell's area gives the corresponding volume relative to untouched ground.
fn volume(size: i32) -> vec2f {
    var total = vec2f(0.0);
    for (var i = 0u; i < u32(size * size); i++) {
        total += vec2f(cells[i].height, cells[i].loose);
    }
    return total;
}

const foot = GroundMaterial(0.2, 0.3, 0.7, 10.0);

// Distance from the centre of a flat, round foot with a radius of 4 cells. It lies off the
// centre of the grid, by different amounts along the two axes.
fn foot_distance(p: vec2i) -> f32 {
    return length(vec2f(p) - vec2f(10.3, 12.2));
}

// Presses the foot 0.05 deep for `steps` steps at 120 steps per second.
fn stamp(steps: u32) {
    stamp_jittering(steps, 0.0);
}

// Lifts the foot by `lift` in every other step.
fn stamp_jittering(steps: u32, lift: f32) {
    for (var y = 0; y < 24; y++) {
        for (var x = 0; x < 24; x++) {
            cells[at(0u, vec2i(x, y), 24)] = unpressed(0.0, 0.0, ground_open, 0.0);
        }
    }
    for (var i = 0u; i < steps; i++) {
        for (var y = 0; y < 24; y++) {
            for (var x = 0; x < 24; x++) {
                let p = vec2i(x, y);
                let underside = select(ground_open, -0.05 + lift * f32(i % 2u), foot_distance(p) < 4.0);
                cells[at(1u, p, 24)] = ground_press(slumped(0u, p, 24, 0.025, foot, 1.0 / 120.0), underside, foot);
            }
        }
        spread_all(1u, 24);
    }
}

// The foot covers 51 cells and displaces 51 * 0.05 = 2.55 in total height. Of this, 70% (1.785)
// should form the rim and 0.765 packs down. After 6 steps most of the rim is still loose. After
// 96 steps (0.8 s) nearly all of it should have settled.
@buffer(cells, 5760u, 0u)
@expects(vec4(true))
fn test_ground_footprint_volume() -> vec4<bool> {
    stamp(6u);
    let early = volume(24);
    stamp(96u);
    let late = volume(24);
    return vec4(
        abs(early.y - 1.50551) < 1e-3,
        abs(early.x + early.y + 0.765) < 1e-4,
        late.y < 0.001,
        abs(late.x + 0.765) < 1e-4,
    );
}

// Lifting the foot by 0.002 every other step should pack no more than the 0.765 lost under a
// still foot. Some material must settle beneath it. After an even number of steps the foot is
// up, so some covered cells should have risen.
@buffer(cells, 5760u, 0u)
@expects(vec2(true))
fn test_ground_trembling_foot_keeps_rim() -> vec2<bool> {
    stamp_jittering(120u, 0.002);
    let total = volume(24);
    var risen = 0u;
    for (var y = 0; y < 24; y++) {
        for (var x = 0; x < 24; x++) {
            let p = vec2i(x, y);
            risen += u32(foot_distance(p) < 4.0 && cells[at(0u, p, 24)].height > -0.0499);
        }
    }
    return vec2(abs(total.x + total.y + 0.765) < 1e-3, risen > 0u);
}

// Everything under the foot stays at its depth. The rim matches the reference model on
// several sides, and almost nothing reaches the far corner.
@buffer(cells, 5760u, 0u)
@expects(vec4(true))
fn test_ground_footprint_rim() -> vec4<bool> {
    stamp(72u);
    var flat = true;
    for (var y = 0; y < 24; y++) {
        for (var x = 0; x < 24; x++) {
            let p = vec2i(x, y);
            flat = flat && (foot_distance(p) >= 4.0 || cells[at(0u, p, 24)].height == -0.05);
        }
    }
    return vec4(
        flat,
        abs(cells[at(0u, vec2i(15, 12), 24)].height - 0.0272574) < 1e-4
            && abs(cells[at(0u, vec2i(10, 17), 24)].height - 0.0248195) < 1e-4,
        abs(cells[at(0u, vec2i(14, 15), 24)].height - 0.0338483) < 1e-4,
        cells[at(0u, vec2i(23, 0), 24)].height >= 0.0 && cells[at(0u, vec2i(23, 0), 24)].height < 1e-6,
    );
}

// A ball of radius 0.1 rolls 0.3 across sand in half a second, 0.06 deep, with every pass of the
// documented step. A refill rate of 1 per second visibly fades the start of its track. Compare
// the surface and the pressed height with the reference model at the start, the middle and the
// end of the track, and the surface on the rim.
@buffer(cells, 5760u, 0u)
@expects(vec4(true))
fn test_ground_full_step_with_refill() -> vec4<bool> {
    let sand = GroundMaterial(0.2, 0.3, 0.65, 10.0);
    for (var i = 0u; i < 576u; i++) {
        cells[i] = unpressed(0.0, 0.0, ground_open, 0.0);
    }
    for (var i = 0u; i < 60u; i++) {
        let ball = vec3f(0.15 + 0.005 * f32(i), 0.04, 0.31);
        for (var y = 0; y < 24; y++) {
            for (var x = 0; x < 24; x++) {
                let p = vec2i(x, y);
                let from_centre = (vec2f(p) + 0.5) * 0.025 - ball.xz;
                let inside = 0.01 - dot(from_centre, from_centre);
                let underside = select(ground_open, ball.y - sqrt(max(inside, 0.0)), inside > 0.0);
                let refilled = ground_refill(slumped(0u, p, 24, 0.025, sand, 1.0 / 120.0), 1.0, 1.0 / 120.0);
                cells[at(1u, p, 24)] = ground_press(refilled, underside, sand);
            }
        }
        spread_all(1u, 24);
    }
    let start = cells[at(0u, vec2i(7, 12), 24)];
    let middle = cells[at(0u, vec2i(12, 12), 24)];
    let end = cells[at(0u, vec2i(17, 12), 24)];
    let rim = vec2f(cells[at(0u, vec2i(12, 17), 24)].height, cells[at(0u, vec2i(18, 16), 24)].height);
    return vec4(
        abs(start.height + 0.034113) < 2e-5 && abs(start.pressed + 0.040514) < 2e-5,
        abs(middle.height + 0.044442) < 2e-5 && abs(middle.pressed + 0.048868) < 2e-5,
        abs(end.height + 0.05979) < 2e-5 && abs(end.pressed + 0.059937) < 2e-5,
        all(abs(rim - vec2f(0.012748, 0.021223)) < vec2f(2e-5)),
    );
}

// Let a 4 x 4 block of height 0.8 spread on a 16 x 16 grid with cell width 0.1. All eight
// directions should reach slopes of at most 0.5 within tolerance. The sum of heights must stay
// at 4 * 4 * 0.8 = 12.8.
@buffer(cells, 2560u, 0u)
@expects(vec4(true))
fn test_ground_slump_pile() -> vec4<bool> {
    let ground = GroundMaterial(0.3, 0.0, 0.5, 1000.0);
    for (var y = 0; y < 16; y++) {
        for (var x = 0; x < 16; x++) {
            let inside = x >= 6 && x < 10 && y >= 6 && y < 10;
            cells[at(0u, vec2i(x, y), 16)] = unpressed(select(0.0, 0.8, inside), 0.0, ground_open, 0.0);
        }
    }
    for (var i = 0u; i < 400u; i++) {
        for (var y = 0; y < 16; y++) {
            for (var x = 0; x < 16; x++) {
                let p = vec2i(x, y);
                cells[at(1u - i % 2u, p, 16)] = slumped(i % 2u, p, 16, 0.1, ground, 1.0);
            }
        }
    }
    var highest = 0.0;
    var side = 0.0;
    var corner = 0.0;
    for (var y = 0; y < 15; y++) {
        for (var x = 0; x < 15; x++) {
            let here = cells[at(0u, vec2i(x, y), 16)].height;
            let right = cells[at(0u, vec2i(x + 1, y), 16)].height;
            let up = cells[at(0u, vec2i(x, y + 1), 16)].height;
            let across = cells[at(0u, vec2i(x + 1, y + 1), 16)].height;
            highest = max(highest, here);
            side = max(side, max(abs(right - here), abs(up - here)) / 0.1);
            corner = max(corner, max(abs(across - here), abs(up - right)) / 0.141421356);
        }
    }
    return vec4(
        highest > 0.2 && highest < 0.35,
        side < 0.505,
        corner < 0.505,
        abs(volume(16).x - 12.8) < 1e-3,
    );
}

// With the slope threshold at 0 and sliding at its fastest, raised stripes and a single raised
// cell should fade without becoming lower than their neighbours.
@buffer(cells, 640u, 0u)
@expects(vec2(true))
fn test_ground_slump_never_flips() -> vec2<bool> {
    let ground = GroundMaterial(1.0, 0.0, 0.0, 1e6);
    var stripes_ordered = true;
    var dot_ordered = true;
    for (var pattern = 0; pattern < 2; pattern++) {
        for (var y = 0; y < 8; y++) {
            for (var x = 0; x < 8; x++) {
                let raised = select(x == 4 && y == 4, x % 2 == 0, pattern == 0);
                cells[at(0u, vec2i(x, y), 8)] = unpressed(select(0.0, 0.25, raised), 0.0, ground_open, 0.0);
            }
        }
        for (var i = 0u; i < 6u; i++) {
            for (var y = 0; y < 8; y++) {
                for (var x = 0; x < 8; x++) {
                    let p = vec2i(x, y);
                    cells[at(1u - i % 2u, p, 8)] = slumped(i % 2u, p, 8, 0.1, ground, 1.0);
                }
            }
            let copy = 1u - i % 2u;
            let step = cells[at(copy, vec2i(4, 4), 8)].height - cells[at(copy, vec2i(5, 4), 8)].height;
            if pattern == 0 {
                stripes_ordered = stripes_ordered && step > -1e-6 && step < 0.25;
            } else {
                dot_ordered = dot_ordered && step > 0.0 && step < 0.25;
            }
        }
    }
    return vec2(stripes_ordered, dot_ordered);
}

// Objects appear and vanish at random over uneven ground. Nothing may pass the object or the
// lowest depth, and loose material may not become negative. With no packing the volume stays
// the same, although every step presses out new loose material and moves the surface.
@buffer(cells, 640u, 0u)
@expects(vec4(true))
fn test_ground_random_objects() -> vec4<bool> {
    let ground = GroundMaterial(0.2, 0.0, 0.3, 50.0);
    for (var y = 0; y < 8; y++) {
        for (var x = 0; x < 8; x++) {
            let random = hash_to_unit_vec3f(pcg3d(vec3u(u32(x), u32(y), 99u)));
            cells[at(0u, vec2i(x, y), 8)] = unpressed(0.7 * random.x - 0.2, 0.3 * random.y, ground_open, 9.0 * random.z);
        }
    }
    let before = volume(8);
    var within = true;
    var positive = true;
    var least_pressed = 1e9;
    var least_moved = 1e9;
    for (var i = 0u; i < 60u; i++) {
        let loose_before = volume(8).y;
        var moved = 0.0;
        for (var y = 0; y < 8; y++) {
            for (var x = 0; x < 8; x++) {
                let p = vec2i(x, y);
                let random = hash_to_unit_vec3f(pcg3d(vec3u(u32(x), u32(y), i)));
                let underside = select(ground_open, 0.8 * random.y - 0.3, random.x < 0.4);
                cells[at(1u, p, 8)] = ground_press(slumped(0u, p, 8, 0.1, ground, 0.1), underside, ground);
                moved += abs(cells[at(1u, p, 8)].height - cells[at(0u, p, 8)].height);
            }
        }
        var loose_after = 0.0;
        for (var j = 64u; j < 128u; j++) {
            loose_after += cells[j].loose;
        }
        least_pressed = min(least_pressed, loose_after - loose_before);
        least_moved = min(least_moved, moved);
        spread_all(1u, 8);
        for (var j = 0u; j < 64u; j++) {
            within = within && cells[j].height >= -0.2 && cells[j].height <= cells[j].ceiling;
            positive = positive && cells[j].loose >= 0.0;
        }
    }
    let after = volume(8);
    return vec4(
        within,
        positive,
        abs(after.x + after.y - before.x - before.y) < 1e-3,
        least_pressed > 0.1 && least_moved > 0.5,
    );
}

// Touch alternate cells in a checkerboard without pressing them down. Then press the whole grid
// with a flat object. Loose material must build up and leave no pattern. In the first pass after
// release, 15% of the 0.05 pressed out settles in every cell, so 0.0425 stays loose.
@buffer(cells, 640u, 0u)
@expects(vec2(true))
fn test_ground_flicker_leaves_no_pattern() -> vec2<bool> {
    let ground = GroundMaterial(0.2, 0.0, 0.0, 50.0);
    var most_loose = 0.0;
    for (var j = 0u; j < 64u; j++) {
        cells[j] = unpressed(0.0, 0.0, ground_open, 0.0);
    }
    for (var i = 0u; i < 12u; i++) {
        for (var y = 0; y < 8; y++) {
            for (var x = 0; x < 8; x++) {
                let p = vec2i(x, y);
                var underside = select(ground_open, 0.0, (x + y) % 2 == 0);
                if i > 0u {
                    underside = select(ground_open, -0.05, i < 11u);
                }
                cells[at(1u, p, 8)] = ground_press(slumped(0u, p, 8, 0.1, ground, 0.01), underside, ground);
            }
        }
        spread_all(1u, 8);
        most_loose = max(most_loose, volume(8).y);
    }
    var roughest = 0.0;
    for (var j = 0u; j < 64u; j++) {
        roughest = max(roughest, max(abs(cells[j].height + 0.0425), abs(cells[j].loose - 0.0425)));
    }
    return vec2(most_loose > 3.0, roughest < 1e-5);
}
