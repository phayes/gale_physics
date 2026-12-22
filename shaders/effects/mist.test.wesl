import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::effects::mist::{Mist, MistCell, mist_density, mist_flow, mist_push, mist_step};

const count = 48u;

// Moves mist along a closed ring of cells that are 0.5 wide.
fn drift_ring(start: array<MistCell, count>, wind: f32, steps: u32, dt: f32) -> array<MistCell, count> {
    var cells = start;
    for (var i = 0u; i < steps; i++) {
        let old = cells;
        for (var j = 0u; j < count; j++) {
            let before = old[(j + count - 1u) % count];
            let after = old[(j + 1u) % count];
            let gain = mist_flow(before, old[j], vec2f(wind, 7.0), vec2f(1.0, 0.0), 0.5, dt)
                - mist_flow(old[j], after, vec2f(wind, 7.0), vec2f(1.0, 0.0), 0.5, dt);
            cells[j] = mist_step(old[j], gain, 1e9, 1e9, dt);
        }
    }
    return cells;
}

// Returns the total excess and its mean position, counted in cells.
fn measure(cells: array<MistCell, count>) -> vec2f {
    var total = 0.0;
    var place = 0.0;
    for (var j = 0u; j < count; j++) {
        total += cells[j].excess;
        place += f32(j) * cells[j].excess;
    }
    return vec2f(total, place / total);
}

// A pile of 3 at cell 10 and wind of 2 for 4 seconds: it must move by 8, which is 16 cells, and keep
// its total. Wind the other way must mirror that. Wind along z must not matter.
@expects(vec4(true))
fn test_mist_drifts_with_wind() -> vec4<bool> {
    var start: array<MistCell, count>;
    start[10].excess = 2.0;
    start[11].excess = 1.0;
    let forward = measure(drift_ring(start, 2.0, 80u, 0.05));
    start[10].excess = 0.0;
    start[11].excess = 0.0;
    start[36].excess = 1.0;
    start[37].excess = 2.0;
    let backward = measure(drift_ring(start, -2.0, 80u, 0.05));
    return vec4(
        abs(forward.x - 3.0) < 1e-3,
        abs(forward.y - 26.3333) < 0.1,
        abs(backward.x - 3.0) < 1e-3,
        abs(backward.y - 20.6667) < 0.1,
    );
}

// Pushes away from the middle of the ring, faster than the grid can follow, must neither lose mist nor
// take more than there is. In 30 steps, the middle keeps 0.75^30 = 0.0002 of its mist. The far side
// gains a quarter of a full cell in each step, 7.5 in all.
@expects(vec3(true))
fn test_mist_flow_is_limited() -> vec3<bool> {
    var start: array<MistCell, count>;
    for (var j = 0u; j < count; j++) {
        start[j].push.x = select(-90.0, 90.0, j >= 24u);
    }
    let end = drift_ring(start, 0.0, 30u, 0.1);
    var lowest = 9.0;
    var highest = 0.0;
    for (var j = 0u; j < count; j++) {
        lowest = min(lowest, end[j].excess);
        highest = max(highest, end[j].excess);
    }
    return vec3(abs(measure(end).x) < 1e-3, abs(lowest + 0.99982) < 1e-5, abs(highest - 7.5) < 1e-3);
}

// The flow is a tenth of a cell (0.5 * 0.1 / 0.5) of the mist where the air comes from: 0.1 * 1.4,
// or -0.1 * 0.7 the other way. The mean push of both cells adds to the wind.
@expects(vec3(true))
fn test_mist_flow_reference() -> vec3<bool> {
    let a = MistCell(vec2f(0.0), 0.4);
    let b = MistCell(vec2f(0.0), -0.3);
    let pushed = MistCell(vec2f(0.6, 9.0), 0.4);
    const along = vec2f(1.0, 0.0);
    return vec3(
        abs(mist_flow(a, b, vec2f(0.5, 0.0), along, 0.5, 0.1) - 0.14) < 1e-6,
        abs(mist_flow(a, b, vec2f(-0.5, 0.0), along, 0.5, 0.1) + 0.07) < 1e-6,
        abs(mist_flow(pushed, b, vec2f(0.2, 0.0), along, 0.5, 0.1) - 0.14) < 1e-6,
    );
}

// After one refill time, 1/e of a gap remains. In that time, two calm times pass and leave 1/e^2 of
// the push.
@expects(vec2(true))
fn test_mist_step_levels_out() -> vec2<bool> {
    let cell = mist_step(MistCell(vec2f(2.0, -1.0), -0.9), 0.1, 4.0, 2.0, 4.0);
    return vec2(
        abs(cell.excess + 0.2943036) < 1e-6,
        all(abs(cell.push - vec2f(0.2706706, -0.1353353)) < vec2f(1e-6)),
    );
}

// Halfway through its reach, an object that approaches at 3 gives still mist half that speed. Mist
// that already moves away faster is left alone, and so is mist behind the object or out of reach.
@expects(vec4(true))
fn test_mist_push_reference() -> vec4<bool> {
    let still = MistCell(vec2f(0.0), 0.2);
    let fast = MistCell(vec2f(5.0, 0.0), 0.2);
    let ahead = SurfaceSample_3d(0.2, vec3f(1.0, 0.0, 0.0), vec3f(3.0, 8.0, 4.0));
    let behind = SurfaceSample_3d(0.2, vec3f(-1.0, 0.0, 0.0), vec3f(3.0, 0.0, 0.0));
    let pushed = mist_push(still, ahead, 0.4);
    return vec4(
        all(abs(pushed.push - vec2f(1.5, 0.0)) < vec2f(1e-6)) && pushed.excess == 0.2,
        all(mist_push(fast, ahead, 0.4).push == fast.push),
        all(mist_push(still, behind, 0.4).push == vec2f(0.0)),
        all(mist_push(still, ahead, 0.15).push == vec2f(0.0)),
    );
}

// An object 2 cells wide crosses cells 12 to 24 at a speed of 3. It must leave a gap where it was
// and a pile ahead. Once it has gone, the gap must close.
@expects(vec4(true))
fn test_mist_parts_and_closes() -> vec4<bool> {
    var cells: array<MistCell, count>;
    var gap = 0.0;
    var pile = 0.0;
    var later = 0.0;
    for (var i = 0u; i < 600u; i++) {
        let old = cells;
        let object = 6.0 + 3.0 * f32(i) * 0.02;
        for (var j = 0u; j < count; j++) {
            let before = old[(j + count - 1u) % count];
            let after = old[(j + 1u) % count];
            let gain = mist_flow(before, old[j], vec2f(0.0), vec2f(1.0, 0.0), 0.5, 0.02)
                - mist_flow(old[j], after, vec2f(0.0), vec2f(1.0, 0.0), 0.5, 0.02);
            cells[j] = mist_step(old[j], gain, 2.0, 0.3, 0.02);
            if i < 100u {
                let away = (f32(j) + 0.5) * 0.5 - object;
                let surface = SurfaceSample_3d(abs(away) - 0.5, vec3f(sign(away), 0.0, 0.0), vec3f(3.0, 0.0, 0.0));
                cells[j] = mist_push(cells[j], surface, 0.6);
            }
        }
        if i == 99u {
            gap = cells[20].excess;
            pile = cells[25].excess;
        }
    }
    for (var j = 0u; j < count; j++) {
        later = max(later, abs(cells[j].excess));
    }
    return vec4((gap < -0.3), (pile > 0.5), (later < 0.05), (later > 0.0));
}

// Without patches the density is exp(-(y / (height * (1 + excess)))^2): 1 on and under the ground,
// 1/e at the layer's height, exp(-4) at twice that, and 1/e at twice the height in a pile of double
// the amount. Nothing is left where all the mist is gone.
@expects(vec4(true))
fn test_mist_density_layer() -> vec4<bool> {
    let mist = Mist(0.5, 0.0, 3u, vec3f(32.0), vec3i(8));
    const point = vec3f(1.0, 2.0, 3.0);
    return vec4(
        mist_density(point, 0.0, 0.0, mist, vec3f(0.0)) == 1.0 && mist_density(point, -1.0, 0.0, mist, vec3f(0.0)) == 1.0,
        abs(mist_density(point, 0.5, 0.0, mist, vec3f(0.0)) - 0.3678794) < 1e-6
            && abs(mist_density(point, 1.0, 0.0, mist, vec3f(0.0)) - 0.0183156) < 1e-6,
        abs(mist_density(point, 1.0, 1.0, mist, vec3f(0.0)) - 0.3678794) < 1e-6,
        mist_density(point, 0.0, -1.0, mist, vec3f(0.0)) == 0.0,
    );
}

// Patches must move with the drift, leave clear air between thick mist, average to about 1 and
// repeat after a period.
@expects(vec4(true))
fn test_mist_density_patches() -> vec4<bool> {
    let mist = Mist(0.5, 1.0, 3u, vec3f(32.0, 16.0, 32.0), vec3i(8, 8, 8));
    var mean = 0.0;
    var clearest = 9.0;
    var thickest = 0.0;
    var moved = 0.0;
    var repeated = 0.0;
    for (var i = 0u; i < 1024u; i++) {
        let point = vec3f(f32(i % 32u) + 0.3, 0.4, f32(i / 32u) + 0.6);
        let density = mist_density(point, 0.0, 0.0, mist, vec3f(0.0));
        mean += density / 1024.0;
        clearest = min(clearest, density);
        thickest = max(thickest, density);
        moved = max(moved, abs(mist_density(point + vec3f(3.0, 0.0, -5.0), 0.0, 0.0, mist, vec3f(3.0, 0.0, -5.0)) - density));
        repeated = max(repeated, abs(mist_density(point, 0.0, 0.0, mist, vec3f(32.0, 0.0, 0.0)) - density));
    }
    return vec4(abs(mean - 1.0) < 0.2, (clearest < 0.1) && (thickest > 1.7), (moved < 1e-3), (repeated < 1e-3));
}
