// A standing wave oscillates in place, so we can follow a single cell at a crest.
// Along each axis the two neighbours have the same height, the crest height times
// cos(k * spacing). Here k is the phase change in radians per unit distance along that axis.
//
// Let s^2 = sin^2(kx * spacing / 2) + sin^2(kz * spacing / 2).
// Set a = 4 * (speed * dt / spacing)^2 * s^2. Without damping, eliminating velocity gives
// height(n + 1) - (2 - a) * height(n) + height(n - 1) = 0.
// Starting at height 1 with zero velocity gives cos((n + 1/2) * p) / cos(p / 2), where cos(p) =
// 1 - a / 2.

import gale_physics::effects::ripples::{
    RippleCell,
    RippleMaterial,
    ripple_edge_damping,
    ripple_filled,
    ripple_step,
    ripple_wave_speed
};

// Two copies of a grid, 24 x 24 or 128 x 1 cells. Each step reads one and writes the other.
@group(1) @binding(0) var<storage, read_write> cells: array<RippleCell>;

// Waves travel 4 * 0.03 / 0.24 = 0.5 cells per step. No product or ratio of two of these
// constants equals the third, so mixing up units changes the result.
const spacing = 0.24;
const dt = 0.03;
const speed = 4.0;

// Steps one cell of a standing wave. `factors` are the neighbours' heights relative to the
// cell's own height.
fn standing(factors: vec2f, material: RippleMaterial, steps: u32) -> RippleCell {
    var cell = RippleCell(1.0, 0.0, 0.0);
    for (var i = 0u; i < steps; i++) {
        cell = ripple_step(cell, vec2f(factors.x * cell.height), vec2f(factors.y * cell.height), 0.0, spacing, material, dt);
    }
    return cell;
}

// With a phase change of 90 degrees per cell on both axes, all neighbours have height 0.
// Then s^2 = 1, a = 1 and p = 60 degrees. The heights repeat every 6 steps,
// starting with 1, 0, -1, -1, 0, 1 and returning to 1.
@expects(vec4(true))
fn test_ripple_step_repeats_every_six_steps() -> vec4<bool> {
    let still = RippleMaterial(speed, 0.0);
    return vec4(
        abs(standing(vec2f(0.0), still, 1u).height) < 1e-5,
        abs(standing(vec2f(0.0), still, 2u).height + 1.0) < 1e-5,
        abs(standing(vec2f(0.0), still, 4u).height) < 1e-5,
        abs(standing(vec2f(0.0), still, 600u).height - 1.0) < 1e-3,
    );
}

// A wave along one axis with 6 cells per wavelength has a factor of 1/2, s^2 = 1/4 and
// a = 1/4. A slanted wave with factors 1/2 and 0 has a = 3/4. Swapping the axes must not
// change the result.
@expects(vec3(true))
fn test_ripple_step_wavelength_and_direction() -> vec3<bool> {
    let still = RippleMaterial(speed, 0.0);
    return vec3(
        abs(standing(vec2f(0.5, 1.0), still, 8u).height + 0.41813660) < 1e-5,
        abs(standing(vec2f(1.0, 0.5), still, 8u).height + 0.41813660) < 1e-5,
        abs(standing(vec2f(0.5, 0.0), still, 7u).height - 1.00640869) < 1e-5,
    );
}

// Without damping or objects, velocity equals the change in height per second. A fall from 1 to
// 0 in 0.03 s gives -1 / 0.03.
@expects(true)
fn test_ripple_step_velocity() -> bool {
    return abs(standing(vec2f(0.0), RippleMaterial(speed, 0.0), 1u).velocity + 33.3333333) < 1e-4;
}

// Damping of ln(2) / 0.03 per second halves the undamped result for both height and velocity
// at each step without changing the period. After 6 steps the undamped height returns to 1,
// so the damped height is (1/2)^6 = 1/64.
@expects(vec2(true))
fn test_ripple_step_damping() -> vec2<bool> {
    let material = RippleMaterial(speed, 23.1049060);
    return vec2(
        abs(standing(vec2f(0.0), material, 6u).height - 0.015625) < 1e-6,
        abs(standing(vec2f(0.0), material, 1u).velocity + 16.6666667) < 1e-4,
    );
}

// The shortest wave has factors of -1, so s^2 = 2. Limited to 0.7 of a cell per step,
// a = 8 * 0.49 = 3.92. The first step gives 1 - 3.92 = -2.92. The largest possible height
// is 1 / cos(p / 2) = 7.0711. Without the limit, this speed would multiply the height by
// about 8 * 125^2 = 125000 in each step.
@expects(vec3(true))
fn test_ripple_step_too_fast_stays_bounded() -> vec3<bool> {
    let fast = RippleMaterial(1000.0, 0.0);
    var cell = RippleCell(1.0, 0.0, 0.0);
    var highest = 0.0;
    for (var i = 0u; i < 1000u; i++) {
        cell = ripple_step(cell, vec2f(-cell.height), vec2f(-cell.height), 0.0, spacing, fast, dt);
        highest = max(highest, abs(cell.height));
    }
    return vec3(
        abs(standing(vec2f(-1.0), fast, 1u).height + 2.92) < 1e-4,
        highest > 6.0,
        highest < 7.2,
    );
}

// The speed limit is 0.7 cells * 0.5 units per cell / 0.2 s = 1.75 units per second.
@expects(vec2(true))
fn test_ripple_wave_speed() -> vec2<bool> {
    return vec2(ripple_wave_speed(1.25, 0.5, 0.2) == 1.25, abs(ripple_wave_speed(9.0, 0.5, 0.2) - 1.75) < 1e-6);
}

// Even with cells only 2^-60 wide, half a cell per step and neighbours at height 0 give a = 1.
// The height falls from 256 to 0 in one step, giving a velocity of -256 / 0.5 = -512.
@expects(true)
fn test_ripple_step_tiny_cells() -> bool {
    let tiny = 8.67361738e-19;
    let cell = ripple_step(RippleCell(256.0, 0.0, 0.0), vec2f(0.0), vec2f(0.0), 0.0, tiny, RippleMaterial(tiny, 0.0), 0.5);
    return abs(cell.height) < 1e-3 && abs(cell.velocity + 512.0) < 1e-3;
}

// Check that intermediate calculations avoid overflow and underflow. Far above the speed limit,
// a = 4 * 0.7^2 * 1 = 1.96 takes height 1 to -0.96. For a slow wave in a very short step, a
// neighbour at 2^60 adds dt * (speed / spacing)^2 * 2^60 to the velocity, or 2^(-60 - 30 + 60)
// = 2^-30.
@expects(vec2(true))
fn test_ripple_step_extreme_units() -> vec2<bool> {
    let huge = 1.15292150e18;
    let tiny = 8.67361738e-19;
    let fast = ripple_step(RippleCell(1.0, 0.0, 0.0), vec2f(0.0), vec2f(0.0), 0.0, tiny, RippleMaterial(huge, 0.0), huge);
    let slow = ripple_step(RippleCell(0.0, 0.0, 0.0), vec2f(huge, 0.0), vec2f(0.0), 0.0, 1.0, RippleMaterial(3.05175781e-5, 0.0), tiny);
    return vec2(abs(fast.height + 0.96) < 1e-5, abs(slow.velocity / 9.31322575e-10 - 1.0) < 1e-5);
}

// With all heights equal, only the change in filled length matters. The surface rises by 0.3
// when the object enters, stays level while it rests and falls by 0.3 when it leaves.
@expects(vec4(true))
fn test_ripple_step_filled_change() -> vec4<bool> {
    let still = RippleMaterial(speed, 0.0);
    let entered = ripple_step(RippleCell(0.0, 0.0, 0.1), vec2f(0.0), vec2f(0.0), 0.4, spacing, still, dt);
    let stayed = ripple_step(entered, vec2f(entered.height), vec2f(entered.height), 0.4, spacing, still, dt);
    let left = ripple_step(stayed, vec2f(stayed.height), vec2f(stayed.height), 0.1, spacing, still, dt);
    return vec4(
        abs(entered.height - 0.3) < 1e-6,
        entered.filled == 0.4,
        abs(stayed.height - 0.3) < 1e-6 && abs(stayed.velocity) < 1e-6,
        abs(left.height) < 1e-6,
    );
}

// With a softness of 0.5, the filled share runs from 1 at 0.25 inside to 0 at 0.25
// outside. At 0.125 inside it is 3/4.
@expects(vec4f(0.0, 0.1, 0.15, 0.2))
fn test_ripple_filled() -> vec4f {
    return vec4f(
        ripple_filled(0.3, 0.2, 0.5),
        ripple_filled(0.0, 0.2, 0.5),
        ripple_filled(-0.125, 0.2, 0.5),
        ripple_filled(-9.0, 0.2, 0.5),
    );
}

// A slab 3 units thick crosses cells of width 1. At every position the filled lengths should
// sum to the slab thickness times the depth of one part, 3 * 0.2. A changing sum would shake
// the water.
@expects(true)
fn test_ripple_filled_total_is_steady() -> bool {
    var steady = true;
    for (var i = 0u; i < 16u; i++) {
        let centre = 5.0 + f32(i) / 16.0;
        var total = 0.0;
        for (var x = 0u; x < 12u; x++) {
            total += ripple_filled(abs(f32(x) - centre) - 1.5, 0.2, 1.0);
        }
        steady = steady && abs(total - 0.6) < 1e-6;
    }
    return steady;
}

// At the edge the damping is 7 * 2 / 4 = 3.5. Halfway into the band a quarter is left.
@expects(vec4f(3.5, 0.875, 0.0, 0.0))
fn test_ripple_edge_damping() -> vec4f {
    return vec4f(
        ripple_edge_damping(0.0, 4.0, 2.0),
        ripple_edge_damping(2.0, 4.0, 2.0),
        ripple_edge_damping(4.0, 4.0, 2.0),
        ripple_edge_damping(50.0, 4.0, 2.0),
    );
}

// Index of a cell in copy 0 or 1. Coordinates past the edge give the edge cell, which makes
// the edge a wall.
fn at(copy: u32, p: vec2i, size: vec2i) -> u32 {
    let inside = clamp(p, vec2i(0), size - 1);
    return u32(i32(copy) * size.x * size.y + inside.y * size.x + inside.x);
}

fn step_at(copy: u32, p: vec2i, size: vec2i, filled: f32, material: RippleMaterial) {
    cells[at(1u - copy, p, size)] = ripple_step(
        cells[at(copy, p, size)],
        vec2f(cells[at(copy, p - vec2i(1, 0), size)].height, cells[at(copy, p + vec2i(1, 0), size)].height),
        vec2f(cells[at(copy, p - vec2i(0, 1), size)].height, cells[at(copy, p + vec2i(0, 1), size)].height),
        filled,
        spacing,
        material,
        dt,
    );
}

const pond = vec2i(24, 24);

// Filled length for a disc 0.1 thick with a radius of 2 cells, centred on row 11.5.
fn disc(p: vec2i, x: f32) -> f32 {
    let distance = length(vec2f(p) - vec2f(x, 11.5)) - 2.0;
    return ripple_filled(distance, 0.1, 1.0);
}

fn total_height(copy: u32) -> f32 {
    var total = 0.0;
    for (var i = 0u; i < 576u; i++) {
        total += cells[copy * 576u + i].height;
    }
    return total;
}

// Start the disc in place to avoid a splash. Move it a quarter cell per step from x = 8 to x =
// 11. A separate Python model predicts a rise to 0.031 ahead (cell 14) and a dip to -0.026 at
// the disc's final x coordinate (cell 11). At half a cell per step the main wave should leave
// cell 20 nearly still. The disc displaces a constant volume, so the total height should stay
// near 0.
@buffer(cells, 3456u, 0u)
@expects(vec4(true))
fn test_ripple_wake() -> vec4<bool> {
    for (var y = 0; y < 24; y++) {
        for (var x = 0; x < 24; x++) {
            let p = vec2i(x, y);
            cells[at(0u, p, pond)].filled = disc(p, 8.0);
        }
    }
    for (var i = 0u; i < 12u; i++) {
        for (var y = 0; y < 24; y++) {
            for (var x = 0; x < 24; x++) {
                let p = vec2i(x, y);
                step_at(i % 2u, p, pond, disc(p, 8.25 + 0.25 * f32(i)), RippleMaterial(speed, 0.0));
            }
        }
    }
    return vec4(
        abs(cells[at(0u, vec2i(14, 11), pond)].height - 0.031) < 1e-3,
        abs(cells[at(0u, vec2i(11, 11), pond)].height + 0.026) < 1e-3,
        abs(cells[at(0u, vec2i(20, 11), pond)].height) < 1e-3,
        abs(total_height(0u)) < 5e-3,
    );
}

// The disc's edge fades linearly over one cell, from radius 1.5 to 2.5. Integrating 2 pi r
// weighted by that filled fraction gives pi * (2^2 + 1/12) cells. Entry raises the total height
// by 0.1 times that area, about 1.2828. Grid sampling should agree within 1%. The walls keep
// the water in as waves spread. After the disc leaves, the total returns to 0 even while the
// surface moves.
@buffer(cells, 3456u, 0u)
@expects(vec3(true))
fn test_ripple_enter_and_leave() -> vec3<bool> {
    var entered = 0.0;
    for (var i = 0u; i < 30u; i++) {
        for (var y = 0; y < 24; y++) {
            for (var x = 0; x < 24; x++) {
                let p = vec2i(x, y);
                step_at(i % 2u, p, pond, select(0.0, disc(p, 11.5), i < 20u), RippleMaterial(speed, 0.0));
            }
        }
        if i == 19u {
            entered = total_height(0u);
        }
    }
    var highest = 0.0;
    for (var i = 0u; i < 576u; i++) {
        highest = max(highest, abs(cells[i].height));
    }
    return vec3(
        abs(entered - 1.2828) < 0.013,
        abs(total_height(0u)) < 1e-4,
        highest > 0.01,
    );
}

const channel = vec2i(128, 1);

// How a wave with 12 cells per wavelength (30 degrees per cell) moves in one step.
struct Packet {
    // Requested wave speed in length units per second.
    speed: f32,
    // Phase change per step in radians, given by sin(turn / 2) = travel * sin(15 degrees).
    turn: f32,
    // The packet's centre advances travel * cos(15 degrees) / cos(turn / 2) cells per step.
    advance: f32,
}

// Half a cell per step, and a requested speed of 5 cells per step that is limited to 0.7.
const normal_packet = Packet(speed, 0.25955, 0.4870);
const limited_packet = Packet(40.0, 0.36437, 0.6875);

// Send a group of waves from cell 40 down the channel. After about 55 cells of travel,
// measure the largest absolute height in cells 80 through 103. After about 146 cells of
// travel, measure again in cells 0 through 103. Reflection at the boundary at 128 puts
// the centre near cell 70, well before it reaches the starting wall.
fn send_packet(packet: Packet, band: f32) -> vec2f {
    for (var x = 0; x < 128; x++) {
        let now = packet_height(packet, f32(x) + 0.5, 0.0);
        let before = packet_height(packet, f32(x) + 0.5, 1.0);
        cells[x] = RippleCell(now, (now - before) / dt, 0.0);
    }
    let halfway = 2u * u32(27.5 / packet.advance);
    let returning = 2u * u32(73.0 / packet.advance);
    var passing = 0.0;
    for (var i = 0u; i < returning; i++) {
        if i == halfway {
            passing = highest(80u, 104u);
        }
        for (var x = 0; x < 128; x++) {
            var damping = 0.0;
            if band > 0.0 {
                let wave_speed = ripple_wave_speed(packet.speed, spacing, dt);
                damping = ripple_edge_damping((128.0 - f32(x) - 0.5) * spacing, band * spacing, wave_speed);
            }
            step_at(i % 2u, vec2i(x, 0), channel, 0.0, RippleMaterial(packet.speed, damping));
        }
    }
    return vec2f(passing, highest(0u, 104u));
}

fn packet_height(packet: Packet, x: f32, steps_ago: f32) -> f32 {
    let offset = (x + packet.advance * steps_ago - 40.0) / 14.0;
    return exp(-offset * offset) * cos(0.52359878 * (x - 40.0) + packet.turn * steps_ago);
}

fn highest(first: u32, end: u32) -> f32 {
    var height = 0.0;
    for (var i = first; i < end; i++) {
        height = max(height, abs(cells[i].height));
    }
    return height;
}

// A wall sends the packet back almost unchanged.
@buffer(cells, 768u, 0u)
@expects(vec2(true))
fn test_ripple_wall_reflects() -> vec2<bool> {
    let packet = send_packet(normal_packet, 0.0);
    return vec2(packet.x > 0.95, packet.y > 0.9);
}

// The packet passes near cell 90. A band two wavelengths wide should leave less than 1.2% of
// the original amplitude. One wavelength should leave less than 2.5%.
@buffer(cells, 768u, 0u)
@expects(vec2(true))
fn test_ripple_edge_absorbs() -> vec2<bool> {
    let packet = send_packet(normal_packet, 24.0);
    return vec2(packet.x > 0.95, packet.y < 0.012);
}

@buffer(cells, 768u, 0u)
@expects(vec2(true))
fn test_ripple_narrow_edge_absorbs() -> vec2<bool> {
    let packet = send_packet(normal_packet, 12.0);
    return vec2(packet.x > 0.95, packet.y < 0.025);
}

// When the speed limit slows the waves, the band must match their real speed. Damping meant
// for the requested speed would send back over a tenth of this packet.
@buffer(cells, 768u, 0u)
@expects(vec2(true))
fn test_ripple_edge_absorbs_limited_waves() -> vec2<bool> {
    let packet = send_packet(limited_packet, 12.0);
    return vec2(packet.x > 0.95, packet.y < 0.025);
}
