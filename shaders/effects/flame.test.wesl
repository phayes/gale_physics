// Sample many moments to check the average shape and motion of a flickering flame.
// Check lean, flicker and parting against independently calculated values.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::effects::flame::{
    Flame,
    FlameState,
    flame_bounds,
    flame_light,
    flame_part,
    flame_push,
    flame_sample,
    flame_step
};
import nibe_gpu::animation::spring::SpringState_vec2f;

// Gas crosses this flame in 0.36 seconds.
const campfire = Flame(0.3, 0.9, 2.5, 2000.0, 7u);

// Returns a flame that holds a steady lean, at one of many moments spread over its pattern.
fn moment(lean: vec2f, i: u32) -> FlameState {
    return FlameState(SpringState_vec2f(lean, vec2f(0.0)), fract(f32(i) * 0.61803399) * 100.0, fract(f32(i) * 0.41421356));
}

// Runs a steady wind for a whole number of steps of 1/40 second.
fn blown(start: FlameState, wind: vec3f, steps: u32) -> FlameState {
    var state = start;
    for (var i = 0u; i < steps; i++) {
        state = flame_step(state, campfire, wind, 0.025);
    }
    return state;
}

// Wind of (1.5, -2) m/s holds a lean of (1.5, -2) / 2.5 = (0.6, -0.8). The closed form of a spring
// with frequency 2.6 * 2.5 / 0.9 and damping ratio 0.45 reaches (0.47702982, -0.63603976) after a
// quarter of a second. The vertical speed must not matter.
@expects(vec2(true))
fn test_flame_step_leans_with_wind() -> vec2<bool> {
    const wind = vec3f(1.5, 9.0, -2.0);
    let calm = moment(vec2f(0.0), 3u);
    return vec2(
        all(abs(blown(calm, wind, 10u).lean.position - vec2f(0.47702982, -0.63603976)) < vec2f(1e-4)),
        all(abs(blown(calm, wind, 200u).lean.position - vec2f(0.6, -0.8)) < vec2f(1e-4)),
    );
}

// After a gust, the flame swings back past upright, then settles there.
@expects(vec3(true))
fn test_flame_step_recovers_from_gust() -> vec3<bool> {
    let gust = blown(moment(vec2f(0.0), 0u), vec3f(3.0, 0.0, 0.0), 12u);
    var state = gust;
    var lowest = 0.0;
    for (var i = 0u; i < 200u; i++) {
        state = flame_step(state, campfire, vec3f(0.0), 0.025);
        lowest = min(lowest, state.lean.position.x);
    }
    return vec3(gust.lean.position.x > 1.0, lowest < -0.05, length(state.lean.position) < 1e-4);
}

// The steady lean is capped at 2. In the wind direction (-3, 4) / 5, that gives (-1.2, 1.6).
@expects(true)
fn test_flame_step_limits_lean() -> bool {
    let state = blown(moment(vec2f(0.0), 0u), vec3f(-300.0, 0.0, 400.0), 200u);
    return all(abs(state.lean.position - vec2f(-1.2, 1.6)) < vec2f(1e-3));
}

// Return the number of complete flickers in 10.2 seconds and the final time in crossings.
fn flickers(flame: Flame) -> vec2f {
    var state = FlameState(SpringState_vec2f(vec2f(0.0), vec2f(0.0)), 0.0, 0.0);
    var count = 0.0;
    for (var i = 0u; i < 612u; i++) {
        let next = flame_step(state, flame, vec3f(0.0), 1.0 / 60.0);
        count += f32(next.phase < state.phase);
        state = next;
    }
    return vec2f(count, state.time);
}

// In 10.2 seconds the 0.6 m fire flickers 10.2 * 1.5 / sqrt(0.6) = 19.75 times.
// A fire 1 m across gives 15.3 flickers and a candle 1 cm across gives 153.
// Gas crosses the campfire 10.2 / 0.36 = 28.3333 times.
@expects(vec4(true))
fn test_flame_step_flickers() -> vec4<bool> {
    let fire = flickers(campfire);
    return vec4(
        fire.x == 19.0,
        abs(fire.y - 28.3333) < 1e-3,
        flickers(Flame(0.5, 0.9, 2.5, 2000.0, 7u)).x == 15.0,
        abs(flickers(Flame(0.005, 0.04, 0.52, 1900.0, 7u)).x - 153.0) <= 1.0,
    );
}

// Neither the pattern nor the flicker may jump when it starts over. Each of these short steps
// carries one of them past its end while the other is halfway.
@expects(vec4(true))
fn test_flame_step_wraps_smoothly() -> vec4<bool> {
    let upright = SpringState_vec2f(vec2f(0.0), vec2f(0.0));
    let starts = array(FlameState(upright, 99.9995, 0.5), FlameState(upright, 50.0, 0.9998));
    var ends = starts;
    var jump = 0.0;
    var light = 0.0;
    for (var i = 0u; i < 2u; i++) {
        ends[i] = flame_step(starts[i], campfire, vec3f(0.0), 0.00036);
        light = max(light, abs(flame_light(campfire, ends[i]).strength - flame_light(campfire, starts[i]).strength));
        for (var j = 0u; j < 256u; j++) {
            let point = vec3f(0.08 * f32(j % 8u) - 0.28, 0.1 + 0.1 * f32(j / 64u), 0.08 * f32(j / 8u % 8u) - 0.28);
            let change = flame_sample(point, campfire, ends[i]).density - flame_sample(point, campfire, starts[i]).density;
            jump = max(jump, abs(change));
        }
    }
    return vec4((ends[0].time < 0.01), (ends[1].phase < 0.01), (jump < 0.05), (light < 0.01));
}

// If rounding puts this point above the top of the box, its density must be zero.
@expects(true)
fn test_flame_bounds_at_top() -> bool {
    let flame = Flame(0.3, 1.29, 3.0, 2000.0, 284u);
    let state = FlameState(SpringState_vec2f(vec2f(1.95, 0.0), vec2f(0.0)), 0.0, 0.33);
    let point = vec3f(2.11207056, 0.9418374896, 0.0);
    return point.y <= flame_bounds(flame, state).high.y || flame_sample(point, flame, state).density == 0.0;
}

// Just before the pattern repeats it must look the same as at the start. Halfway through it must
// look different.
@expects(vec2(true))
fn test_flame_pattern_repeats() -> vec2<bool> {
    let upright = SpringState_vec2f(vec2f(0.0), vec2f(0.0));
    var jump = 0.0;
    var change = 0.0;
    for (var i = 0u; i < 256u; i++) {
        let point = vec3f(0.08 * f32(i % 8u) - 0.28, 0.1 + 0.1 * f32(i / 64u), 0.08 * f32(i / 8u % 8u) - 0.28);
        let start = flame_sample(point, campfire, FlameState(upright, 0.0, 0.0)).density;
        jump = max(jump, abs(flame_sample(point, campfire, FlameState(upright, 99.99999, 0.999999)).density - start));
        change = max(change, abs(flame_sample(point, campfire, FlameState(upright, 50.3, 0.0)).density - start));
    }
    return vec2((jump < 0.01), (change > 0.5));
}

// The gas is thick low down in the middle. There is none below the base, high above the flame or
// far to the side.
@expects(vec4(true))
fn test_flame_sample_shape() -> vec4<bool> {
    var core = 0.0;
    var hottest = 0.0;
    var elsewhere = 0.0;
    var tips = 0.0;
    for (var i = 0u; i < 64u; i++) {
        let state = moment(vec2f(0.0), i);
        let gas = flame_sample(vec3f(0.0, 0.15, 0.0), campfire, state);
        core += gas.density / 64.0;
        hottest = max(hottest, gas.temperature);
        elsewhere += flame_sample(vec3f(0.0, -0.01, 0.0), campfire, state).density;
        elsewhere += flame_sample(vec3f(0.0, 1.45, 0.0), campfire, state).density;
        elsewhere += flame_sample(vec3f(0.95, 0.2, 0.0), campfire, state).density;
        tips += flame_sample(vec3f(0.0, 0.72, 0.0), campfire, state).density / 64.0;
    }
    return vec4(core > 0.9, hottest > 1700.0 && hottest <= 2000.0, elsewhere == 0.0, tips > 0.02 && tips < 0.6);
}

// What a flame looks like on average over 32 moments.
struct Outline {
    // Mean sample position weighted by gas density.
    centre: vec3f,
    // Total density over all samples.
    total: f32,
    // Largest density outside the bounds.
    outside: f32,
}

// Divide the box into 10 by 10 by 10 cells after extending it by 0.3 m on every side.
// Vary the sample position within each cell over time to reduce bias in the estimated centre.
fn outline(lean: vec2f) -> Outline {
    var result = Outline(vec3f(0.0), 0.0, 0.0);
    for (var i = 0u; i < 32u; i++) {
        let state = moment(lean, i);
        let box = flame_bounds(campfire, state);
        let low = box.low - 0.3;
        let size = box.high + 0.3 - low;
        let shift = fract((f32(i) + 0.5) * vec3f(0.81917251, 0.67104361, 0.54970048));
        for (var j = 0u; j < 1000u; j++) {
            let share = (vec3f(f32(j % 10u), f32(j / 10u % 10u), f32(j / 100u)) + shift) / 10.0;
            let point = low + share * size;
            let density = flame_sample(point, campfire, state).density;
            result.centre += density * point;
            result.total += density;
            if any(point < box.low) || any(point > box.high) {
                result.outside = max(result.outside, density);
            }
        }
    }
    result.centre /= result.total;
    return result;
}

// In calm air the gas stays over its base and inside the bounds.
@expects(vec3(true))
fn test_flame_upright() -> vec3<bool> {
    let flame = outline(vec2f(0.0));
    return vec3(
        (length(flame.centre.xz) < 0.04),
        abs(flame.centre.y - 0.3) < 0.15,
        (flame.total > 100.0) && flame.outside == 0.0,
    );
}

// A lean of (-1.2, 1.6) has length 2, so the vertical height scales by 1 / sqrt(1 + 4),
// or about 1 / 2.236. From the base to the nominal height, the sideways shift per unit
// of height grows from 0.75 to 1 times the lean.
@expects(vec4(true))
fn test_flame_gets_lower_in_wind() -> vec4<bool> {
    let calm = outline(vec2f(0.0));
    let windy = outline(vec2f(-1.2, 1.6));
    let slope = windy.centre.xz / windy.centre.y;
    return vec4(
        abs(calm.centre.y / windy.centre.y - 2.236) < 0.4,
        abs(length(slope) - 1.7) < 0.25,
        abs(dot(normalize(slope), vec2f(-0.6, 0.8)) - 1.0) < 0.01,
        windy.outside == 0.0,
    );
}

// A lean of (-1.2, 1.6) keeps the longest tongues, 1.6 * 0.9 = 1.44 m, but lowers them to
// 1.44 / sqrt(5) = 0.6440 m. Their tips lie 0.75 + 0.25 * 1.6 = 1.15 times the lean sideways, at
// (-0.8887, 1.1849). Around that, 2.4 radii leave room for the flame to swing.
@expects(vec2(true))
fn test_flame_bounds_reference() -> vec2<bool> {
    let box = flame_bounds(campfire, moment(vec2f(-1.2, 1.6), 0u));
    return vec2(
        all(abs(box.low - vec3f(-1.6087, 0.0, -0.72)) < vec3f(1e-4)),
        all(abs(box.high - vec3f(0.72, 0.6440, 1.9049)) < vec3f(1e-4)),
    );
}

// Hold the noise pattern fixed and compare the peak and trough of a flicker.
// The light changes from +0.12 to -0.12 around its baseline, a difference of 0.24.
// The rising bulge should also change the gas density.
@expects(vec2(true))
fn test_flame_flicker_shows() -> vec2<bool> {
    var change = 0.0;
    var strength = 0.0;
    for (var i = 0u; i < 128u; i++) {
        var bright = moment(vec2f(0.0), i);
        var dim = bright;
        bright.phase = 0.25;
        dim.phase = 0.75;
        let point = vec3f(0.0, 0.6, 0.0);
        change += abs(flame_sample(point, campfire, bright).density - flame_sample(point, campfire, dim).density) / 128.0;
        strength = max(strength, abs(flame_light(campfire, bright).strength - flame_light(campfire, dim).strength - 0.24));
    }
    return vec2((change > 0.1), (strength < 1e-5));
}

// Tilt the flame along x and measure its swing along z at 0.7 flame heights along the axis.
// Return the root mean square distance of the gas centre from the axis in metres.
fn swing_across(lean: f32) -> f32 {
    let height = 0.7 * 0.9 / sqrt(1.0 + lean * lean);
    var sum = 0.0;
    for (var i = 0u; i < 64u; i++) {
        let state = moment(vec2f(lean, 0.0), i);
        var centre = 0.0;
        var total = 1e-3;
        for (var j = 0u; j < 48u; j++) {
            let side = 0.03 * f32(j) - 0.705;
            let density = flame_sample(vec3f(0.925 * lean * height, height, side), campfire, state).density;
            centre += side * density;
            total += density;
        }
        sum += (centre / total) * (centre / total);
    }
    return sqrt(sum / 64.0);
}

// Wind must make the flame more restless.
@expects(true)
fn test_flame_is_restless_in_wind() -> bool {
    return swing_across(2.0) > 1.25 * swing_across(0.0);
}

// At 10 cm from a wall facing +x with a reach of 30 cm, shift the sample towards the wall
// by 0.8 * 0.3 * (1 - 1/3) = 0.16 m. Density fades over the first 3 cm outside the wall,
// so 1.5 cm gives half density. Inside, density is zero. Beyond the reach nothing changes.
@expects(vec4(true))
fn test_flame_part_reference() -> vec4<bool> {
    let point = vec3f(1.0, 2.0, 3.0);
    let near = flame_part(point, SurfaceSample_3d(0.1, vec3f(1.0, 0.0, 0.0), vec3f(0.0)), 0.3);
    let nearer = flame_part(point, SurfaceSample_3d(0.015, vec3f(1.0, 0.0, 0.0), vec3f(0.0)), 0.3);
    let inside = flame_part(point, SurfaceSample_3d(-0.2, vec3f(0.0), vec3f(0.0)), 0.3);
    let far = flame_part(point, SurfaceSample_3d(0.31, vec3f(1.0, 0.0, 0.0), vec3f(0.0)), 0.3);
    return vec4(
        all(abs(near.point - vec3f(0.84, 2.0, 3.0)) < vec3f(1e-6)) && near.share == 1.0,
        abs(nearer.share - 0.5) < 1e-6,
        all(inside.point == point) && inside.share == 0.0,
        all(far.point == point) && far.share == 1.0,
    );
}

// A post of radius 35 cm covers the flame's base. At 4 cm outside the post, little gas
// should appear unless the flame parts around it.
@expects(vec2(true))
fn test_flame_wraps_around_object() -> vec2<bool> {
    var straight = 0.0;
    var parted = 0.0;
    for (var i = 0u; i < 256u; i++) {
        let angle = 0.7853982 * f32(i % 8u);
        let normal = vec3f(cos(angle), 0.0, sin(angle));
        let point = 0.39 * normal + vec3f(0.0, 0.2, 0.0);
        let place = flame_part(point, SurfaceSample_3d(0.04, normal, vec3f(0.0)), 0.3);
        let state = moment(vec2f(0.0), i);
        straight += flame_sample(point, campfire, state).density / 256.0;
        parted += place.share * flame_sample(place.point, campfire, state).density / 256.0;
    }
    return vec2((straight < 0.05), (parted > 0.4));
}

// A quarter of the way out to the reach, three quarters of the object's speed are left.
@expects(vec3(true))
fn test_flame_push() -> vec3<bool> {
    let velocity = vec3f(2.0, 0.0, 1.0);
    let normal = vec3f(0.0, 0.0, 1.0);
    return vec3(
        all(flame_push(SurfaceSample_3d(0.1, normal, velocity), 0.4) == vec3f(1.5, 0.0, 0.75)),
        all(flame_push(SurfaceSample_3d(-0.1, normal, velocity), 0.4) == velocity),
        all(flame_push(SurfaceSample_3d(0.5, normal, velocity), 0.4) == vec3f(0.0)),
    );
}

// The light flickers around a brightness of 1. A lean of (1, 0) puts the light at
// 0.4 * 0.9 / sqrt(2) = 0.2546 m above the base and 0.85 times that distance along x.
// Allow sway of up to two thirds of the flame radius.
@expects(vec4(true))
fn test_flame_light() -> vec4<bool> {
    var mean = 0.0;
    var darkest = 9.0;
    var brightest = 0.0;
    var centre = vec3f(0.0);
    var sway = 0.0;
    for (var i = 0u; i < 512u; i++) {
        let light = flame_light(campfire, moment(vec2f(1.0, 0.0), i));
        mean += light.strength / 512.0;
        darkest = min(darkest, light.strength);
        brightest = max(brightest, light.strength);
        centre += light.centre / 512.0;
        sway = max(sway, distance(light.centre, vec3f(0.2164, 0.2546, 0.0)));
    }
    return vec4(
        abs(mean - 1.0) < 0.05,
        abs(darkest - 0.625) < 0.225 && abs(brightest - 1.375) < 0.225,
        distance(centre, vec3f(0.2164, 0.2546, 0.0)) < 0.01,
        abs(sway - 0.13) < 0.07,
    );
}

// The light must follow the gas as it swings. Compare the sideways position of the light with the
// centre of the gas at the same height, 0.36 m, over 64 moments. If they moved independently, the
// mean square of their distance would be the sum of both mean squares from the axis.
@expects(vec2(true))
fn test_flame_light_follows_gas() -> vec2<bool> {
    var apart = 0.0;
    var swung = 0.0;
    var independent = 0.0;
    for (var i = 0u; i < 64u; i++) {
        let state = moment(vec2f(0.0), i);
        var centre = vec2f(0.0);
        var total = 0.0;
        for (var j = 0u; j < 256u; j++) {
            let place = (vec2f(f32(j % 16u), f32(j / 16u)) - 7.5) * 0.08;
            let density = flame_sample(vec3f(place.x, 0.36, place.y), campfire, state).density;
            centre += density * place;
            total += density;
        }
        centre /= max(total, 1e-3);
        let light = flame_light(campfire, state).centre.xz;
        apart += dot(light - centre, light - centre);
        swung += dot(centre, centre);
        independent += dot(centre, centre) + dot(light, light);
    }
    return vec2((sqrt(swung / 64.0) > 0.03), (apart < 0.65 * independent));
}
