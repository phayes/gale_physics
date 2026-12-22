import gale_physics::effects::smoke::{smoke_length, smoke_optical_depth, smoke_width};

// The squared width is 0.3^2 + 4 * 0.02 * 2 = 0.25, so the width is 0.5 m.
// Starting at zero gives sqrt(4 * 0.01 * 9) = 0.6 m. With no spread the width stays at 0.2 m.
@expects(vec3(true))
fn test_smoke_width_reference() -> vec3<bool> {
    return vec3(
        abs(smoke_width(0.3, 0.02, 2.0) - 0.5) < 1e-6,
        abs(smoke_width(0.0, 0.01, 9.0) - 0.6) < 1e-6,
        abs(smoke_width(0.2, 0.0, 50.0) - 0.2) < 1e-6,
    );
}

// The centre has optical depth 0.01 / (pi * 0.5 * 0.1) = 0.0636620. Moving 0.5 m along the
// trail divides that by e. Moving another 0.1 m across gives the centre value divided by e^2.
@expects(vec3(true))
fn test_smoke_optical_depth_reference() -> vec3<bool> {
    const size = vec2f(0.5, 0.1);
    return vec3(
        abs(smoke_optical_depth(0.01, size, vec2f(0.0)) - 0.0636620) < 1e-6,
        abs(smoke_optical_depth(0.01, size, vec2f(-0.5, 0.0)) - 0.0234199) < 1e-6,
        abs(smoke_optical_depth(0.01, size, vec2f(0.5, 0.1)) - 0.0086157) < 1e-6,
    );
}

// At the limits of the arguments: sqrt(1e8 + 4e8) = 22360.68, sqrt(1 + 0.49) * 50000 = 61032.78 and
// 1 / (pi * 1e10) = 3.183099e-11. Far outside a tiny puff nothing is left.
@expects(vec4(true))
fn test_smoke_limits() -> vec4<bool> {
    return vec4(
        abs(smoke_width(1e4, 1e4, 1e4) / 22360.68 - 1.0) < 1e-5,
        abs(smoke_length(5e4, 5e4) / 61032.78 - 1.0) < 1e-5,
        abs(smoke_optical_depth(1.0, vec2f(1e5), vec2f(0.0)) / 3.183099e-11 - 1.0) < 1e-5,
        smoke_optical_depth(1.0, vec2f(1e-4), vec2f(1e5, -1e5)) == 0.0,
    );
}

// Draw each puff out to `extent` times its size. Find the lowest and highest optical depths
// along the centre of a straight trail. Divide both by the depth for evenly spread smoke,
// `amount / (sqrt(pi) * width * gap)`.
fn evenness(width: f32, gap: f32, extent: f32) -> vec2f {
    let size = vec2f(smoke_length(width, gap), width);
    var range = vec2f(1e9, 0.0);
    for (var i = 0u; i < 32u; i++) {
        let place = gap * f32(i) / 32.0;
        var depth = 0.0;
        for (var puff = -40; puff <= 40; puff++) {
            let offset = place - f32(puff) * gap;
            if abs(offset) <= extent * size.x {
                depth += smoke_optical_depth(0.02, size, vec2f(offset, 0.0));
            }
        }
        range = vec2f(min(range.x, depth), max(range.y, depth));
    }
    return range * (1.7724539 * width * gap) / 0.02;
}

// Compare widely spaced and closely spaced puffs with a uniform trail of the same amount
// of smoke per metre. Cutting off each puff at twice its size gives the largest deviation
// (3.53%) when the width is 0.268 times the gap.
@expects(vec4(true))
fn test_smoke_puffs_merge() -> vec4<bool> {
    let far = evenness(0.05, 0.5, 100.0);
    let cut = evenness(0.134, 0.5, 2.0);
    let close = evenness(0.2, 0.05, 100.0);
    return vec4(
        all(abs(far - 1.0) < vec2f(0.02)),
        all(abs(cut - 1.0) < vec2f(0.04)),
        all(abs(close - 1.0) < vec2f(1e-3)),
        abs(smoke_length(0.2, 0.0) - 0.2) < 1e-6,
    );
}
