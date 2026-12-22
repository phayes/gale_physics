import gale_physics::effects::smoke::{smoke_length, smoke_optical_depth, smoke_width};

// 0.3^2 + 4 * 0.02 * 2 = 0.25, and the root is 0.5. Without a start width or any spread, only the
// other part remains.
@expects(vec3(true))
fn test_smoke_width_reference() -> vec3<bool> {
    return vec3(
        abs(smoke_width(0.3, 0.02, 2.0) - 0.5) < 1e-6,
        abs(smoke_width(0.0, 0.01, 9.0) - 0.6) < 1e-6,
        abs(smoke_width(0.2, 0.0, 50.0) - 0.2) < 1e-6,
    );
}

// 0.01 / (pi * 0.5 * 0.1) = 0.0636620 at the centre. Moving by one size along the trail divides that
// by e, and by one size in both directions divides it by e^2.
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

// Returns the smallest and largest optical depth on the centre line of a straight trail, relative to
// `amount / (sqrt(pi) * width * gap)`. That is the depth if the smoke were spread evenly along it.
// Draws each puff out to `extent` times its size.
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

// Puffs must merge into an even trail whether they lie far apart or close together. The even depth
// also shows that stretching the trail neither adds nor removes smoke. Puffs cut off at twice their
// size are least even with a width of 0.268 gaps, where they stray by 3.53%.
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
