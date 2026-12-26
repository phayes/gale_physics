import gale_physics::solvers::gas::{
    GasMaterial,
    gas_departure,
    gas_fade,
    gas_lift,
    gas_move_velocity,
    gas_open,
    gas_release,
    gas_swirl,
    gas_velocity,
    gas_wall
};
import nibe_gpu::diff::stencil::{face_divergence_3d, face_gradient_3d};
import nibe_gpu::numerics::poisson::relax_poisson_3d;

@group(1) @binding(0) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var velocity: texture_3d<f32>;
@group(1) @binding(2) var smooth_sampler: sampler;

// At 300 K ambient temperature, use gravity 9.8 and a downward acceleration of 2 at density 1.
// The rates per second are 3 for swirl, 0.5 for thinning and 2 for cooling.
const material = GasMaterial(300.0, 9.8, 2.0, 3.0, 0.5, 2.0);

// Set the velocity at (X, Y, Z) in cells to (Y + Z/2, Z + X/2, X + Y/2).
// The x face is at (i, j + 1/2, k + 1/2). Its speed depends only on y and z, so the
// cell centre gives the same value. The same holds for the other two faces.
// Linear filtering reproduces this flow away from the edges, up to rounding.
// Different sizes along the three axes make a mix-up in texture coordinates visible.
fn stir(@builtin(workgroup_id) id: vec3u) {
    let low = vec3f(id);
    let middle = low + 0.5;
    let air = vec3f(
        middle.y + 0.5 * middle.z,
        middle.z + 0.5 * middle.x,
        middle.x + 0.5 * middle.y,
    );
    textureStore(velocity_out, id, vec4f(air, 0.0));
}

// Substitute (3.25, 4.5, 2.75) into the flow above to get (5.875, 4.375, 5.5).
// This checks blending between faces. `test_velocity_face_offset` below varies
// each component along its own axis to check the half-cell shift.
@texture(velocity_out, rgba16float, 9, 8, 10)
@texture_view(velocity, velocity_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(stir, 9, 8, 10)
@expects(true)
fn test_velocity_between_faces() -> bool {
    let air = gas_velocity(velocity, smooth_sampler, vec3f(3.25, 4.5, 2.75));
    return all(abs(air - vec3f(5.875, 4.375, 5.5)) < vec3f(0.03));
}

// Make the flow (X, Y, Z) in cell coordinates. The three low faces lie at x = i,
// y = j and z = k, so their speeds are exactly the three cell indices.
fn stretch(@builtin(workgroup_id) id: vec3u) {
    textureStore(velocity_out, id, vec4f(vec3f(id), 0.0));
}

// Sampling (X, Y, Z) should return the point itself. Treating faces as cell centres
// would give a value half a cell too small on each axis.
@texture(velocity_out, rgba16float, 9, 8, 10)
@texture_view(velocity, velocity_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(stretch, 9, 8, 10)
@expects(true)
fn test_velocity_face_offset() -> bool {
    let point = vec3f(3.25, 4.5, 6.75);
    return all(abs(gas_velocity(velocity, smooth_sampler, point) - point) < vec3f(0.03));
}

// In 1/8 s with cells 1/2 unit wide, air travels velocity / 4 cells.
// For each low face of (5, 4, 6), subtract that displacement from the face centre.
// Evaluate `stir` there and keep the component perpendicular to the face.
//
// Face   Face centre      Velocity at face    Starting point           Component
//  x     (5, 4.5, 6.5)    (7.75, 9, 7.25)     (3.0625, 2.25, 4.6875)   4.59375
//  y     (5.5, 4, 6.5)    (7.25, 9.25, 7.5)   (3.6875, 1.6875, 4.625)  6.46875
//  z     (5.5, 4.5, 6)    (7.5, 8.75, 7.75)   (3.625, 2.3125, 4.0625)  4.78125
//
// Using the cell centre velocity for all three paths would lower each result by 0.125.
@texture(velocity_out, rgba16float, 9, 8, 10)
@texture_view(velocity, velocity_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(stir, 9, 8, 10)
@expects(true)
fn test_move_velocity_from_each_face() -> bool {
    let moved = gas_move_velocity(velocity, smooth_sampler, vec3u(5, 4, 6), 0.5, 0.125);
    return all(abs(moved - vec3f(4.59375, 6.46875, 4.78125)) < vec3f(0.03));
}

// With `stretch`, speed along each axis equals the coordinate on that axis.
// For cell (5, 4, 6), the air at the x face started at 5 - 5 / 4 = 3.75, so its
// x speed was 3.75. The other speeds are 4 - 4 / 4 = 3 and 6 - 6 / 4 = 4.5.
@texture(velocity_out, rgba16float, 9, 8, 10)
@texture_view(velocity, velocity_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(stretch, 9, 8, 10)
@expects(true)
fn test_move_velocity_along_own_axis() -> bool {
    let moved = gas_move_velocity(velocity, smooth_sampler, vec3u(5, 4, 6), 0.5, 0.125);
    return all(abs(moved - vec3f(3.75, 3.0, 4.5)) < vec3f(0.03));
}

// Give every face the same wind of (8, -4, 2) length units per second.
fn blow(@builtin(workgroup_id) id: vec3u) {
    textureStore(velocity_out, id, vec4f(8.0, -4.0, 2.0, 0.0));
}

// Subtract the wind's travel of (2, -1, 0.5) cells from (0.5, 7.5, 3.5), the centre
// of cell (0, 7, 3). The start is (-1.5, 8.5, 3), outside on two sides. Dividing by
// (9, 8, 10) should leave x negative and y above 1.
@texture(velocity_out, rgba16float, 9, 8, 10)
@texture_view(velocity, velocity_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(blow, 9, 8, 10)
@expects(true)
fn test_departure_outside_the_box() -> bool {
    let from_uv = gas_departure(velocity, smooth_sampler, vec3u(0, 7, 3), 0.5, 0.125);
    return all(abs(from_uv - vec3f(-0.1666667, 1.0625, 0.3)) < vec3f(0.001));
}

// At the centre of (5, 4, 6), `stir` gives a velocity of (7.75, 9.25, 7.75).
// Subtract a quarter of it from (5.5, 4.5, 6.5) to get (3.5625, 2.1875, 4.5625)
// in cells. Divide by (9, 8, 10) to get the texture coordinates.
@texture(velocity_out, rgba16float, 9, 8, 10)
@texture_view(velocity, velocity_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(stir, 9, 8, 10)
@expects(true)
fn test_departure() -> bool {
    let from_uv = gas_departure(velocity, smooth_sampler, vec3u(5, 4, 6), 0.5, 0.125);
    return all(abs(from_uv - vec3f(0.3958333, 0.2734375, 0.45625)) < vec3f(0.001));
}

// Heating from 300 K to 600 K gives half of gravity. Smoke of density 0.5
// subtracts 2 * 0.5 = 1, leaving 3.9. Adding 5000 K to clear air gives
// 9.8 * 5000 / 5300. At ambient temperature, density 1 gives -2 from weight
// alone. At 270 K, clear air accelerates downwards at 9.8 * 30 / 270.
@expects(vec4(true))
fn test_lift() -> vec4<bool> {
    return vec4(
        abs(gas_lift(0.5, 300.0, material) - 3.9) < 1e-5,
        abs(gas_lift(0.0, 5000.0, material) - 9.2452830) < 1e-5,
        gas_lift(1.0, 0.0, material) == -2.0,
        abs(gas_lift(0.0, -30.0, material) + 1.0888889) < 1e-5,
    );
}

// On the right of an eddy turning counter-clockwise around +z, air moves along +y
// and spin increases towards the centre along -x. Strengthening the eddy should
// push along +y by swirl * spacing * spin = 3 * 0.5 * 4 = 6. Uniform spin gives no push.
@expects(vec2(true))
fn test_swirl_strengthens_an_eddy() -> vec2<bool> {
    let push = gas_swirl(vec3f(0.0, 0.0, 4.0), vec3f(-7.0, 0.0, 0.0), 0.5, material);
    let even = gas_swirl(vec3f(0.0, 0.0, 4.0), vec3f(0.0), 0.5, material);
    return vec2(
        all(abs(push - vec3f(0.0, 6.0, 0.0)) < vec3f(1e-5)),
        all(even == vec3f(0.0)),
    );
}

// In 0.5 s the density falls to 2 * exp(-0.25) and heating to 100 * exp(-1) K.
// Two steps of 0.25 s should leave the same amounts as one step of 0.5 s.
@expects(vec2(true))
fn test_fade() -> vec2<bool> {
    let whole = gas_fade(vec2f(2.0, 100.0), material, 0.5);
    let halves = gas_fade(gas_fade(vec2f(2.0, 100.0), material, 0.25), material, 0.25);
    return vec2(
        all(abs(whole - vec2f(1.5576016, 36.787944)) < vec2f(1e-5, 1e-3)),
        all(abs(whole - halves) < vec2f(1e-5, 1e-3)),
    );
}

// With a cell width of 0.5, the open fraction rises from 0 at -0.25 to 1 at 0.25.
// Each 0.125 towards the outside adds a quarter, up to the fully open face.
@expects(array(0.0, 0.25, 0.5, 0.75, 1.0))
fn test_open() -> array<f32, 5> {
    return array(
        gas_open(-0.3, 0.5),
        gas_open(-0.125, 0.5),
        gas_open(0.0, 0.5),
        gas_open(0.125, 0.5),
        gas_open(0.3, 0.5),
    );
}

// The covered x face keeps the object's 0.1 and the clear z face keeps the air's 0.3,
// even with a speed of 1e6 on the other side of the blend. The y face is a quarter
// open, so its speed is 8 / 4 + 3 * (-4) / 4 = -1.
@expects(vec3f(0.1, -1.0, 0.3))
fn test_wall() -> vec3f {
    return gas_wall(vec3f(1e6, 8.0, 0.3), vec3f(0.1, -4.0, 1e6), vec3f(0.0, 0.25, 1.0));
}

// The blocked face stays at 1. The quarter-open face slows to 2 - 4 / 4 = 1.
// On the clear face, falling pressure speeds the air up to 3 - (-2) = 5.
@expects(vec3f(1.0, 1.0, 5.0))
fn test_release() -> vec3f {
    return gas_release(vec3f(1.0, 2.0, 3.0), vec3f(4.0, 4.0, -2.0), vec3f(0.0, 0.25, 1.0));
}

// Run steps 2 to 5 of the guide as a ball starts moving through still air.
// The box has 6 cells per side, including the outer layer.
const side = 6u;
// Each cell spans 0.5 length units.
const spacing = 0.5;
var<private> air: array<vec3f, 216>;
var<private> open: array<vec3f, 216>;
var<private> pressure: array<f32, 216>;

// Store cells in rows along x, then by y and finally by z.
fn index(cell: vec3u) -> u32 {
    return cell.x + side * (cell.y + side * cell.z);
}

// Find the index of a neighbour `offset` cells away along `axis`.
fn beside(cell: vec3u, axis: u32, offset: i32) -> u32 {
    var other = vec3i(cell);
    other[axis] += offset;
    return index(vec3u(other));
}

// Only cells inside the outer layer need a pressure update.
fn is_inside(cell: vec3u) -> bool {
    return all(cell >= vec3u(1)) && all(cell <= vec3u(side - 2));
}

// Recover the cell coordinates from a row, layer and position within the row.
fn cell_at(i: u32) -> vec3u {
    return vec3u(i % side, (i / side) % side, i / (side * side));
}

// Measure net outflow using the next cell's low face for each high face.
fn outflow(cell: vec3u) -> f32 {
    let high = vec3f(
        air[beside(cell, 0, 1)].x,
        air[beside(cell, 1, 1)].y,
        air[beside(cell, 2, 1)].z,
    );
    return face_divergence_3d(air[index(cell)], high, vec3f(spacing));
}

// Find the largest imbalance in either direction across all inner cells.
fn largest_outflow() -> f32 {
    var largest = 0.0;
    for (var i = 0u; i < 216u; i++) {
        if is_inside(cell_at(i)) {
            largest = max(largest, abs(outflow(cell_at(i))));
        }
    }
    return largest;
}

// Centre a ball of radius 1.4 cells at (3, 3, 3). It moves at 1 along +x
// and carries the air on the faces it covers.
fn place_ball() {
    for (var i = 0u; i < 216u; i++) {
        for (var axis = 0u; axis < 3u; axis++) {
            var face = vec3f(cell_at(i)) + 0.5;
            face[axis] -= 0.5;
            let from_surface = (distance(face, vec3f(3.0)) - 1.4) * spacing;
            open[i][axis] = gas_open(from_surface, spacing);
        }
        air[i] = gas_wall(vec3f(0.0), vec3f(1.0, 0.0, 0.0), open[i]);
    }
}

// Adjust one cell's pressure to reduce the imbalance measured in `source`.
// Each neighbour contributes through the open fraction of the shared face.
fn relax(cell: vec3u, source: f32) {
    let i = index(cell);
    var low = vec3f(0.0);
    var high = vec3f(0.0);
    var high_open = vec3f(0.0);
    for (var axis = 0u; axis < 3u; axis++) {
        low[axis] = pressure[beside(cell, axis, -1)];
        high[axis] = pressure[beside(cell, axis, 1)];
        high_open[axis] = open[beside(cell, axis, 1)][axis];
    }
    pressure[i] = relax_poisson_3d(pressure[i], low, high, open[i], high_open, source, vec3f(spacing), 1.5);
}

// The ball first squeezes air ahead of it. Pressure should bring the largest
// imbalance down from above 0.5 to below 1e-3 and push air forwards at x = 5.
// The face at (3, 2.5, 2.5) lies fully inside the ball, so it must keep the
// ball's exact speed of 1.
@expects(vec4(true))
fn test_ball_pushes_air_without_squeezing_it() -> vec4<bool> {
    place_ball();
    let before = largest_outflow();

    var source: array<f32, 216>;
    for (var i = 0u; i < 216u; i++) {
        if is_inside(cell_at(i)) {
            source[i] = outflow(cell_at(i));
        }
    }

    // Each of 40 sweeps updates cells with an even coordinate sum, then an odd sum.
    for (var pass_index = 0u; pass_index < 80u; pass_index++) {
        for (var i = 0u; i < 216u; i++) {
            let cell = cell_at(i);
            if is_inside(cell) && (cell.x + cell.y + cell.z) % 2u == pass_index % 2u {
                relax(cell, source[i]);
            }
        }
    }

    // Include the high side of the box. Its outer cells store faces shared with inner cells.
    for (var i = 0u; i < 216u; i++) {
        let cell = cell_at(i);
        if all(cell >= vec3u(1)) {
            let low = vec3f(
                pressure[beside(cell, 0, -1)],
                pressure[beside(cell, 1, -1)],
                pressure[beside(cell, 2, -1)],
            );
            let gradient = face_gradient_3d(pressure[i], low, vec3f(spacing));
            air[i] = gas_release(air[i], gradient, open[i]);
        }
    }

    return vec4(
        before > 0.5,
        largest_outflow() < 1e-3,
        air[index(vec3u(5, 2, 2))].x > 0.01,
        air[index(vec3u(3, 2, 2))].x == 1.0,
    );
}
