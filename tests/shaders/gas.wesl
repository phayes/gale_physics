// Advance smoke around a moving ball by one time step. Dispatch the entry points
// in file order over the whole grid. Repeat `relax` in pairs with `parity` set to
// 0 then 1, starting with about 8 pairs. Run `release` once after the last pair.
//
// Use the latest output of each pass as input to the next pass that needs it.
// Alternate between two velocity textures and two gas textures so a pass never
// samples the texture it writes. Start pressure at zero and keep it between steps.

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
import nibe_gpu::diff::stencil::{central_curl_3d, central_gradient_3d, face_divergence_3d, face_gradient_3d};
import nibe_gpu::numerics::poisson::relax_poisson_3d;
import nibe_gpu::sdf::primitives::sdf_sphere;

// Measure positions from the low corner of the grid in the same length units as `spacing`.
struct Scene {
    ball: vec4f,           // Ball centre in xyz and radius in w.
    source: vec4f,         // Smoke source centre in xyz and radius in w.
    // Outside air velocity in length units per second.
    wind: vec3f,
    // Width of a cubic cell in length units. Must be positive.
    spacing: f32,
    // Velocity of the ball in length units per second.
    ball_velocity: vec3f,
    // Fixed time step in seconds.
    dt: f32,
    // Controls lift, swirl, thinning and cooling.
    material: GasMaterial,
}

// Select cells whose x, y and z indices add up to an even (0) or odd (1) number.
override parity: u32 = 0;

// Bind only the resources each entry point uses. Each needs at most four storage
// textures. Use the same 3D grid dimensions for every texture.
@group(0) @binding(0) var<uniform> scene: Scene;
// Use linear filtering and clamp to edge along all three axes.
@group(0) @binding(1) var smooth_sampler: sampler;
// The x, y and z channels hold velocities through the three low faces.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// The first two channels hold smoke density and heating above ambient in kelvin.
@group(0) @binding(3) var gas: texture_3d<f32>;
// The first three channels hold the curl of the velocity and the fourth holds its length.
@group(0) @binding(4) var spin: texture_3d<f32>;
// Open fractions of the three low faces in xyz and of the cell in w.
@group(0) @binding(5) var walls: texture_3d<f32>;
// Net outflow from each inner cell, per second.
@group(0) @binding(6) var divergence: texture_3d<f32>;
// Read the final `pressure_in_place` texture here when correcting velocities.
@group(0) @binding(7) var pressure: texture_3d<f32>;

// Write velocity, gas, open fractions and spin as `rgba16float`.
// Keep outflow and pressure in `r32float` for the repeated pressure updates.
@group(1) @binding(0) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var gas_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(2) var walls_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(3) var spin_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(4) var divergence_out: texture_storage_3d<r32float, write>;
@group(1) @binding(5) var pressure_in_place: texture_storage_3d<r32float, read_write>;

// The outermost layer represents the air outside the box.
fn is_outer(cell: vec3u) -> bool {
    return any(cell == vec3u(0)) || any(cell + 1 >= textureDimensions(velocity));
}

// For each low face, check whether either cell beside it is an inner cell.
// On the high side of the box, an outer cell stores the shared face.
fn touches_inside(cell: vec3u) -> vec3<bool> {
    let above_low = cell >= vec3u(1);
    let below_high = cell + 1 < textureDimensions(velocity);
    let within = above_low & below_high;
    return above_low & vec3(within.y && within.z, within.x && within.z, within.x && within.y);
}

// Move one cell in the positive x, y or z direction for axis 0, 1 or 2.
fn step_along(axis: u32) -> vec3u {
    return vec3u(vec3(0u, 1u, 2u) == vec3u(axis));
}

// Carry the velocity, smoke and heat with the air. Keep the outside air clear
// and use the wind on faces that touch only outside air.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    if any(cell >= textureDimensions(velocity)) {
        return;
    }
    let moved = gas_move_velocity(velocity, smooth_sampler, cell, scene.spacing, scene.dt);
    let air = select(scene.wind, moved, touches_inside(cell));
    textureStore(velocity_out, cell, vec4f(air, 0.0));

    let from_uv = gas_departure(velocity, smooth_sampler, cell, scene.spacing, scene.dt);
    let carried = textureSampleLevel(gas, smooth_sampler, from_uv, 0.0);
    textureStore(gas_out, cell, select(carried, vec4f(0.0), is_outer(cell)));
}

// Measure how the air turns at the cell centre. Save the curl and its length
// so the next pass can find the direction in which the spin gets stronger.
@compute @workgroup_size(4, 4, 4)
fn measure_spin(@builtin(global_invocation_id) cell: vec3u) {
    if any(cell >= textureDimensions(velocity)) {
        return;
    }
    let centre = vec3f(cell) + 0.5;
    let x = vec3f(1.0, 0.0, 0.0);
    let curl = central_curl_3d(
        gas_velocity(velocity, smooth_sampler, centre - x),
        gas_velocity(velocity, smooth_sampler, centre + x),
        gas_velocity(velocity, smooth_sampler, centre - x.yxz),
        gas_velocity(velocity, smooth_sampler, centre + x.yxz),
        gas_velocity(velocity, smooth_sampler, centre - x.yzx),
        gas_velocity(velocity, smooth_sampler, centre + x.yzx),
        vec3f(scene.spacing),
    );
    textureStore(spin_out, cell, vec4f(curl, length(curl)));
}

// Find the acceleration that strengthens the eddy at this cell centre.
fn swirl_at(cell: vec3u) -> vec3f {
    // Outer cells lack the six neighbours needed to compare spin in every direction.
    if is_outer(cell) {
        return vec3f(0.0);
    }
    let x = step_along(0);
    let y = step_along(1);
    let z = step_along(2);
    let growth = central_gradient_3d(
        textureLoad(spin, cell - x, 0).w,
        textureLoad(spin, cell + x, 0).w,
        textureLoad(spin, cell - y, 0).w,
        textureLoad(spin, cell + y, 0).w,
        textureLoad(spin, cell - z, 0).w,
        textureLoad(spin, cell + z, 0).w,
        vec3f(scene.spacing),
    );
    return gas_swirl(textureLoad(spin, cell, 0).xyz, growth, scene.spacing, scene.material);
}

// Estimate the fraction open to air at a face or cell centre using the ball's surface.
fn open_at(point: vec3f) -> f32 {
    return gas_open(sdf_sphere(point - scene.ball.xyz, scene.ball.w), scene.spacing);
}

// Return the smoke and heating left after the source refills, the smoke thins
// and the gas cools. Only the part of the cell outside the ball can hold smoke or heat.
fn smoke_and_heat(cell: vec3u) -> vec2f {
    if is_outer(cell) {
        return vec2f(0.0);
    }
    let centre = (vec3f(cell) + 0.5) * scene.spacing;
    var content = textureLoad(gas, cell, 0).xy;
    if distance(centre, scene.source.xyz) < scene.source.w {
        // Restore density 1 and a temperature 300 K above ambient inside the source.
        content = vec2f(1.0, 300.0);
    }
    return gas_fade(content, scene.material, scene.dt) * open_at(centre);
}

// Update smoke and heating, then apply swirl, lift and the motion of the ball
// to the face velocities. Save the open fractions for the pressure passes.
@compute @workgroup_size(4, 4, 4)
fn push_gas(@builtin(global_invocation_id) cell: vec3u) {
    if any(cell >= textureDimensions(velocity)) {
        return;
    }
    let centre = (vec3f(cell) + 0.5) * scene.spacing;
    let open_cell = open_at(centre);
    let half_cell = vec3f(0.5 * scene.spacing, 0.0, 0.0);
    // Round to the precision of `rgba16float` now so `gas_wall` and the pressure
    // passes use the same fractions.
    let open = quantizeToF16(vec3f(
        open_at(centre - half_cell),
        open_at(centre - half_cell.yxz),
        open_at(centre - half_cell.yzx),
    ));
    textureStore(walls_out, cell, vec4f(open, open_cell));

    // Average the swirl from both sides of each face. Every face touching an inner
    // cell has a lower neighbour. Clamp missing neighbours to the edge for the
    // remaining faces, whose accelerations are discarded.
    let below = vec3u(max(vec3i(cell) - 1, vec3i(0)));
    let content = smoke_and_heat(cell);
    let own = swirl_at(cell);
    var push = 0.5 * vec3f(
        own.x + swirl_at(vec3u(below.x, cell.yz)).x,
        own.y + swirl_at(vec3u(cell.x, below.y, cell.z)).y,
        own.z + swirl_at(vec3u(cell.xy, below.z)).z,
    );
    let across = 0.5 * (content + smoke_and_heat(vec3u(cell.x, below.y, cell.z)));
    push.y += gas_lift(across.x, across.y, scene.material);

    let pushed = select(vec3f(0.0), push, touches_inside(cell)) * scene.dt;
    let air = gas_wall(textureLoad(velocity, cell, 0).xyz + pushed, scene.ball_velocity, open);
    textureStore(velocity_out, cell, vec4f(air, 0.0));
    textureStore(gas_out, cell, vec4f(content, 0.0, 0.0));
}

// Measure how much more air leaves each inner cell than enters it. The next
// pass uses this imbalance to adjust pressure.
@compute @workgroup_size(4, 4, 4)
fn measure_outflow(@builtin(global_invocation_id) cell: vec3u) {
    if any(cell >= textureDimensions(velocity)) || is_outer(cell) {
        return;
    }
    let high = vec3f(
        textureLoad(velocity, cell + step_along(0), 0).x,
        textureLoad(velocity, cell + step_along(1), 0).y,
        textureLoad(velocity, cell + step_along(2), 0).z,
    );
    let outflow = face_divergence_3d(textureLoad(velocity, cell, 0).xyz, high, vec3f(scene.spacing));
    textureStore(divergence_out, cell, vec4f(outflow, 0.0, 0.0, 0.0));
}

// Update pressure in place for one half of the inner cells. All six neighbours
// belong to the other half or the outer layer, so their pressure stays fixed
// during this dispatch. Leave the outer layer at zero.
@compute @workgroup_size(4, 4, 4)
fn relax(@builtin(global_invocation_id) cell: vec3u) {
    let dims = textureDimensions(pressure_in_place);
    let is_inside = all(cell >= vec3u(1)) && all(cell + 1 < dims);
    if !is_inside || (cell.x + cell.y + cell.z) % 2u != parity {
        return;
    }
    var low = vec3f(0.0);
    var high = vec3f(0.0);
    var high_open = vec3f(0.0);
    for (var axis = 0u; axis < 3u; axis++) {
        let next = step_along(axis);
        low[axis] = textureLoad(pressure_in_place, cell - next).x;
        high[axis] = textureLoad(pressure_in_place, cell + next).x;
        high_open[axis] = textureLoad(walls, cell + next, 0)[axis];
    }
    let relaxed = relax_poisson_3d(
        textureLoad(pressure_in_place, cell).x,
        low,
        high,
        textureLoad(walls, cell, 0).xyz,
        high_open,
        textureLoad(divergence, cell, 0).x,
        vec3f(scene.spacing),
        1.7,
    );
    textureStore(pressure_in_place, cell, vec4f(relaxed, 0.0, 0.0, 0.0));
}

// Use pressure differences to balance flow through the open part of each face.
// Keep the ball's velocity on blocked faces.
@compute @workgroup_size(4, 4, 4)
fn release(@builtin(global_invocation_id) cell: vec3u) {
    if any(cell >= textureDimensions(velocity)) {
        return;
    }
    var air = textureLoad(velocity, cell, 0).xyz;
    if any(touches_inside(cell)) {
        let below = vec3u(max(vec3i(cell) - 1, vec3i(0)));
        let low = vec3f(
            textureLoad(pressure, vec3u(below.x, cell.yz), 0).x,
            textureLoad(pressure, vec3u(cell.x, below.y, cell.z), 0).x,
            textureLoad(pressure, vec3u(cell.xy, below.z), 0).x,
        );
        let gradient = face_gradient_3d(textureLoad(pressure, cell, 0).x, low, vec3f(scene.spacing));
        air = gas_release(air, gradient, textureLoad(walls, cell, 0).xyz);
    }
    textureStore(velocity_out, cell, vec4f(air, 0.0));
}
