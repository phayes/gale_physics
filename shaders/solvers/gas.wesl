//! Simulate smoke rising and curling around objects on a 3D grid.
//!
//! Your application creates the textures and runs each pass over the grid. Each call
//! updates one cell or its faces. For a thin trail of smoke, `gale_physics::effects::smoke`
//! costs much less.
//!
//! This first pass moves the air, smoke and heat. Run one invocation per cell. Use
//! separate input and output textures of the same size, with linear filtering and
//! clamp-to-edge addressing for the inputs. This example uses groups of 4 cells
//! along each axis. For other grid sizes, skip invocations outside the grid.
//!
//! ```wesl
//! import gale_physics::solvers::gas::{gas_departure, gas_move_velocity};
//!
//! @group(0) @binding(0) var old_velocity: texture_3d<f32>;
//! @group(0) @binding(1) var old_gas: texture_3d<f32>;
//! @group(0) @binding(2) var smooth_sampler: sampler;
//! @group(0) @binding(3) var new_velocity: texture_storage_3d<rgba16float, write>;
//! @group(0) @binding(4) var new_gas: texture_storage_3d<rgba16float, write>;
//!
//! // Follow the air back 1/60 s to find what reaches each cell. Each cell is 1/16 m wide.
//! @compute @workgroup_size(4, 4, 4)
//! fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
//!     let velocity = gas_move_velocity(old_velocity, smooth_sampler, cell, 0.0625, 1.0 / 60.0);
//!     textureStore(new_velocity, cell, vec4f(velocity, 0.0));
//!
//!     let from_uv = gas_departure(old_velocity, smooth_sampler, cell, 0.0625, 1.0 / 60.0);
//!     textureStore(new_gas, cell, textureSampleLevel(old_gas, smooth_sampler, from_uv, 0.0));
//! }
//! ```
//!
//! ### Store the air and smoke
//!
//! Use cubic cells with the y axis pointing up. Store smoke density, heating and
//! pressure at the centre of each cell. Heating is the temperature difference from
//! the surrounding air.
//!
//! Store the speed through each face at the centre of that face. Texel `(i, j, k)`
//! holds three signed velocities, one for each face on the low side of the cell.
//! For example, x is the velocity through the face at x = i. The face at x = i + 1
//! belongs to the next cell, so read its velocity from texel `(i + 1, j, k)`.
//!
//! Reserve the outermost layer of cells for outside air. Set smoke, heating and
//! pressure there to zero every step so smoke can leave the box. Set the velocity
//! to the wind except on faces shared with inner cells. Update those faces as usual,
//! including the ones stored in outer cells on the high sides of the box.
//!
//! ### Advance one time step
//!
//! Keep `dt` fixed in seconds. Each step starts with the previous step's pressure.
//! Store pressure multiplied by `dt` and divided by air density, in square length
//! units per second.
//!
//! 1. Move the air with `gas_move_velocity`. Sample smoke and heating at the coordinates
//!    returned by `gas_departure`, as in the example.
//! 2. Add smoke and heat at the source, then call `gas_fade`. Multiply the accelerations
//!    from `gas_lift` and `gas_swirl` by `dt` and add them to the face velocities.
//!    Apply `gas_wall` where objects block the flow.
//! 3. Measure how much more air leaves each cell than enters it. Store this net outflow
//!    with `nibe_gpu::diff::stencil::face_divergence_3d`.
//! 4. Adjust pressure to balance the flow with `nibe_gpu::numerics::poisson::relax_poisson_3d`.
//!    Pass the net outflow as `source` and the open fraction of each face as its weight.
//!    Update cells whose coordinates add up to an even number, then those with an odd sum.
//!    Run about 8 such pairs of passes with a relaxation of 1.7.
//! 5. Compute the pressure gradient across each face with
//!    `nibe_gpu::diff::stencil::face_gradient_3d`. Pass it to `gas_release` to correct
//!    the velocities.
//!
//! ### Limits
//!
//! - Moving smoke across the grid blurs small eddies. Use `gas_swirl` to bring some back.
//! - Texture filters often round blend weights to multiples of 1/256. Smoke may stay
//!   still if the air moves less than that fraction of a cell per step.
//! - Air can leak through objects thinner than about two cells. Smoke can also jump
//!   through an object if it travels farther than the object's thickness in one step.
//!   Shorten the step if this happens.
//! - `rgba16float` retains about three significant digits, so expect some residual
//!   outflow. Round open fractions with `quantizeToF16` before storing them so all
//!   passes use the same values.
//! - Keep a path of open faces from every open cell to the outer layer. If an object
//!   traps air in a shrinking space, the pressure keeps rising.

import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::sampling::texel::texel_to_uv_3d;

/// Controls how heat and smoke move the air and how quickly they fade.
public struct GasMaterial {
    /// Temperature of the surrounding air in kelvin. Use a positive value, about 290 for a mild day.
    ambient: f32,
    /// Gravitational acceleration in length units per second squared. Use a nonnegative value.
    gravity: f32,
    /// Downward acceleration at smoke density 1, in length units per second squared.
    /// Use zero for light smoke or a positive value to make mist sink.
    weight: f32,
    /// Strength of small eddies, per second. Must be nonnegative. Zero adds no swirl.
    /// Increase it slowly. Too much adds enough energy to keep the air churning indefinitely.
    swirl: f32,
    /// Rate at which smoke thins, per second. Zero keeps the density constant.
    /// At a positive rate, 37% remains after `1 / fade` seconds. Must be nonnegative.
    fade: f32,
    /// Cooling rate per second. Must be nonnegative. Zero preserves the temperature.
    /// At a positive rate, 37% of the temperature difference remains after `1 / cooling` seconds.
    cooling: f32,
}

/// Returns the air velocity at `point` in length units per second. Use it to carry an
/// ember or a leaf with the air, or to sample the flow at a cell centre.
///
/// Measure `point` in cells from the low corner of the box. The first cell has its
/// centre at `(0.5, 0.5, 0.5)`. Outside the box the velocity stays close to the edge value.
///
/// Store face velocities in `velocity` at mip level 0 in a filterable 3D texture such as
/// `rgba16float`. Set `smooth_sampler` to linear filtering and clamp to edge on all axes.
@must_use
public fn gas_velocity(velocity: texture_3d<f32>, smooth_sampler: sampler, point: vec3f) -> vec3f {
    return vec3f(
        face_velocity(velocity, smooth_sampler, point, 0u),
        face_velocity(velocity, smooth_sampler, point, 1u),
        face_velocity(velocity, smooth_sampler, point, 2u),
    );
}

/// Returns the velocities through the three low faces of `cell` after `dt` seconds,
/// in length units per second. Each face receives the motion of the air that reaches it.
/// Even for long steps, each component stays within its range in the input texture.
///
/// Use a `cell` inside the texture. Set `spacing` to the cell width in length units.
/// It must be positive. Store face velocities in `velocity` at mip level 0 in a filterable
/// 3D texture such as `rgba16float`. Set `smooth_sampler` to linear filtering and clamp
/// to edge on all axes.
@must_use
public fn gas_move_velocity(
    velocity: texture_3d<f32>,
    smooth_sampler: sampler,
    cell: vec3u,
    spacing: f32,
    dt: f32,
) -> vec3f {
    let own = textureLoad(velocity, cell, 0).xyz;
    let centre = vec3f(cell) + 0.5;
    let steps = dt / spacing;

    var moved = vec3f(0.0);
    for (var axis = 0u; axis < 3u; axis++) {
        // Trace each face separately, starting half a cell from the cell centre.
        var start = centre;
        start[axis] -= 0.5;

        // The texel gives the speed through this face. Interpolate the two sideways speeds.
        let next = (axis + 1u) % 3u;
        let last = (axis + 2u) % 3u;
        var air = own;
        air[next] = face_velocity(velocity, smooth_sampler, start, next);
        air[last] = face_velocity(velocity, smooth_sampler, start, last);

        // Sample this component where the air started the step.
        moved[axis] = face_velocity(velocity, smooth_sampler, start - air * steps, axis);
    }
    return moved;
}

/// Returns the texture coordinates where the air reaching the centre of `cell` started
/// `dt` seconds ago. Sample smoke and heating there in a texture the same size as `velocity`.
/// Each coordinate runs from 0 to 1 across the box. A value outside that range means
/// the air came from outside the box.
///
/// Set `spacing` to the cell width in length units. It must be positive. Store face
/// velocities in `velocity` at mip level 0 in a filterable 3D texture such as `rgba16float`.
/// Set `smooth_sampler` to linear filtering and clamp to edge on all axes.
@must_use
public fn gas_departure(
    velocity: texture_3d<f32>,
    smooth_sampler: sampler,
    cell: vec3u,
    spacing: f32,
    dt: f32,
) -> vec3f {
    let centre = vec3f(cell) + 0.5;
    let air = gas_velocity(velocity, smooth_sampler, centre);
    return texel_to_uv_3d(centre - air * (dt / spacing), textureDimensions(velocity));
}

/// Returns the upward acceleration in length units per second squared. Heat makes
/// the gas rise. Cold air or heavy smoke can give a negative result.
///
/// Pass a nonnegative density as `smoke`. Set `heating` to the gas temperature minus
/// the surrounding air temperature, in kelvin. It may be negative but must exceed
/// `-material.ambient`. Heat alone adds at most `material.gravity` of upward acceleration.
///
/// For the low y face, average `smoke` and `heating` separately over this cell and the one below.
@must_use
public fn gas_lift(smoke: f32, heating: f32, material: GasMaterial) -> f32 {
    return material.gravity * (heating / (material.ambient + heating)) - material.weight * smoke;
}

/// Returns the acceleration that strengthens small eddies at the cell centre, in
/// length units per second squared. For a face, average the accelerations of the
/// two cells that share it.
///
/// `spin` measures how the air turns, in inverse seconds. Compute this curl with
/// `nibe_gpu::diff::stencil::central_curl_3d` using velocities at the centres of the
/// six neighbouring cells. `spin_growth` is the gradient of the length of `spin`,
/// in inverse seconds per length unit. It points towards stronger rotation.
/// If its length is below about 4.4e-16, the result is zero.
///
/// `spacing` is the cell width in length units and must be positive. Keep the
/// product of `material.swirl`, `spacing` and the length of `spin` below 2^120.
@must_use
public fn gas_swirl(spin: vec3f, spin_growth: vec3f, spacing: f32, material: GasMaterial) -> vec3f {
    let towards_core = normalize_or_zero_vec3f(spin_growth);
    return material.swirl * spacing * cross(towards_core, spin);
}

/// Returns the smoke density and heating left after `dt` seconds. In both `gas` and
/// the result, x holds smoke density and y holds the temperature above ambient in kelvin.
/// Use a nonnegative `dt`. Two shorter steps covering the same time give the same
/// result apart from rounding.
@must_use
public fn gas_fade(gas: vec2f, material: GasMaterial, dt: f32) -> vec2f {
    return gas * exp(-dt * vec2f(material.fade, material.cooling));
}

/// Returns the fraction of a face open to air, from 0 for a blocked face to 1 for
/// a clear one. A face whose centre lies on the surface is half open.
///
/// Measure `distance` from the face centre to the object's surface, negative inside.
/// Use the same length units for `spacing`, the positive width of a cell. The fraction
/// changes smoothly over one cell width as the object moves.
///
/// To keep smoke out of the object, use the distance at the cell centre instead
/// and multiply the smoke density by the resulting open fraction.
@must_use
public fn gas_open(distance: f32, spacing: f32) -> f32 {
    return saturate(0.5 + distance / spacing);
}

/// Returns the velocities through the three low faces of a cell in length units per
/// second. A clear face keeps the air velocity. A blocked face moves with the object.
///
/// For each face, pass the corresponding component of the air velocity in `air` and
/// the object's velocity in `solid`, both at the face centre in length units per second.
/// Set `open` to the fractions from `gas_open` at those same points.
///
/// On a partly open face, the open fraction moves with the air and the rest with
/// the object. Applying this every step draws the air along with the object.
@must_use
public fn gas_wall(air: vec3f, solid: vec3f, open: vec3f) -> vec3f {
    // Explicit weights preserve either endpoint exactly, even when the speeds differ greatly.
    return solid * (1.0 - open) + air * open;
}

/// Returns the velocities through the three low faces of a cell after pressure
/// pushes air towards lower pressure, in length units per second. A blocked face
/// keeps its velocity.
///
/// Pass the face velocities from `gas_wall` as `velocity`. Compute `pressure_gradient`
/// with `nibe_gpu::diff::stencil::face_gradient_3d` using the scaled pressure described
/// above. Each component applies to its own face. Use the same `open` fractions
/// as in `gas_wall` and the pressure update.
@must_use
public fn gas_release(velocity: vec3f, pressure_gradient: vec3f, open: vec3f) -> vec3f {
    return velocity - open * pressure_gradient;
}

// Sample one velocity component at `point`, measured in cells. The sampler places each
// texel at the cell centre, half a cell ahead of the low face along `axis`. Shift the
// sample by that amount to line up with the stored face velocity.
fn face_velocity(velocity: texture_3d<f32>, smooth_sampler: sampler, point: vec3f, axis: u32) -> f32 {
    var texel = point;
    texel[axis] += 0.5;
    let uv = texel_to_uv_3d(texel, textureDimensions(velocity));
    return textureSampleLevel(velocity, smooth_sampler, uv, 0.0)[axis];
}
