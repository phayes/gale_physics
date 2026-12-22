//! Bend a whole field of plants with one coarse grid, instead of simulating every blade.
//!
//! Each grid cell simulates one sample plant, which stands for everything growing in that
//! cell. When you draw a blade, read the bend of the nearby cells and apply it to the blade.
//! The cost then depends on the size of the grid and not on the number of blades. Use it for
//! distant grass, crops and undergrowth, and `gale_physics::effects::grass` up close.
//!
//! Plants spring back after something passes. They can also stay trampled for a while, so
//! that people and animals leave a path.
//!
//! Store a `VegetationCell` (24 bytes) for each cell. Start with zeros for upright, still
//! plants. A cell never reads its neighbours, so one buffer is enough.
//!
//! ```wesl
//! import gale_physics::collision::surface::surface_from_grad_3d;
//! import gale_physics::dynamics::spring::SpringParams;
//! import gale_physics::effects::grass::{GrassContactLimits, grass_contact, grass_curve};
//! import gale_physics::effects::vegetation::{VegetationCell, vegetation_shape, vegetation_step, vegetation_trample};
//! import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;
//! import nibe_gpu::sdf::gradient::sdf_sphere_grad;
//!
//! // Update the cell centred at `root`, with plants 0.5 tall and cells 0.25 wide. Wind has a
//! // drag rate of 2 per second. A ball of radius 0.3 rolls through and flattens the plants.
//! fn update(cell: VegetationCell, root: vec3f, wind: vec3f, ball: vec3f, ball_velocity: vec3f, dt: f32) -> VegetationCell {
//!     let shape = vegetation_shape(root, 0.5);
//!     var next = vegetation_step(shape, cell, 2.0 * wind, SpringParams(5.0, 0.3), 0.05, dt);
//!
//!     let tip = quadratic_bezier_point_vec3f(grass_curve(shape, next.sway.position), 1.0);
//!     let surface = surface_from_grad_3d(sdf_sphere_grad(tip - ball, 0.3), ball_velocity);
//!     let radius = 0.71 * 0.25;
//!     next.sway = grass_contact(shape, next.sway, 1.0, radius, surface, GrassContactLimits(0.1, 5.0));
//!     if surface.distance < radius {
//!         next = vegetation_trample(next, 4.0, dt);
//!     }
//!     return next;
//! }
//! ```
//!
//! ### Draw the plants
//!
//! Interpolate `sway.position` between the four cells around a blade's root, for example with
//! `nibe_gpu::math::interpolation::bilinear_vec2f`. Pass the result to `vegetation_bend` with
//! the blade's own shape, then pass the offset it returns to `grass_curve`.
//!
//! All plants in a cell bend together. Leave small movements, such as flutter, to the vertex
//! shader.
//!
//! ### Choose the grid
//!
//! Cells of 0.25 to 0.5 m suit grass. A cell only notices objects that touch its sample
//! plant, so a narrow object can slip between two plants. To prevent that, use 0.71 times the
//! cell size as the contact radius, as in the example. Plants then react slightly early.
//!
//! As with single blades, an object that presses straight down on an upright plant does not
//! bend it. A little wind is enough to prevent this.

import gale_physics::dynamics::spring::SpringParams;
import gale_physics::effects::grass::{GrassShape, grass_step};
import nibe_gpu::animation::spring::SpringState_vec2f;

/// The state of the plants in one grid cell.
public struct VegetationCell {
    /// Sideways offset of the sample plant's tip in length units and its velocity in length
    /// units per second. The components point along the world's x and z axes.
    sway: SpringState_vec2f,
    /// Offset at which trampled plants come to rest, along the same axes. Zero for plants
    /// that stand upright.
    lean: vec2f,
}

/// Returns the sample plant for a cell: an upright blade with its foot at `root` and the
/// given positive `length`. The y axis points up. Pass it to `vegetation_step` and to the
/// contact functions in `gale_physics::effects::grass`.
///
/// Use one length for the whole grid, such as the average height of the plants.
@must_use
public fn vegetation_shape(root: vec3f, length: f32) -> GrassShape {
    return GrassShape(root, length, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0));
}

/// Returns the cell after `dt` seconds. The plants swing around their lean, and trampled
/// plants slowly stand up again.
///
/// Get `shape` from `vegetation_shape`. `acceleration`, `spring` and `dt` work as in
/// `gale_physics::effects::grass::grass_step`, and the tip obeys the same bend limit.
///
/// `recovery` is how fast the lean fades, per second. Must be nonnegative. After
/// `1 / recovery` seconds about a third of it is left. At 0, trampled plants stay down.
@must_use
public fn vegetation_step(
    shape: GrassShape,
    cell: VegetationCell,
    acceleration: vec3f,
    spring: SpringParams,
    recovery: f32,
    dt: f32,
) -> VegetationCell {
    // A steady acceleration of omega^2 * lean moves the balance point to the lean.
    let hold = spring.omega * spring.omega * (shape.side * cell.lean.x + shape.forward * cell.lean.y);
    let sway = grass_step(shape, cell.sway, acceleration + hold, spring, dt);
    return VegetationCell(sway, cell.lean * exp(-recovery * dt));
}

/// Returns the cell after an object has pressed on its plants for `dt` seconds. The lean
/// moves towards the current bend, so the plants stay down when the object leaves.
///
/// Call this after the contact, and only while the object touches the plants. `rate` is how
/// fast they give in, per second. Must be nonnegative. After `1 / rate` seconds of pressing,
/// the lean has made up about two thirds of the difference.
@must_use
public fn vegetation_trample(cell: VegetationCell, rate: f32, dt: f32) -> VegetationCell {
    let lean = mix(cell.sway.position, cell.lean, exp(-rate * dt));
    return VegetationCell(cell.sway, lean);
}

/// Returns the tip offset of one plant from the bend of the grid at its root. Pass the
/// result to `gale_physics::effects::grass::grass_curve` with the same `shape`.
///
/// `bend` is the interpolated `sway.position` and `grid_length` is the length that the grid
/// passes to `vegetation_shape`. The plant may have any length and may face any way. It leans
/// in the same direction as the grid, in proportion to its length.
///
/// Velocities convert the same way: pass `sway.velocity` as `bend`.
@must_use
public fn vegetation_bend(shape: GrassShape, bend: vec2f, grid_length: f32) -> vec2f {
    let world = vec3f(bend.x, 0.0, bend.y) * (shape.length / grid_length);
    return vec2f(dot(world, shape.side), dot(world, shape.forward));
}
