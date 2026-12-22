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
//!     // Bend the plants away from the ball.
//!     let tip = quadratic_bezier_point_vec3f(grass_curve(shape, next.sway.position), 1.0);
//!     let surface = surface_from_grad_3d(sdf_sphere_grad(tip - ball, 0.3), ball_velocity);
//!     let radius = contact_radius(tip, ball, surface.normal);
//!     next.sway = grass_contact(shape, next.sway, 1.0, radius, surface, GrassContactLimits(0.1, 5.0));
//!
//!     // Leave a path. Skip this for plants that spring back fully.
//!     let rest = quadratic_bezier_point_vec3f(grass_curve(shape, next.lean), 1.0);
//!     let rest_surface = surface_from_grad_3d(sdf_sphere_grad(rest - ball, 0.3), ball_velocity);
//!     let rest_radius = contact_radius(rest, ball, rest_surface.normal);
//!     return vegetation_trample(shape, next, 1.0, rest_radius, rest_surface, 4.0, dt);
//! }
//!
//! // Widen the ball beside the plants, but not above them. The normal points away from it.
//! fn contact_radius(point: vec3f, ball: vec3f, normal: vec3f) -> f32 {
//!     let beside = max(length(normal.xz) + min(normal.y, 0.0), 0.0);
//!     return select(0.0, 0.71 * 0.25 * beside, ball.y - 0.3 < point.y);
//! }
//! ```
//!
//! ### Draw the plants
//!
//! Interpolate `sway.position` between the four cells around a blade's root, for example with
//! `nibe_gpu::math::interpolation::bilinear_vec2f`. Pass the result to `vegetation_bend` with
//! the blade's own shape, then pass the offset it returns to `grass_curve`. The sample plants
//! stand at the centres of the cells. Past the outermost centres, use the nearest cells
//! without extrapolating.
//!
//! All plants in a cell bend together. Leave small movements, such as flutter, to the vertex
//! shader.
//!
//! ### Choose the grid
//!
//! Cells of 0.25 to 0.5 m suit grass. A cell only notices objects that touch its sample
//! plant, so a narrow object can slip between two plants. The example widens the ball
//! sideways by 0.71 cells, half the diagonal of a cell, which catches it between upright
//! plants. Plants then react up to that much too early. Don't widen an object that is above
//! the tips. Otherwise it would flatten plants that it only passes over.
//!
//! This is only a rule of thumb. Plants that lean apart leave wider gaps, and an object lower
//! than the tips can pass below the tested point. For low objects, also test the middle of
//! the plant with `t = 0.5`. For exact contact, use single blades.
//!
//! As with single blades, an object that presses straight down on an upright plant does not
//! bend it. A little wind is enough to prevent this.
//!
//! Keep `dt` times the recovery and trampling rates well below 1, for example below 0.1.
//! Longer steps give a different path.

import gale_physics::collision::surface::SurfaceSample_3d;
import gale_physics::dynamics::spring::SpringParams;
import gale_physics::effects::grass::{GrassContactLimits, GrassShape, grass_contact, grass_step};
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
/// `gale_physics::effects::grass::grass_step`, and the tip obeys the same bend limit. In
/// addition, `spring.omega` must be at least 1e-12, and its square times the length must stay
/// below 1e38.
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
    // A steady acceleration of omega^2 * lean moves the balance point to the lean. Use the
    // lean from the middle of the step, because it fades while the plants move.
    let half_kept = exp(-0.5 * recovery * dt);
    let lean = cell.lean * half_kept;
    let hold = spring.omega * spring.omega * (shape.side * lean.x + shape.forward * lean.y);
    let sway = grass_step(shape, cell.sway, acceleration + hold, spring, dt);
    return VegetationCell(sway, lean * half_kept);
}

/// Returns the cell after an object has pressed on its plants for `dt` seconds. The place
/// where the plants rest moves out of the object, so they stay down when it leaves. The
/// current swing doesn't change, and wind has no effect on the result.
///
/// Sample `surface` on the resting plant, at the point `t` of `grass_curve(shape,
/// cell.lean)`. `t` and `radius` work as in `gale_physics::effects::grass::grass_contact`. If
/// the object doesn't touch the resting plant, the cell stays exactly the same, even if its
/// lean is past the bend limit. The velocity of `surface` has no effect.
///
/// The plant moves out as `grass_contact` would move it, so the same limits apply. It stops
/// at its bend limit, even inside a deep object. An object that presses straight down on an
/// upright resting plant doesn't trample it, even while wind bends the plant.
///
/// `rate` is how fast the plants give in, per second. Must be nonnegative. After `1 / rate`
/// seconds, the lean has covered about two thirds of the way that contact can move it.
@must_use
public fn vegetation_trample(
    shape: GrassShape,
    cell: VegetationCell,
    t: f32,
    radius: f32,
    surface: SurfaceSample_3d,
    rate: f32,
    dt: f32,
) -> VegetationCell {
    if surface.distance >= radius {
        return cell;
    }

    // Treat the resting plant as a blade of its own that may move clear in one go.
    let resting = SpringState_vec2f(cell.lean, vec2f(0.0));
    let limits = GrassContactLimits(shape.length, 0.0);
    let clear = grass_contact(shape, resting, t, radius, surface, limits).position;
    return VegetationCell(cell.sway, cell.lean + (clear - cell.lean) * (1.0 - exp(-rate * dt)));
}

/// Returns the tip offset of one plant from the bend of the grid at its root. Pass the
/// result to `gale_physics::effects::grass::grass_curve` with the same `shape`.
///
/// `bend` is the interpolated `sway.position` and `grid_length` is the length that the grid
/// passes to `vegetation_shape`. An upright plant may have any length and face any way. It
/// leans in the same direction as the grid, in proportion to its length. On a slope, plants
/// that grow at an angle to the y axis bend less up and down the slope: 13% less on a slope
/// of 30 degrees.
///
/// Velocities convert the same way: pass `sway.velocity` as `bend`.
@must_use
public fn vegetation_bend(shape: GrassShape, bend: vec2f, grid_length: f32) -> vec2f {
    let world = vec3f(bend.x, 0.0, bend.y) * (shape.length / grid_length);
    return vec2f(dot(world, shape.side), dot(world, shape.forward));
}
