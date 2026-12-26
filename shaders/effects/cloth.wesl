//! Simulate a flag, curtain or sail with one workgroup per sheet. You can cut the cloth
//! into a rectangle, a tapered shape or a triangle, and curve any edge.
//!
//! The cloth is a grid of points joined by links. Links between neighbours along a row or
//! column resist stretching. Diagonal links resist shear, the sideways motion that turns a
//! rectangle into a parallelogram. Links that skip one point resist bending.
//!
//! The workgroup keeps the points in scratch memory during the simulation. Each
//! invocation can handle several points, so the grid can have more points than the
//! workgroup has invocations.
//!
//! ```wesl
//! import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d};
//! import gale_physics::effects::cloth::{
//!     Cloth, ClothMaterial, cloth_advance, cloth_count, cloth_finish, cloth_load,
//!     cloth_predict, cloth_relax_xpbd, cloth_solved
//! };
//! import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
//!
//! // Advance the sheet by one step under gravity and light air drag. Keep the pins fixed.
//! fn step_cloth(cloth: Cloth, material: ClothMaterial, dt: f32, ctx: WorkgroupContext) -> Cloth {
//!     for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
//!         let state = cloth_load(cloth, point);
//!         let moved = particle_step_3d(state, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 0.5, dt);
//!         cloth_predict(cloth, point, moved.velocity, dt);
//!     }
//!     cloth_relax_xpbd(cloth, material, dt, ctx);
//!     for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
//!         let solved = cloth_solved(cloth, point);
//!         let velocity = (solved - cloth_load(cloth, point).position) / dt;
//!         cloth_finish(cloth, point, ParticleState_3d(solved, velocity));
//!     }
//!     return cloth_advance(cloth);
//! }
//! ```
//!
//! ### Simulate a sheet
//!
//! 1. Pass the column count, row count and flat shape to `cloth_begin`. For a sheet 1.5
//!    units wide and 1 unit high, use `cloth_rectangle(vec2f(1.5, 1.0))` for the shape.
//!    Read each point from your buffers and call `cloth_store` for it. Once all points are
//!    stored, call `cloth_share_pins`.
//! 2. Take one or more steps as in the example. For wind, call `cloth_normal` before
//!    solving to find which way each point faces. Pass that direction to
//!    `gale_physics::dynamics::particle::plate_step`. If the direction is zero, use
//!    `particle_step_3d` because `plate_step` would skip gravity too. Resolve any
//!    contact between `cloth_solved` and `cloth_finish`.
//! 3. Read the result with `cloth_load`, write your buffers and call `cloth_end`.
//!
//! Number points along each row using `column + row * columns`. Only one invocation
//! may store, predict, move or finish a given point. The example splits this work evenly.
//!
//! ### Cut the sheet to shape
//!
//! Use `ClothCut` to describe the cloth laid flat and unstretched. Set the four corners and
//! choose how much each edge curves. The distance between two linked points on this pattern
//! is the link's rest length. Where the sheet narrows, each point represents less cloth and
//! has less mass.
//!
//! ```wesl
//! import gale_physics::effects::cloth::{ClothCut, cloth_cut};
//!
//! // This square sail is 14 m wide at the top (the first row) and 18 m at the bottom.
//! // The bottom edge curves upwards by 1.5 m at its midpoint.
//! fn topsail() -> ClothCut {
//!     var cut = cloth_cut(vec2f(-7.0, 0.0), vec2f(7.0, 0.0), vec2f(-9.0, -15.0), vec2f(9.0, -15.0));
//!     cut.last_row_bulge = vec2f(0.0, 1.5);
//!     return cut;
//! }
//!
//! // Put the fourth grid corner halfway between `b` and `c` to make a triangle.
//! fn triangle(a: vec2f, b: vec2f, c: vec2f) -> ClothCut {
//!     return cloth_cut(a, b, c, 0.5 * (b + c));
//! }
//! ```
//!
//! For a triangle, use the midpoint shown above. Putting two corners in the same place
//! would shrink an entire row or column to zero length. The cells get smaller towards the
//! fourth corner. The last cell is triangular. When drawing it, split it along the diagonal
//! that ends at the fourth corner.
//!
//! To curve the edge from `b` to `c` outwards by `h` at its midpoint, move the fourth
//! corner out by `h`. Set the bulges of the last row and last column to `h / 4` in the same
//! direction. Each covers half of the curved edge.
//!
//! Check that the flat sheet never folds over itself. The shader does not check this for
//! you.
//!
//! - Point each bulge across its edge. A bulge along the edge shifts points along it.
//! - An inward curve crowds nearby rows or columns. Keep its bulge below a quarter of the
//!   distance to the opposite edge. If an adjacent edge also curves inwards, keep it below
//!   a fifth.
//! - Check where edges meet, especially at sharp corners. From each corner, a curved edge
//!   starts in the direction of the vector to its other end plus four times its bulge. It
//!   must stay on its own side of the adjoining edge, which may also curve.
//!
//! Allow for extra stretch near a single point supporting the sheet. A link there can gain
//! roughly a fifth to a half of `points * acceleration * dt * dt` in length, regardless of
//! its rest length. Here `points` is the total point count, `acceleration` is the
//! acceleration of a free point under wind and gravity, and `dt` is the step length in
//! seconds.
//!
//! For 506 points, 1200 steps per second and an acceleration of 120, the extra length is
//! about 8 to 21 mm. Shorter links can stretch to several times their rest length. Even a
//! link of zero length does not make the sheet unstable.
//!
//! ### Let the sheet push what holds it
//!
//! A sail can push the crossbar it hangs from, called the yard. Use `cloth_begin_with`
//! and reserve one force record per attachment point by setting `max_pins` to the
//! number of pins. After the last step of the frame, call `cloth_pull` for each
//! pinned point to get the average force the sail exerted there over the frame.
//!
//! ```wesl
//! import gale_physics::dynamics::rigid_body::{
//!     RigidLoad_3d, RigidPose_3d, rigid_force_at_3d, rigid_load_add_3d, rigid_point_position_3d
//! };
//! import gale_physics::effects::cloth::{Cloth, ClothMaterial, cloth_count, cloth_move_pin, cloth_pull};
//! import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
//!
//! @group(0) @binding(0) var<storage, read_write> pulls: array<vec4f>;
//!
//! // Move the pin with the yard. Call this right after `cloth_predict` for the same
//! // point in every step. Measure the attachment point `held` from the yard's centre
//! // of mass along the yard's own axes. Set `part` to the fraction of the frame that
//! // has elapsed by the end of this step, from 0 to 1.
//! fn follow_yard(
//!     cloth: Cloth, point: u32, held: vec3f, before: RigidPose_3d, after: RigidPose_3d, part: f32, dt: f32,
//! ) {
//!     let start = rigid_point_position_3d(before, held);
//!     let end = rigid_point_position_3d(after, held);
//!     cloth_move_pin(cloth, point, mix(start, end, part), dt);
//! }
//!
//! // After the last step, write one force per point for the yard's shader to read.
//! // Start at `first` and reserve a separate range of entries for each sheet.
//! fn save_pulls(cloth: Cloth, material: ClothMaterial, first: u32, ctx: WorkgroupContext) {
//!     for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
//!         pulls[first + point] = vec4f(cloth_pull(cloth, material, point), 0.0);
//!     }
//! }
//!
//! // In the yard's shader, sum the forces and their turning effects (torques).
//! // This yard holds the first `count` points of the sheet, up to 23.
//! fn yard_load(yard: RigidPose_3d, place: array<vec3f, 23>, first: u32, count: u32) -> RigidLoad_3d {
//!     var load = RigidLoad_3d();
//!     for (var i = 0u; i < min(count, 23u); i++) {
//!         let offset = rigid_point_position_3d(yard, place[i]) - yard.position;
//!         load = rigid_load_add_3d(load, rigid_force_at_3d(offset, pulls[first + i].xyz));
//!     }
//!     return load;
//! }
//! ```
//!
//! Apply each force only to the body holding that point. Another yard or ropes usually
//! hold the lower corners. Give `yard_load` the yard's position and orientation (its pose)
//! in the same axes as the forces. It uses one pose for the whole averaging period.
//! This works well if the yard turns by at most a few degrees during that time.
//!
//! #### Choose the axes and origin
//!
//! `cloth_pull` uses the axes of the stored positions. The rigging solver in
//! `gale_physics::effects::rigging` uses the ship's hull axes. Whichever axes you choose,
//! measure sail positions from an origin near the sail that moves with the hull.
//! Subtract that origin from the yard's position too.
//!
//! - With hull axes, pass the load directly to `rigging_move`. Use the wind relative to
//!   the moving hull. For each point, replace gravity with the acceleration from
//!   `gale_physics::dynamics::moving_frame::moving_frame_acceleration_3d`. Add the sail
//!   origin back to the point's position for this call so it is relative to the hull origin.
//! - With scene axes, transform both yard poses into the scene, including translation
//!   and rotation. Use the transformed poses for the pins and `yard_load`. Rotate both
//!   force and torque back into hull axes with `quat_rotate(quat_conjugate(orientation), v)`
//!   from `nibe_gpu::transforms::quaternion`. Use the hull's orientation at the end of its
//!   step, from the `after` state passed to `moving_frame_3d`. To account for the moving
//!   sail origin, subtract its acceleration from gravity and its velocity from the wind.
//!
//! For a body fixed to the hull (zero inverse mass), add the pull to the hull's loads
//! yourself. `rigging_move` ignores loads on fixed bodies.
//!
//! #### Limit rounding error
//!
//! The sail can look right even when the force is inaccurate. A point may fall only a few
//! micrometres per step. Rounding large coordinates can erase that motion. These errors
//! in total weight came from a simulation of a 24 m wide sail in light wind at 1200 steps
//! per second. In stronger wind the error is a smaller fraction of the total pull.
//!
//! | Distance from origin to sail | Error in total weight |
//! |---|---|
//! | 0 | 1% |
//! | 30 to 100 m | 12% |
//! | 300 m | 94% |
//!
//! Put the origin at the centre of the sail or yard. Use only as many steps as you need.
//! At 600 steps per second the error at the origin was 0.1%.
//!
//! #### Choose how often to exchange forces and poses
//!
//! In one exchange, the sail sends its pull to the yard and the yard sends back its new
//! pose. The yard reacts one exchange late, which can make a light yard shake.
//!
//! These exchange rates kept a yard steady in a simulation with 23 by 22 points per sail,
//! 60 frames per second and 1200 steps per second. The yard had uniform thickness and
//! could turn about its centre and move up and down. Drag slowed it at a rate of 1 per
//! second.
//!
//! | Yard mass / sail mass | Tight sail | Sail with 3% slack |
//! |---|---|---|
//! | At least 4 | 1 per frame | 1 per frame |
//! | At least 1.5 | 2 per frame | 1 per frame |
//! | At least 0.5 | 4 per frame | 2 per frame |
//!
//! Start with the table and double the exchange rate if the support shakes. Expect to
//! need more exchanges if the support turns easily and the pull acts far from its centre.
//!
//! For two exchanges per frame, run the sail shader, then the yard shader, and repeat
//! once. Give each run half the frame's steps. Extra damping, adding the sail's mass to
//! the yard and averaging over several frames cannot replace more frequent exchanges.
//! Averaging across frames adds delay and can make the shaking worse.
//!
//! ### Let the sheet tear
//!
//! Pass `ClothOptions(0u, true)` to `cloth_begin_with` to let the sheet tear without
//! recording forces at pins. Set `ClothMaterial.strength` to the pulling force each
//! unit of cloth width can withstand. For example, at 60 N/m a strip 0.1 m wide
//! can carry 6 N. A stronger pull breaks the link that holds that strip together.
//!
//! Save one `u32` per point alongside its position and velocity. Start with zeros
//! for intact cloth. Each frame, restore the cuts after `cloth_store`, which clears
//! them. To start a rip yourself, set the bits described in `cloth_store_tears`.
//!
//! ```wesl
//! import gale_physics::dynamics::particle::ParticleState_3d;
//! import gale_physics::effects::cloth::{
//!     Cloth, ClothOptions, cloth_begin_with, cloth_count, cloth_load, cloth_rectangle, cloth_share_pins,
//!     cloth_store, cloth_store_tears, cloth_tears
//! };
//! import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
//!
//! @group(0) @binding(0) var<storage, read_write> states: array<ParticleState_3d>;
//! @group(0) @binding(1) var<storage, read_write> tears: array<u32>;
//!
//! // Restore the cuts in a 1.5 by 1 flag and pin its first column.
//! fn load_flag(ctx: WorkgroupContext) -> Cloth {
//!     let cloth = cloth_begin_with(24u, 16u, cloth_rectangle(vec2f(1.5, 1.0)), ClothOptions(0u, true), ctx);
//!     for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
//!         cloth_store(cloth, point, states[point], point % 24u == 0u);
//!         cloth_store_tears(cloth, point, tears[point]);
//!     }
//!     cloth_share_pins(cloth, ctx);
//!     return cloth;
//! }
//!
//! // Save the motion and cuts together after the last step of the frame.
//! fn save_flag(cloth: Cloth, ctx: WorkgroupContext) {
//!     for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
//!         states[point] = cloth_load(cloth, point);
//!         tears[point] = cloth_tears(cloth, point);
//!     }
//! }
//! ```
//!
//! Rips follow the rows and columns of the grid. They often start near pins,
//! where a few links carry much of the load. When a link breaks, its neighbours
//! can take on enough extra load to spread the rip. Squeezing a link cannot
//! break it. A link between two pins never breaks under load.
//!
//! - To protect a pinned edge or make a strong seam, use `cloth_tears_reinforced`.
//!   A rip can turn and follow the edge of the seam.
//! - To cut a hole along the path of a moving object, use `cloth_puncture`.
//! - To draw the rip, use `cloth_cell_cuts` to find the open sides of each grid cell.
//!
//! A cut also releases both diagonal links in each cell that shares the cut side
//! and any bending link that spans it. For wind or lighting, `cloth_normal` uses
//! only neighbours still connected to the point. Each piece keeps its mass.
//! Separate pieces can pass through each other.
//!
//! #### Suggested settings
//!
//! Choose the grid spacing and number of steps per second first. Then adjust
//! the strength until the cloth tears when you want it to. You can change any
//! of these starting values. Compliance measures how easily a link stretches.
//!
//! | Setting | Suggested starting value | Trade-off |
//! |---|---|---|
//! | Stretch compliance | 1e-3 | Lower values reduce stretch but make the pull needed to start a rip more sensitive to grid spacing and step rate. Higher values let the sheet stretch more. |
//! | Shear compliance | 100 times the stretch compliance | Lower values help cells keep their shape, but the diagonals then carry more of the load. Only the pull along rows and columns counts towards tearing. |
//! | Steps per second | 1200 at any frame rate | At 600 the solver does half the work, but grid spacing has more effect on when the cloth tears. |
//! | Strength | Adjust by eye | Higher values resist rips. Lower values let them spread more easily. Measured fabric strengths may give different results in the simulation. |
//!
//! A finer grid concentrates more load at the tip of a rip. If you change the
//! grid, try multiplying the strength by `sqrt(old_spacing / new_spacing)` to
//! keep the pull needed to start a rip roughly the same.
//!
//! In one test, a flat sheet 1 unit wide had a mass per unit area of 0.8 and a
//! cut in one edge, a quarter of the way across. The test measured the pull needed to extend that cut
//! on grids of 15 to 31 points per side. It used the strength adjustment above
//! and the suggested shear compliance. Each percentage shows how much the highest
//! pull exceeded the lowest across those grids and the indicated step rates.
//!
//! | Stretch compliance | 1200 to 2400 steps per second | 600 to 2400 steps per second |
//! |---|---|---|
//! | 3e-4 | 25% | 75% |
//! | 1e-3 | 8% | 29% |
//! | 3e-3 | 6% | 13% |
//!
//! Try the settings in your scene too. Wind, folds and collisions can cause
//! sudden peaks in the pull. This test did not include them.
//!
//! ### Read points of other invocations
//!
//! When reading another invocation's point, make sure it cannot change during the
//! read. Follow these rules even if you only need a few neighbours.
//!
//! - After `cloth_share_pins` returns, you can call `cloth_pinned` for any point. You
//!   can also call `cloth_normal` for any point until `cloth_relax_xpbd`. Neither
//!   needs an extra barrier, unless you have just changed cuts with
//!   `cloth_store_tears` or `cloth_puncture`. Then call `workgroupBarrier()` before
//!   any `cloth_normal`.
//! - Call `cloth_load` for other points only right after `cloth_share_pins` or
//!   `cloth_advance`. Then call `workgroupBarrier()` before any `cloth_predict`.
//! - Call `cloth_solved` for other points only right after `cloth_relax_xpbd`. Then call
//!   `workgroupBarrier()` before any `cloth_finish`.
//! - Read another invocation's pull with `cloth_pull` only after `cloth_relax_xpbd` and
//!   before the next `cloth_predict`. Call `workgroupBarrier()` after reading and before
//!   that `cloth_predict`.
//!
//! Every invocation must reach these barriers, including those that read nothing.
//!
//! ### Keep positions near the origin
//!
//! Store positions relative to a point near the sheet, such as a fixed corner. The distance
//! that a point moves in one short step is tiny, and is lost when its coordinates are
//! large. See `gale_physics::effects::rope` for how far is too far. For accurate pulls,
//! keep the origin much closer to the sheet, as the weight errors above illustrate.
//!
//! ### Step length and stretch
//!
//! Each step solves every link once, so tension travels only partway across the
//! sheet. A hanging sheet stretches more than the material settings predict. This
//! extra stretch increases with the number of points between the pins and the far
//! edge. Halving the step reduces it to about a quarter.
//!
//! The table estimates the extra stretch for rigid stretch links, soft shear and bend
//! links, points 0.1 apart and gravity of 9.8. Stiffer shear and bend links reduce
//! it.
//!
//! | Points from top to bottom | 600 steps per second | 1200 steps per second |
//! |---|---|---|
//! | 16 | 0.2% | 0.05% |
//! | 32 | 0.4% | 0.1% |
//!
//! Strong wind can stretch a sheet further than gravity alone. Increasing the spacing
//! between points reduces the percentage of extra stretch in proportion. At a spacing of 1
//! instead of 0.1, expect a tenth of the values above.
//!
//! The sails below range from 5 to 24 m wide. Each has 23 by 22 points, a stretch
//! compliance of 1e-6 and a mass per unit area of 0.8. A steady push of 12 times gravity
//! fills each sail.
//!
//! At 600 steps per second, half the links between neighbours along rows and columns
//! stretch by less than 1%. For each sail, 99% of those links stretch by less than the value
//! shown below. Each range runs from the largest sail to the smallest.
//!
//! | Sail | 600 steps per second | 1200 steps per second |
//! |---|---|---|
//! | Square, held along the top and at both lower corners | 3% to 7% | 1.3% to 3% |
//! | Triangular, held along one edge and at the opposite corner | 6% to 15% | 2.5% to 6% |
//!
//! A few links near a corner that supports part of the sail on its own stretch two to four
//! times as much as the table shows. Expect more stretch if you hold the sail tight and
//! flat or make the diagonal links softer.
//!
//! Diagonal links also resist stretching a little. For cloth that drapes freely, give them
//! a much larger compliance than the stretch links.
//!
//! ### Rules for calling
//!
//! The whole workgroup participates in `cloth_begin`, `cloth_begin_with`,
//! `cloth_share_pins`, `cloth_restart_pull`, `cloth_relax_xpbd`, `cloth_advance` and
//! `cloth_end`. Every invocation, even one with no points, must make these collective
//! calls in the same order with identical arguments except for its own `ctx`. Never put
//! a collective call inside a branch or loop whose condition varies across invocations.
//!
//! If you return early or skip collective calls when `cloth_ok` is false, take the cut,
//! both grid dimensions and the `ClothOptions` from constants, a uniform buffer or a read-only
//! storage buffer. Browsers reject the shader if any of these inputs comes from a
//! `read_write` buffer because they cannot verify that everyone takes the same branch.
//!
//! Each invocation can call the remaining functions independently. They ignore point
//! indices beyond the sheet.
//!
//! ### Memory
//!
//! Set `SCRATCH_SIZE` in 4-byte words when you create the pipeline. The default
//! of 4 words per invocation is often too small. Count the points in the grid,
//! then divide by 32 and round up to get the number of groups of points.
//!
//! - Reserve 6 words per point plus 1 per group in `workgroup::scratch`.
//!   The flat pattern needs no extra space.
//! - If `tears` is true, add 1 word per point.
//! - If `max_pins` is positive, add 1 word per group, 3 per reserved pin and
//!   1 for elapsed time. Count at most one reserved pin per point.
//!
//! A 23 by 22 grid has 506 points in 16 groups. It needs 3052 words, or 3144
//! with room to record forces at 25 pins and 3204 for 45 pins. Add 506 words
//! to any of these totals to allow tearing.
//!
//! WebGPU guarantees 16 KB of workgroup memory. After the allocator takes its
//! share, 4088 words remain if the shader uses no other workgroup memory. With
//! force recording off, that fits 677 points, or 581 if the sheet can tear.
//!
//! If the sheet does not fit, `cloth_ok` returns false. Use
//! `workgroup::scratch::scratch_report_exhaustion` to report how many more
//! words you need.
//!
//! The shader must support the WGSL feature `unrestricted_pointer_parameters`.

import gale_physics::constraints::distance::{PointPair_3d, distance_error_3d};
import gale_physics::dynamics::particle::ParticleState_3d;
import gale_physics::solvers::xpbd::xpbd_multiplier_change_f32;
import nibe_gpu::collections::bitset::{bitset_mask, bitset_test, bitset_word_count, bitset_word_index};
import nibe_gpu::curve::bezier_patch::{
    BilinearPatch_vec2f,
    bilinear_patch_derivative_u_vec2f,
    bilinear_patch_derivative_v_vec2f,
    bilinear_patch_point_vec2f
};
import nibe_gpu::geom::segment::segment_closest_parameters_3d;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import workgroup::arena::Allocation;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{scratch, scratch_acquire, scratch_release};

// Limit each grid dimension so the scratch word count cannot overflow.
const max_side = 4096u;

// Smallest sine of the angle between a row and a column that gives a usable normal.
const min_normal_sine = 1e-5;

// Until `cloth_share_pins`, the lowest bit of the x velocity marks a pin. Clearing
// this bit changes the original velocity by at most one unit in the last place.
const pin_mark = 1u;

/// The pattern of the cloth laid flat and unstretched. Start with `cloth_rectangle` or
/// `cloth_cut`, then set a bulge for each edge you want to curve.
///
/// Use any 2D coordinate system with the same length unit as your scene. The grid divides
/// each straight edge into equal intervals before applying the curves.
///
/// A bulge is a vector from the midpoint of the straight edge to the midpoint of the curved
/// edge. Zero keeps the edge straight. The curve is a parabola through the two corners and
/// the shifted midpoint. Its effect fades across the grid. Halfway to the opposite edge,
/// only an eighth of the shift remains.
public struct ClothCut {
    /// First point of the first row, where the first column begins.
    first_row_start: vec2f,
    /// Last point of the first row, where the last column begins.
    first_row_end: vec2f,
    /// First point of the last row, where the first column ends.
    last_row_start: vec2f,
    /// Last point of the last row, where the last column ends.
    last_row_end: vec2f,
    /// Offset to apply at the midpoint of the first row. Zero keeps it straight.
    first_row_bulge: vec2f,
    /// Offset to apply at the midpoint of the last row. Zero keeps it straight.
    last_row_bulge: vec2f,
    /// Offset to apply at the midpoint of the first column. Zero keeps it straight.
    first_column_bulge: vec2f,
    /// Offset to apply at the midpoint of the last column. Zero keeps it straight.
    last_column_bulge: vec2f,
}

/// Choose whether `cloth_begin_with` records forces at pins, allows tears or does both.
public struct ClothOptions {
    /// Number of pins to reserve space for when measuring forces with `cloth_pull`.
    /// Zero turns off recording. You can still pin any number of points.
    max_pins: u32,
    /// Set to true to let the cloth rip under load or to cut it with `cloth_store_tears`.
    tears: bool,
}

/// A sheet of cloth shared by one workgroup in scratch memory. Create it with
/// `cloth_begin` or use `cloth_begin_with` to record forces at pins or allow tears.
public struct Cloth {
    /// The scratch memory that holds the points. Its length is zero if the sheet could not
    /// be created.
    allocation: Allocation,
    /// Number of columns and rows, or zero if the sheet could not be created.
    size: vec2u,
    /// Half of scratch storage holding the positions (0 or 1). `cloth_advance` swaps
    /// the halves.
    front: u32,
    /// Flat pattern that determines link rest lengths and the area each point represents.
    cut: ClothCut,
    /// Maximum number of pins with force records. Zero disables recording.
    pull_room: u32,
    /// Whether the sheet can tear, even if all its links are still intact.
    tears: bool,
}

/// Sets the cloth's mass per unit area, how it deforms and when it tears.
/// Compliance measures how much a link yields under a given force. Use nonnegative
/// values. Zero makes the link rigid.
public struct ClothMaterial {
    /// Mass per square unit of cloth, for example kg/m² if lengths are in metres. Choose a
    /// positive value that gives every point a mass between 2^-60 and 2^60.
    mass_per_area: f32,
    /// Length that a link along a row or column gives per unit of force.
    stretch_compliance: f32,
    /// Length that a diagonal link gives per unit of force. Larger values let the cloth
    /// drape more easily.
    shear_compliance: f32,
    /// Change in length per unit of force for a link spanning two grid spacings.
    /// Larger values let the sheet fold more easily.
    bend_compliance: f32,
    /// Maximum pull per unit of cloth width, for example in N/m. Use a nonnegative
    /// value. Zero lets any positive pull break a stretch link with nonzero rest
    /// length. The solver ignores this setting when tearing is off.
    strength: f32,
}

/// Returns a rectangle with its first point at the origin. Pass the width along a row in
/// `size.x` and the height along a column in `size.y`. Both must be positive.
///
/// For at least two rows and two columns with points `spacing` apart, use
/// `vec2f(f32(columns - 1u), f32(rows - 1u)) * spacing`. A strip still needs a width to
/// determine its mass. Pass the strip's width in `size.y` for a single row or `size.x` for
/// a single column.
@must_use
public fn cloth_rectangle(size: vec2f) -> ClothCut {
    return cloth_cut(vec2f(0.0), vec2f(size.x, 0.0), vec2f(0.0, size.y), size);
}

/// Returns a flat pattern with straight edges. Pass the two ends of the first row, then the
/// two ends of the last row. Give each pair in order from the first column to the last.
///
/// The corners must enclose a positive area, even for a single row or column. Trace the
/// outline to check that it never crosses itself. At each corner, keep turning the same way
/// or continue straight ahead. The module introduction shows how to make a triangle.
///
/// Avoid very narrow angles. If a cell's area falls below about 1e-4 times the product of
/// two adjacent side lengths, rounding can reduce a point's mass to zero.
@must_use
public fn cloth_cut(
    first_row_start: vec2f,
    first_row_end: vec2f,
    last_row_start: vec2f,
    last_row_end: vec2f,
) -> ClothCut {
    let straight = vec2f(0.0);
    return ClothCut(
        first_row_start,
        first_row_end,
        last_row_start,
        last_row_end,
        straight,
        straight,
        straight,
        straight,
    );
}

/// Creates a grid of `columns` by `rows` points in workgroup scratch memory.
/// The pattern `cut` gives the sheet its shape when laid flat without stretching.
/// Use `cloth_begin_with` to measure forces at pins or let the sheet tear.
///
/// Every invocation in the workgroup must call this collective with the same grid
/// dimensions and pattern. Each dimension must be from 1 to 4096 inclusive.
/// Invalid dimensions make `cloth_ok` return false without reporting a memory
/// shortage. Check `cloth_ok` before using the results and call `cloth_end` even
/// if creation failed.
@must_use
public fn cloth_begin(columns: u32, rows: u32, cut: ClothCut, ctx: WorkgroupContext) -> Cloth {
    return cloth_begin_with(columns, rows, cut, ClothOptions(0u, false), ctx);
}

/// Creates a sheet like `cloth_begin` with optional force recording and tearing.
/// Every invocation in the workgroup must pass the same dimensions, pattern and
/// `options` to this collective.
///
/// Set `max_pins` to the largest number of points you plan to pin. Read each
/// force with `cloth_pull`. If you pin more points, `cloth_pull_ok` returns false
/// and only the first `max_pins` pins in point order have force records.
///
/// Set `tears` to true to let the sheet rip. Save each point's cuts with
/// `cloth_tears` and restore them next frame with `cloth_store_tears`.
///
/// `ClothOptions(0u, false)` uses the same memory as `cloth_begin`. See the
/// module's Memory section for the extra space each option needs.
@must_use
public fn cloth_begin_with(
    columns: u32,
    rows: u32,
    cut: ClothCut,
    options: ClothOptions,
    ctx: WorkgroupContext,
) -> Cloth {
    // A zero-word request rejects invalid dimensions without counting a memory shortage.
    let valid = columns >= 1u && columns <= max_side && rows >= 1u && rows <= max_side;
    let count = select(0u, columns * rows, valid);

    // Reserve at most one force record per point. Include the pin counts and elapsed
    // time only when there are records.
    let pull_room = min(options.max_pins, count);
    let pull_words = select(0u, bitset_word_count(count) + 3u * pull_room + 1u, pull_room > 0u);
    let tear_words = select(0u, count, options.tears);
    let allocation = scratch_acquire(6u * count + tear_words + bitset_word_count(count) + pull_words, ctx);
    let created = allocation.length > 0u;
    return Cloth(
        allocation,
        select(vec2u(0u), vec2u(columns, rows), created),
        0u,
        cut,
        select(0u, pull_room, created),
        options.tears,
    );
}

/// Returns whether the sheet was created. All invocations receive the same answer. If it is
/// false, the other functions do nothing, and those that return a point return zero.
@must_use
public fn cloth_ok(cloth: Cloth) -> bool {
    return cloth.allocation.length > 0u;
}

/// Returns the number of points, or zero if the sheet could not be created.
@must_use
public fn cloth_count(cloth: Cloth) -> u32 {
    return cloth.size.x * cloth.size.y;
}

/// Returns the point's 2D position on the unstretched sheet in the coordinates of its
/// `ClothCut`. Use it to set the initial positions or map a texture onto the cloth.
///
/// A single row follows the cut's first row edge. A single column follows its first column
/// edge. Points past the end of the sheet return zero.
@must_use
public fn cloth_flat_position(cloth: Cloth, point: u32) -> vec2f {
    if point >= cloth_count(cloth) {
        return vec2f(0.0);
    }
    let cut = cloth.cut;
    let at = vec2f(vec2u(point % cloth.size.x, point / cloth.size.x)) * grid_step(cloth);
    return bilinear_patch_point_vec2f(straight_patch(cut), at) + bulge_at(cut, at);
}

/// Returns the mass the solver uses for this point, or zero for a point past the end of the
/// sheet. Divide the force on a point by its mass to get its acceleration.
///
/// Multiply the average area of the flat grid cells touching the point by
/// `material.mass_per_area` to get its mass. Near curved edges the area is approximate. On
/// a grid of 23 by 22 points, the error is within about 0.5% for a bulge of a tenth of the
/// sheet and 2% for a bulge of a quarter.
///
/// Edge points get a full cell's share of mass, as if the cloth had a hem. With at least
/// two rows and two columns, the total mass exceeds that of the flat sheet by a factor of
/// about `columns / (columns - 1) * rows / (rows - 1)`.
///
/// For a single row, each point represents the full height of the cut. For a single column,
/// each represents the full width.
@must_use
public fn cloth_mass(cloth: Cloth, material: ClothMaterial, point: u32) -> f32 {
    if point >= cloth_count(cloth) {
        return 0.0;
    }
    return material.mass_per_area * point_area(cloth, point);
}

/// Sets a point's initial position, velocity and pin setting. Have one invocation
/// store each point before the workgroup calls `cloth_share_pins`. An index past
/// the end of the sheet has no effect.
///
/// Set `pinned` to true to hold the point in place. Supply the support's velocity,
/// or zero for a fixed support. Use `cloth_move_pin` to move it during a step.
/// The lowest bit of the x velocity may change.
///
/// This clears the cuts stored at this point. To keep an existing rip, call
/// `cloth_store_tears` for the same point afterwards.
public fn cloth_store(cloth: Cloth, point: u32, state: ParticleState_3d, pinned: bool) {
    if point < cloth_count(cloth) {
        let velocity = bitcast<vec3u>(state.velocity);
        let marked = (velocity.x & ~pin_mark) | select(0u, pin_mark, pinned);
        store_words(position_start(cloth, point), bitcast<vec3u>(state.position));
        store_words(other_start(cloth, point), vec3u(marked, velocity.yz));
        cloth_store_tears(cloth, point, 0u);
    }
}

/// Replaces the cuts stored at `point`. Pass the value saved by `cloth_tears`,
/// or zero to restore both links. To make a cut, set bit 0 for the link to the
/// next column and bit 1 for the link to the next row. Set both to cut both
/// links. Bits 8 to 15 store the strength multiplier set by `cloth_tears_reinforced`.
/// Leave them zero for normal strength. Leave all unused bits zero.
///
/// Use the same invocation that called `cloth_store` and restore the cuts after
/// that call. You can also change cuts between steps before `cloth_relax_xpbd`.
/// Separate writes and other invocations' reads or writes to the same point with
/// a workgroup barrier.
///
/// Does nothing if tearing is off or `point` is past the end of the sheet.
public fn cloth_store_tears(cloth: Cloth, point: u32, tears: u32) {
    if cloth.tears && point < cloth_count(cloth) {
        scratch[tears_start(cloth) + point] = tears;
    }
}

/// Returns the cuts stored at `point`. Bit 0 marks a cut towards the next column
/// and bit 1 a cut towards the next row. The value also holds any strength set with
/// `cloth_tears_reinforced`, so compare single bits, not the whole value. Save it with the point's motion
/// and pass it to `cloth_store_tears` next frame. The result is zero if tearing
/// is off or `point` is past the end of the sheet.
///
/// After `cloth_share_pins` or `cloth_relax_xpbd`, you can read any point's cuts.
/// If you edit them with `cloth_store_tears`, have every invocation call
/// `workgroupBarrier()` between the edit and a read of that point by another
/// invocation, whichever comes first.
@must_use
public fn cloth_tears(cloth: Cloth, point: u32) -> u32 {
    if !cloth.tears || point >= cloth_count(cloth) {
        return 0u;
    }
    return scratch[tears_start(cloth) + point];
}

/// Returns `tears` with a new strength multiplier for this point. Existing cuts
/// stay open. Pass the result to `cloth_store_tears` to apply the change.
///
/// A `scale` of 2 doubles `ClothMaterial.strength` at the point. Use 0.5 for a
/// weak spot with half the usual strength. Each link uses the smaller multiplier
/// at its two ends. To reinforce a hem, strengthen every point in the last two
/// columns so the links between them have two strong ends.
///
/// The multiplier rounds to the nearest 1/16 and stays between 1/16 and 255/16
/// (about 15.9). Passing 0 gives the minimum. If no multiplier has been stored,
/// the point uses 1.
@must_use
public fn cloth_tears_reinforced(tears: u32, scale: f32) -> u32 {
    let sixteenths = u32(clamp(round(16.0 * scale), 1.0, 255.0));
    return insertBits(tears, sixteenths, 8u, 8u);
}

/// Cuts each link from `point` to the next column or row that a moving ball touches.
/// The ball can cut several layers of folded cloth, even at reinforced points.
/// Existing cuts and strength settings stay in place.
///
/// The ball's centre travels in a straight line from `start` to `end`. Use the same
/// position for both to cut with a stationary ball. Use the sheet's coordinates
/// and measure `radius` in the same units as its positions. A small ball can slip
/// between links. Try a radius of at least half the spacing between points.
///
/// Right after `cloth_share_pins` or `cloth_advance`, have each invocation call
/// `cloth_puncture` for every point it stored. Then have all invocations call
/// `workgroupBarrier()` before using the sheet again. In particular, `cloth_normal`
/// reads cuts that other invocations may have just made.
///
/// The call has no effect if tearing is off or `point` is past the end of the sheet.
/// Nonzero coordinate differences among the path and link endpoints must have
/// magnitudes from 2^-31 to 2^30. Rounding can cause a missed cut when the path
/// runs nearly parallel to a link.
public fn cloth_puncture(cloth: Cloth, point: u32, start: vec3f, end: vec3f, radius: f32) {
    if !cloth.tears || point >= cloth_count(cloth) {
        return;
    }
    let place = vec2u(point % cloth.size.x, point / cloth.size.x);
    let here = position_at(cloth, place);
    var tears = cloth_tears(cloth, point);

    // Test each link at its closest approach to the ball's path.
    for (var side = 0u; side < 2u; side++) {
        let down = side == 1u;
        let next = place + select(vec2u(1u, 0u), vec2u(0u, 1u), down);
        if any(next >= cloth.size) {
            continue;
        }
        let there = position_at(cloth, next);
        let nearest = segment_closest_parameters_3d(start, end, here, there);
        let gap = distance(mix(start, end, nearest.x), mix(here, there, nearest.y));
        tears |= select(0u, cut_mark(down), gap <= radius);
    }
    cloth_store_tears(cloth, point, tears);
}

/// Returns four flags you can use to draw a rip through a grid cell. A true flag
/// means the corresponding side is cut.
///
/// With columns increasing to the right and rows increasing downwards, pass the
/// values saved by `cloth_tears` at the top left (`corner`), top right (`right`)
/// and bottom left (`below`). The flags run clockwise from the top.
///
/// - `x` marks the top side.
/// - `y` marks the right side.
/// - `z` marks the bottom side.
/// - `w` marks the left side.
@must_use
public fn cloth_cell_cuts(corner: u32, right: u32, below: u32) -> vec4<bool> {
    let across = cut_mark(false);
    let down = cut_mark(true);
    return (vec4u(corner, right, below, corner) & vec4u(across, down, across, down)) != vec4u(0u);
}

/// Shares the pin settings across the workgroup. Call this collective once after
/// storing every point and before any other use of the sheet. It waits for all
/// invocations before and after sharing the settings.
public fn cloth_share_pins(cloth: Cloth, ctx: WorkgroupContext) {
    let count = cloth_count(cloth);
    workgroupBarrier();

    // Pack up to 32 pin flags into each word, one bit per point.
    for (var word = ctx.index; word < bitset_word_count(count); word += WORKGROUP_SIZE) {
        var bits = 0u;
        for (var bit = 0u; bit < 32u && word * 32u + bit < count; bit++) {
            let marked = (scratch[other_start(cloth, word * 32u + bit)] & pin_mark) != 0u;
            bits |= select(0u, bitset_mask(bit), marked);
        }
        scratch[pin_bits_start(cloth) + word] = bits;
    }
    workgroupBarrier();

    // Once every invocation has read the flags, clear them from the x velocities.
    for (var point = ctx.index; point < count; point += WORKGROUP_SIZE) {
        scratch[other_start(cloth, point)] &= ~pin_mark;
    }

    // The number of pins in earlier words gives the first record index for this word.
    if cloth.pull_room > 0u && ctx.index == 0u {
        var pins = 0u;
        for (var word = 0u; word < bitset_word_count(count); word++) {
            scratch[pin_ranks_start(cloth) + word] = pins;
            pins += countOneBits(scratch[pin_bits_start(cloth) + word]);
        }
    }
    clear_pull(cloth, ctx);
    workgroupBarrier();
}

/// Returns whether a point is pinned, or false for a point past the end of the sheet.
@must_use
public fn cloth_pinned(cloth: Cloth, point: u32) -> bool {
    let count = cloth_count(cloth);
    if point >= count {
        return false;
    }
    return bitset_test(scratch[bitset_word_index(pin_bits_start(cloth), point)], point);
}

/// Returns a point's position and velocity at the start of the current step, or zero for a
/// point past the end of the sheet.
///
/// Read the velocity before `cloth_predict` overwrites it. The position remains
/// available until `cloth_finish`. See the module introduction before reading another
/// invocation's point.
@must_use
public fn cloth_load(cloth: Cloth, point: u32) -> ParticleState_3d {
    if point >= cloth_count(cloth) {
        return ParticleState_3d(vec3f(0.0), vec3f(0.0));
    }
    return ParticleState_3d(load_vector(position_start(cloth, point)), load_vector(other_start(cloth, point)));
}

/// Returns a unit vector perpendicular to the sheet at the start of the step. Its
/// direction is the cross product of the direction of increasing column number with
/// the direction of increasing row number.
///
/// The result is zero where the sheet has collapsed so far that its row and column run
/// along the same line, within about 0.0006 degrees, or where neighbours are closer than
/// about 4.4e-16. It is also zero if the sheet has only one row or column, and for a point
/// past its end. Call it before `cloth_relax_xpbd`.
///
/// A cut acts like an edge. Only neighbours still connected to the point
/// contribute to its normal. The result is zero if no neighbour remains along
/// the row or along the column. After editing cuts, have every invocation call
/// `workgroupBarrier()` before reading normals.
///
/// On a triangular sheet, the last row and last column follow the same edge
/// where they meet. The normal at that corner can be zero or point the wrong
/// way. The next point along each edge of the grid can also give an unreliable
/// normal. For a better estimate, move one row and one column in from the corner
/// and use the normal there.
@must_use
public fn cloth_normal(cloth: Cloth, point: u32) -> vec3f {
    if point >= cloth_count(cloth) {
        return vec3f(0.0);
    }

    // Use the point itself in place of a neighbour beyond an edge or cut.
    // With neither neighbour connected, the difference along that axis is zero.
    let place = vec2u(point % cloth.size.x, point / cloth.size.x);
    var low = max(place, vec2u(1u)) - 1u;
    var high = min(place + 1u, cloth.size - 1u);
    if cloth.tears {
        let cut_before = vec2(
            side_is_cut(cloth, vec2u(low.x, place.y), false),
            side_is_cut(cloth, vec2u(place.x, low.y), true),
        );
        let cut_after = vec2(side_is_cut(cloth, place, false), side_is_cut(cloth, place, true));
        low = select(low, place, cut_before);
        high = select(high, place, cut_after);
    }
    let along_row = position_at(cloth, vec2u(high.x, place.y)) - position_at(cloth, vec2u(low.x, place.y));
    let along_column = position_at(cloth, vec2u(place.x, high.y)) - position_at(cloth, vec2u(place.x, low.y));

    // Normalize both directions so grid spacing does not affect the result. The cross
    // product's length is then the sine of the angle. Below the threshold, rounding
    // dominates.
    let normal = cross(normalize_or_zero_vec3f(along_row), normalize_or_zero_vec3f(along_column));
    let sine = length(normal);
    if sine < min_normal_sine {
        return vec3f(0.0);
    }
    return normal / sine;
}

/// Predicts a point's position before the links act. Call once per point before each
/// `cloth_relax_xpbd`. Read the velocity with `cloth_load` first if you need it, because
/// this call overwrites it.
///
/// For every point, pass the velocity it would have at the end of the step under wind,
/// gravity and drag if it were free. A pinned point stays in place, but this velocity
/// tells the solver how much force its share of the cloth exerts on the support.
///
/// Use the same positive step duration `dt`, in seconds, here and in `cloth_relax_xpbd`.
public fn cloth_predict(cloth: Cloth, point: u32, velocity: vec3f, dt: f32) {
    if point >= cloth_count(cloth) {
        return;
    }
    let position = load_vector(position_start(cloth, point));
    if !cloth_pinned(cloth, point) {
        store_words(other_start(cloth, point), bitcast<vec3u>(position + velocity * dt));
        return;
    }

    // Assume the support stops the point and takes all its momentum. If the pin moves,
    // `cloth_move_pin` subtracts the momentum the point keeps.
    store_words(other_start(cloth, point), bitcast<vec3u>(position));
    if cloth.pull_room > 0u {
        add_pull(cloth, point, velocity * point_area(cloth, point));
    }
}

/// Sets a pin's position for the end of this step so the cloth follows its support.
/// Free points and indices beyond the sheet have no effect.
///
/// Call at most once per point per step, after `cloth_predict` for that point and before
/// `cloth_relax_xpbd`. Use the same `dt` for all three calls. Have the invocation that
/// predicted the point move it. If a different invocation moves it, every invocation
/// must call `workgroupBarrier()` between prediction and movement.
///
/// Move the pin evenly over the frame's steps to avoid jerking the cloth.
public fn cloth_move_pin(cloth: Cloth, point: u32, position: vec3f, dt: f32) {
    if !cloth_pinned(cloth, point) {
        return;
    }
    store_words(other_start(cloth, point), bitcast<vec3u>(position));
    if cloth.pull_room > 0u {
        let velocity = (position - load_vector(position_start(cloth, point))) / dt;
        add_pull(cloth, point, -velocity * point_area(cloth, point));
    }
}

/// Adjusts the predicted positions to bring links back towards their rest lengths.
/// Call this collective once per step after `cloth_predict`. Read the result with
/// `cloth_solved`.
///
/// `dt` is the length of the step in seconds and must be positive. The limits in
/// `gale_physics::solvers::xpbd` apply. Points of a link closer than about 4.4e-16 have no
/// direction to be pushed apart in, so that link does nothing.
///
/// When tearing is enabled, a link between neighbours in a row or column breaks
/// if its pull per unit of width exceeds `material.strength`, multiplied by any
/// scale set with `cloth_tears_reinforced`. It still pulls in the step when it breaks. Later steps skip it until you restore it with
/// `cloth_store_tears`. Keep the force, force times rest length and strength
/// times the area per point within the finite range of `f32`.
///
/// Waits for all invocations before and after solving.
public fn cloth_relax_xpbd(cloth: Cloth, material: ClothMaterial, dt: f32, ctx: WorkgroupContext) {
    workgroupBarrier();
    if cloth.pull_room > 0u && ctx.index == 0u {
        let time = pull_time_index(cloth);
        scratch[time] = bitcast<u32>(bitcast<f32>(scratch[time]) + dt);
    }
    relax_links(cloth, LinkSet(false, 1u, 0u, material.stretch_compliance), material, dt, ctx);
    relax_links(cloth, LinkSet(true, 1u, 0u, material.stretch_compliance), material, dt, ctx);
    relax_links(cloth, LinkSet(false, 1u, 1u, material.shear_compliance), material, dt, ctx);
    relax_links(cloth, LinkSet(false, 1u, 2u, material.shear_compliance), material, dt, ctx);
    relax_links(cloth, LinkSet(false, 2u, 0u, material.bend_compliance), material, dt, ctx);
    relax_links(cloth, LinkSet(true, 2u, 0u, material.bend_compliance), material, dt, ctx);
}

/// Returns where `cloth_relax_xpbd` moved a point, or zero for a point past the end of the
/// sheet. Call it before `cloth_finish`. The module introduction explains how to read
/// points of other invocations.
@must_use
public fn cloth_solved(cloth: Cloth, point: u32) -> vec3f {
    if point >= cloth_count(cloth) {
        return vec3f(0.0);
    }
    return load_vector(other_start(cloth, point));
}

/// Returns true when pull recording is enabled and every pin has a record. Check this
/// after `cloth_share_pins`. Any of the following gives false.
///
/// - The number of pinned points exceeds `max_pins`.
/// - Force recording is off because you used `cloth_begin` or set `max_pins` to zero.
/// - Sheet creation failed.
///
/// Never use this result to skip collective calls. Browsers cannot verify that the result
/// is the same for every invocation.
@must_use
public fn cloth_pull_ok(cloth: Cloth) -> bool {
    if cloth.pull_room == 0u {
        return false;
    }
    let last = bitset_word_count(cloth_count(cloth)) - 1u;
    let pins = scratch[pin_ranks_start(cloth) + last] + countOneBits(scratch[pin_bits_start(cloth) + last]);
    return pins <= cloth.pull_room;
}

/// Returns the average force the cloth exerts on the support at this pin. The average
/// covers the time since `cloth_share_pins` or the most recent `cloth_restart_pull`.
/// The force uses the axes of the stored positions and is in newtons if you use metres
/// and kilograms.
///
/// Pass the same `material` you used for the solve. Read any point after
/// `cloth_relax_xpbd` and before the next `cloth_predict`. If you read another
/// invocation's point, every invocation must call `workgroupBarrier()` after those
/// reads and before that `cloth_predict`.
///
/// The result is zero before the first step, for a free point, when recording is off
/// or when there is no room for this pin. Use `cloth_pull_ok` to check that recording
/// covers every pin.
///
/// The support feels three contributions at this pin.
///
/// - Links to free points pull on the pin.
/// - Wind and gravity act on the pin's share of the cloth.
/// - Changing the velocity of that share pushes back on the support.
///
/// Count the cloth's weight only once. For a stationary sheet touching only its
/// supports, the pulls sum to the weight and wind force supplied
/// through `cloth_predict`, subject to the rounding errors in the module introduction.
///
/// A link between two pins contributes no force even when stretched. This leaves the
/// total load unchanged if one body holds both pins. If different bodies hold adjacent
/// pins, use a rope or joint to transmit forces between those bodies.
///
/// Average over all steps between exchanges with the support, for example one frame.
/// Rounding in one step can change a moving pin's force by several newtons per kilogram
/// of cloth at that pin. At 1200 steps per second and 10 m from the origin, averaging
/// over a 20-step frame reduces this error to less than 0.1 newtons per kilogram.
/// Restart the average at least once every 100,000 steps to limit accumulated rounding.
///
/// Keep both quantities below 2^120 for each pin.
///
/// - The sum over the averaged steps of the pin's share of cloth area times its velocity.
/// - The average force times the averaging duration divided by the mass per unit area.
@must_use
public fn cloth_pull(cloth: Cloth, material: ClothMaterial, point: u32) -> vec3f {
    if cloth.pull_room == 0u || !cloth_pinned(cloth, point) {
        return vec3f(0.0);
    }
    let record = pull_index(cloth, point);
    let time = bitcast<f32>(scratch[pull_time_index(cloth)]);
    if record >= cloth.pull_room || time <= 0.0 {
        return vec3f(0.0);
    }
    return load_vector(pulls_start(cloth) + 3u * record) * (material.mass_per_area / time);
}

/// Starts a new averaging period for `cloth_pull`, discarding all earlier steps. A new
/// sheet already starts with an empty average. Call this collective after `cloth_advance`
/// and before the next `cloth_predict`. It waits for all invocations before and after
/// clearing the records.
public fn cloth_restart_pull(cloth: Cloth, ctx: WorkgroupContext) {
    workgroupBarrier();
    clear_pull(cloth, ctx);
    workgroupBarrier();
}

/// Stores a point's final position and velocity for this step. After `cloth_relax_xpbd`,
/// finish every point before calling `cloth_advance`.
///
/// Supply the actual velocity even for a pin and save it for the next frame. Giving a
/// moving pin zero velocity makes its next pull inaccurate.
///
/// Wait until `cloth_advance` returns before reading a finished point again. Earlier
/// calls to `cloth_load` or `cloth_solved` can return incorrect values.
public fn cloth_finish(cloth: Cloth, point: u32, state: ParticleState_3d) {
    // Write each value where the next step expects it, after the halves have swapped.
    if point < cloth_count(cloth) {
        store_words(other_start(cloth, point), bitcast<vec3u>(state.position));
        store_words(position_start(cloth, point), bitcast<vec3u>(state.velocity));
    }
}

/// Ends the step and returns the sheet for the next step. Call this collective after
/// `cloth_finish`. Use only the returned sheet from then on.
///
/// Waits for all invocations, so every point can be read afterwards.
@must_use
public fn cloth_advance(cloth: Cloth) -> Cloth {
    workgroupBarrier();
    return Cloth(cloth.allocation, cloth.size, 1u - cloth.front, cloth.cut, cloth.pull_room, cloth.tears);
}

/// Frees the sheet's scratch memory. Match each `cloth_begin` or `cloth_begin_with`
/// with one call to this collective, even when `cloth_ok` returns false.
///
/// Release any later allocations from the stack end of `workgroup::scratch` first.
/// Otherwise the sheet keeps its reservation.
public fn cloth_end(cloth: Cloth, ctx: WorkgroupContext) {
    // Releasing a failed allocation has no effect.
    _ = scratch_release(cloth.allocation, ctx);
}

// Links with the same direction and span in the grid.
struct LinkSet {
    // Whether the links lead from row to row instead of from column to column.
    down: bool,
    // How many columns or rows each link spans, 1 or 2.
    reach: u32,
    // 0 for straight links. For diagonal ones, 1 if the row grows with the column and 2 if
    // it shrinks.
    slope: u32,
    compliance: f32,
}

// Solve the links in two passes so that no two invocations update the same point at once.
// Alternate groups of `reach` consecutive starting points between passes. A barrier after
// each pass makes the updated positions available to the next pass.
fn relax_links(cloth: Cloth, links: LinkSet, material: ClothMaterial, dt: f32, ctx: WorkgroupContext) {
    let density = material.mass_per_area;
    let breakable = cloth.tears && links.reach == 1u && links.slope == 0u;

    // Count points along each row or column. Diagonal links span two adjacent rows,
    // so there is one fewer line of starting points.
    let along = select(cloth.size.x, cloth.size.y, links.down);
    let across = select(cloth.size.y, cloth.size.x, links.down);
    let lines = max(across, 1u) - min(links.slope, 1u);
    let period = 2u * links.reach;

    // On a uniform grid, every link in this set has the same rest length and every point
    // has the same mass.
    let even = evenly_spaced(cloth.cut);
    let near_end = vec2u(0u, select(0u, 1u, links.slope == 2u));
    let far_end = vec2u(links.reach, select(0u, 1u, links.slope == 1u));
    let even_length = flat_distance(cloth, select(near_end, near_end.yx, links.down), select(far_end, far_end.yx, links.down));
    let even_inverse_mass = 1.0 / (density * cell_area(cloth, vec2u(0u)));

    for (var half = 0u; half < 2u; half++) {
        // Divide this pass's links among invocations, counting from the first link on each
        // line.
        let first = half * links.reach;
        let room = max(along, first + links.reach) - first - links.reach;
        let per_line = room / period * links.reach + min(room % period, links.reach);
        for (var link = ctx.index; link < per_line * lines; link += WORKGROUP_SIZE) {
            let step = link % per_line;
            let line = link / per_line;
            let start = first + step / links.reach * period + step % links.reach;

            // Swap the coordinates for vertical links so the same indexing works in both
            // directions.
            let near = vec2u(start, line) + near_end;
            let far = vec2u(start, line) + far_end;
            let a = select(near, near.yx, links.down);
            let b = select(far, far.yx, links.down);
            if cloth.tears && link_is_cut(cloth, links, a, b) {
                continue;
            }
            var rest_length = even_length;
            var inverse_masses = vec2f(even_inverse_mass);
            if !even {
                rest_length = flat_distance(cloth, a, b);
                inverse_masses = 1.0 / (density * vec2f(cell_area(cloth, a), cell_area(cloth, b)));
            }
            let tension = relax_link(cloth, a, b, rest_length, inverse_masses, density, links.compliance, dt);

            // Estimate the strip's width by dividing the mean area at the two ends
            // by the unstretched length. Multiply through by that length to avoid
            // dividing by zero. A link of zero rest length stays intact.
            if breakable {
                let area = 0.5 * (cell_area(cloth, a) + cell_area(cloth, b));
                let strength = material.strength * min(strength_scale(cloth, a), strength_scale(cloth, b));
                if tension * rest_length > strength * area {
                    // Only this link starts at `a` in this pass. Other invocations
                    // can read its cut bits after the barrier.
                    scratch[tears_start(cloth) + a.x + a.y * cloth.size.x] |= cut_mark(links.down);
                }
            }
        }
        workgroupBarrier();
    }
}

// Selects the cut bit for the next row if `down` is true, otherwise the next column.
fn cut_mark(down: bool) -> u32 {
    return select(1u, 2u, down);
}

// Decode the multiplier in sixteenths. A zero field means normal strength (1).
fn strength_scale(cloth: Cloth, place: vec2u) -> f32 {
    let sixteenths = extractBits(cloth_tears(cloth, place.x + place.y * cloth.size.x), 8u, 8u);
    return select(f32(sixteenths) / 16.0, 1.0, sixteenths == 0u);
}

// Checks the cut bit at `place` for the link one row down or one column across.
fn side_is_cut(cloth: Cloth, place: vec2u, down: bool) -> bool {
    return (cloth_tears(cloth, place.x + place.y * cloth.size.x) & cut_mark(down)) != 0u;
}

// Returns whether a cut prevents the link from `a` to `b` from carrying force.
fn link_is_cut(cloth: Cloth, links: LinkSet, a: vec2u, b: vec2u) -> bool {
    // Both diagonals need all four sides intact. Start at the top left corner.
    if links.slope != 0u {
        let corner = min(a, b);
        return side_is_cut(cloth, corner, false)
            || side_is_cut(cloth, corner, true)
            || side_is_cut(cloth, corner + vec2u(1u, 0u), true)
            || side_is_cut(cloth, corner + vec2u(0u, 1u), false);
    }

    // Check the first side, then the side starting halfway along a bending link.
    if side_is_cut(cloth, a, links.down) {
        return true;
    }
    return links.reach == 2u && side_is_cut(cloth, (a + b) / 2u, links.down);
}

// Moves the ends towards their unstretched separation. A pin has zero inverse
// mass, so it stays put. Use the mass per unit area, `density`, to record its pull.
// The returned force is positive in tension, negative in compression and zero
// when both ends are pinned.
fn relax_link(
    cloth: Cloth,
    a: vec2u,
    b: vec2u,
    rest_length: f32,
    inverse_masses: vec2f,
    density: f32,
    compliance: f32,
    dt: f32,
) -> f32 {
    let first = a.x + a.y * cloth.size.x;
    let second = b.x + b.y * cloth.size.x;
    let pinned = vec2(cloth_pinned(cloth, first), cloth_pinned(cloth, second));
    let points = PointPair_3d(load_vector(other_start(cloth, first)), load_vector(other_start(cloth, second)));
    let weights = select(inverse_masses, vec2f(0.0), pinned);
    let error = distance_error_3d(points, rest_length);
    let change = xpbd_multiplier_change_f32(error.value, weights.x + weights.y, compliance, 0.0, dt);

    // `movement` has units of mass times distance. Divide by `dt` for the impulse on
    // `second` and reverse the sign for `first`.
    let movement = error.direction * change;
    store_words(other_start(cloth, first), bitcast<vec3u>(points.a - movement * weights.x));
    store_words(other_start(cloth, second), bitcast<vec3u>(points.b + movement * weights.y));
    if cloth.pull_room > 0u && (pinned.x || pinned.y) {
        let push = movement / (dt * density);
        if pinned.x {
            add_pull(cloth, first, -push);
        }
        if pinned.y {
            add_pull(cloth, second, push);
        }
    }
    return -change / (dt * dt);
}

// Add impulse (force times time) divided by mass per unit area to the pin's record.
// `cloth_pull` restores the mass factor so `cloth_predict` needs no material.
// Only one invocation writes a given record at a time during prediction and pin motion.
// During each solver pass, at most one link touches the pin.
fn add_pull(cloth: Cloth, point: u32, amount: vec3f) {
    if cloth.pull_room == 0u {
        return;
    }
    let record = pull_index(cloth, point);
    if record < cloth.pull_room {
        let start = pulls_start(cloth) + 3u * record;
        store_words(start, bitcast<vec3u>(load_vector(start) + amount));
    }
}

// Zero the pull records and elapsed time. The caller supplies the barriers.
fn clear_pull(cloth: Cloth, ctx: WorkgroupContext) {
    if cloth.pull_room > 0u {
        for (var word = ctx.index; word <= 3u * cloth.pull_room; word += WORKGROUP_SIZE) {
            scratch[pulls_start(cloth) + word] = 0u;
        }
    }
}

// Find this pin's record by counting earlier pins in previous words and in this word.
fn pull_index(cloth: Cloth, point: u32) -> u32 {
    let word = point / 32u;
    let before = scratch[pin_bits_start(cloth) + word] & (bitset_mask(point) - 1u);
    return scratch[pin_ranks_start(cloth) + word] + countOneBits(before);
}

// The coordinates in `at` run from 0 to 1 across and down the grid. At each `at.x`, blend
// the first and last rows according to `at.y`, then add the shift from the curved edges.

// Returns the change in `at` per column and per row. A dimension with one point uses a step
// of 1 for area calculations. Its only point has index 0, so its coordinate stays at 0.
fn grid_step(cloth: Cloth) -> vec2f {
    return 1.0 / vec2f(max(cloth.size, vec2u(2u)) - 1u);
}

// Returns true if any edge has a nonzero bulge.
fn curved(cut: ClothCut) -> bool {
    return any(vec4f(cut.first_row_bulge, cut.last_row_bulge) != vec4f(0.0))
        || any(vec4f(cut.first_column_bulge, cut.last_column_bulge) != vec4f(0.0));
}

// Checks whether all cells have the same shape and size. Compare both pairs of opposite
// edges because rounding can hide a difference in one pair.
fn evenly_spaced(cut: ClothCut) -> bool {
    return all(cut.first_row_end - cut.first_row_start == cut.last_row_end - cut.last_row_start)
        && all(cut.last_row_start - cut.first_row_start == cut.last_row_end - cut.first_row_end)
        && !curved(cut);
}

// Returns the patch formed by joining the four corners with straight edges.
fn straight_patch(cut: ClothCut) -> BilinearPatch_vec2f {
    return BilinearPatch_vec2f(cut.first_row_start, cut.first_row_end, cut.last_row_start, cut.last_row_end);
}

// Returns the combined shift at `at` from all four edges. Each bulge peaks at the edge's
// midpoint and fades with the cube of the remaining fraction of the grid.
fn bulge_at(cut: ClothCut, at: vec2f) -> vec2f {
    let near = (1.0 - at) * (1.0 - at) * (1.0 - at);
    let far = at * at * at;
    let arch = 4.0 * at * (1.0 - at);
    return arch.x * (near.y * cut.first_row_bulge + far.y * cut.last_row_bulge)
        + arch.y * (near.x * cut.first_column_bulge + far.x * cut.last_column_bulge);
}

// Returns the rest length of the link between grid points `a` and `b`.
fn flat_distance(cloth: Cloth, a: vec2u, b: vec2u) -> f32 {
    // Subtracting nearby positions can lose precision. For the straight patch, the slope
    // along the line from `a` to `b` varies linearly, so its midpoint value gives the exact
    // average slope. Add the difference in edge offsets separately.
    let cut = cloth.cut;
    let step = grid_step(cloth);
    let halfway = 0.5 * vec2f(a + b) * step;
    let change = (vec2f(b) - vec2f(a)) * step;
    let slope_x = bilinear_patch_derivative_u_vec2f(straight_patch(cut), halfway);
    let slope_y = bilinear_patch_derivative_v_vec2f(straight_patch(cut), halfway);
    var offset = change.x * slope_x + change.y * slope_y;
    if curved(cut) {
        offset += bulge_at(cut, vec2f(b) * step) - bulge_at(cut, vec2f(a) * step);
    }
    return length(offset);
}

// Returns the mean area of the flat cells touching `place`. For curved edges this is an
// estimate.
fn cell_area(cloth: Cloth, place: vec2u) -> f32 {
    // Sample both slopes at the centre of the surrounding cells. This is the point itself
    // in the interior. At a boundary, move half a cell inwards from each edge that meets
    // the point.
    let cut = cloth.cut;
    let step = grid_step(cloth);
    let at = clamp(vec2f(place) * step, 0.5 * step, 1.0 - 0.5 * step);
    var slope_x = bilinear_patch_derivative_u_vec2f(straight_patch(cut), at);
    var slope_y = bilinear_patch_derivative_v_vec2f(straight_patch(cut), at);

    // Include the change in each edge's offset along both grid directions.
    if curved(cut) {
        let near = 1.0 - at;
        let fade_near = near * near * near;
        let fade_far = at * at * at;
        let arch = 4.0 * at * near;
        let tilt = 4.0 - 8.0 * at;
        slope_x += tilt.x * (fade_near.y * cut.first_row_bulge + fade_far.y * cut.last_row_bulge)
            + 3.0 * arch.y * (at.x * at.x * cut.last_column_bulge - near.x * near.x * cut.first_column_bulge);
        slope_y += tilt.y * (fade_near.x * cut.first_column_bulge + fade_far.x * cut.last_column_bulge)
            + 3.0 * arch.x * (at.y * at.y * cut.last_row_bulge - near.y * near.y * cut.first_row_bulge);
    }
    return abs(slope_x.x * slope_y.y - slope_x.y * slope_y.x) * step.x * step.y;
}

// Estimate the cloth area for a point by averaging the adjoining cells on the flat cut.
fn point_area(cloth: Cloth, point: u32) -> f32 {
    return cell_area(cloth, vec2u(point % cloth.size.x, point / cloth.size.x));
}

// Scratch holds two blocks of 3 words per point, then one word per point for cuts
// if tearing is enabled. Pin flags follow, packed 32 per word.
// For force recording, each flag word gets a count of pins in preceding words.
// The force records take 3 words per reserved pin, followed by 1 for elapsed time.

// Returns the first cut word's index. Only sheets with `tears` enabled have this block.
fn tears_start(cloth: Cloth) -> u32 {
    return cloth.allocation.first + 6u * cloth_count(cloth);
}

// Scratch index where the packed pin flags begin.
fn pin_bits_start(cloth: Cloth) -> u32 {
    return cloth.allocation.first + select(6u, 7u, cloth.tears) * cloth_count(cloth);
}

// Scratch index where the counts of pins in preceding words begin.
fn pin_ranks_start(cloth: Cloth) -> u32 {
    return pin_bits_start(cloth) + bitset_word_count(cloth_count(cloth));
}

// Scratch index where the first pin's three-word record begins.
fn pulls_start(cloth: Cloth) -> u32 {
    return pin_ranks_start(cloth) + bitset_word_count(cloth_count(cloth));
}

// Scratch index of the elapsed time shared by all records.
fn pull_time_index(cloth: Cloth) -> u32 {
    return pulls_start(cloth) + 3u * cloth.pull_room;
}

// Returns the first scratch word index for the point's position.
fn position_start(cloth: Cloth, point: u32) -> u32 {
    return cloth.allocation.first + 3u * (point + cloth.front * cloth_count(cloth));
}

// Returns the first scratch word index for the velocity, reused for the predicted
// position during a step.
fn other_start(cloth: Cloth, point: u32) -> u32 {
    return cloth.allocation.first + 3u * (point + (1u - cloth.front) * cloth_count(cloth));
}

// Returns the position of the point at a column and row.
fn position_at(cloth: Cloth, place: vec2u) -> vec3f {
    return load_vector(position_start(cloth, place.x + place.y * cloth.size.x));
}

// Reads three words of scratch memory as a vector.
fn load_vector(first: u32) -> vec3f {
    return bitcast<vec3f>(vec3u(scratch[first], scratch[first + 1u], scratch[first + 2u]));
}

// Writes three words of scratch memory.
fn store_words(first: u32, words: vec3u) {
    scratch[first] = words.x;
    scratch[first + 1u] = words.y;
    scratch[first + 2u] = words.z;
}
