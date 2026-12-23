//! Share hull, rigging and sail data across the ship's compute shaders.
//!
//! `misc/tall_ship/pack_demo.py` prepares the buffers. Measure positions in metres from the
//! ship's centre of mass. +x points to port (left when facing the bow), +y up and +z towards
//! the bow. Each spar, such as a mast or a pole supporting a sail, has its own axes and centre
//! of mass.

import gale_physics::constraints::joint::JointSettings_3d;
import gale_physics::dynamics::moving_frame::{MovingFrame_3d, moving_frame_3d};
import gale_physics::dynamics::rigid_body::{
    RigidBody_3d,
    RigidLoad_3d,
    RigidPose_3d,
    RigidState_3d,
    rigid_point_position_3d
};
import gale_physics::effects::cloth::ClothCut;
import gale_physics::effects::rigging::{RiggingJoint, RiggingPass, RiggingTether};
import package::ocean_scene::OceanScene;

/// Body indices start with the spars. The rudder and wheel follow them.
public const spar_count = 26u;

/// Number of sections per mast. Body indices start with the three masts,
/// ordered from the front of the ship to the back.
public const mast_sections = 3u;
/// First body index for the yards, the horizontal poles that carry square sails.
public const first_yard = 11u;
/// Number of yards per mast, grouped in the same order as the masts.
public const mast_yards = 4u;

public const body_count = 28u;
public const rudder_body = 26u;
public const wheel_body = 27u;

/// Number of grid points reserved for each sail or flag, including unused space.
public const sheet_points = 512u;

/// Sails, followed by the flags.
public const sail_count = 20u;
public const sheet_count = 24u;

/// Square sails fold up to their poles, triangular sails down to their lowest corner and gaff
/// sails in towards the mast. Flags stay up.
public const square_sail = 1u;
public const triangular_sail = 2u;
public const gaff_sail = 3u;

/// Use `hull_body` for fixed hull attachments. Use `mirrored_hull` for attachments that cross
/// the ship as the triangular sails change sides.
public const hull_body = 0xffffffffu;
public const mirrored_hull = 0xfffffffeu;

/// First body index reserved for cloth points.
public const first_cloth_body = 0x10000u;

/// Maximum number of ropes that can pull on the ship or its spars.
public const most_ropes = 128u;

/// Number of batches of ropes and joints. Each batch can be solved in parallel.
/// Leave unused batches empty.
public const pass_count = 32u;

/// States of a joint. A limp joint keeps its two parts together but lets them swing. A torn one
/// holds nothing.
public const whole = 0u;
public const limp = 1u;
public const torn = 2u;

/// Number of times the sails and spars exchange forces per frame.
public const exchanges = 2u;

public const earth_gravity = vec3f(0.0, -9.81, 0.0);

/// Density of sea water in kilograms per cubic metre.
public const sea_density = 1025.0;

/// Hull motion, steering, sail settings and rope damage.
public struct Ship {
    /// Current and previous hull states in scene coordinates.
    now: RigidState_3d,
    before: RigidState_3d,
    /// Impulse from the rig over the frame, in ship axes. Multiply force and torque by the
    /// time they act to get linear impulse in N s and angular impulse in N m s. The hull uses
    /// these in the next frame.
    rig_load: RigidLoad_3d,
    /// Direction the crew tries to steer, in radians about the y axis from +z towards +x.
    course: f32,
    /// Rudder angle in radians. Positive values steer to port when moving forward.
    rudder: f32,
    /// Side setting for the triangular sails at the end and start of the frame. It moves
    /// gradually between 1 for wind from port and -1 for wind from starboard.
    side: f32,
    old_side: f32,
    /// Rotation of each spar from its original angle, in radians.
    angles: array<f32, body_count>,
    /// Fraction of each sail exposed at the end and start of the frame. Values range from just
    /// above 0 to 1 (fully raised). Use `hoisted_at` between those times.
    hoisted: array<f32, sheet_count>,
    old_hoisted: array<f32, sheet_count>,
    /// Number of completed force exchanges this frame.
    exchange: u32,
    /// 1 for a broken rope in `tethers`, otherwise 0.
    parted: array<u32, most_ropes>,
}

/// Motion and properties of a spar, rudder or wheel in ship coordinates.
public struct Body {
    now: RigidState_3d,
    before: RigidState_3d,
    mass: RigidBody_3d,
    /// Yard types are 0 for the fixed yard below the bowsprit, 1 for the front mast's yards
    /// and 2 for the other movable yards. Use 3 for the gaff or boom, 4 for the rudder or
    /// wheel and 5 for flexible mast sections and bow spars.
    kind: u32,
    /// Original angle of the yard, gaff or boom in radians.
    turned: f32,
    /// Threshold for a joint to go limp. Use bend in radians for kind 5 and torque in N m for
    /// other spars.
    snap: f32,
    /// Force in newtons that tears off a limp joint.
    tear: f32,
    /// Endpoints and radius of the rod used for collisions, in the spar's own coordinates. For
    /// kind 5 the rod starts at the joint. For the rudder and wheel, `end` gives the rotation
    /// axis.
    start: vec3f,
    radius: f32,
    end: vec3f,
    /// Joint condition (`whole`, `limp` or `torn`).
    broken: u32,
    /// Force and torque from sails pressing against the spar or its ropes, in ship axes.
    press: RigidLoad_3d,
    /// Smoothed magnitudes of joint force and torque.
    strain: vec2f,
    /// The body that the joint fixes the spar to, or `hull_body`.
    below: u32,
    /// Total attached sail mass divided by spar mass.
    canvas: f32,
    /// Original position of the spar's centre in ship coordinates.
    home: vec3f,
}

/// One sail or flag.
public struct Sheet {
    cut: ClothCut,
    /// Cloth point positions are relative to this origin in ship coordinates.
    origin: vec3f,
    columns: u32,
    rows: u32,
    first_pin: u32,
    pin_count: u32,
    /// Mass in kilograms per square metre.
    weight: f32,
    /// How easily the cloth bends. Higher values allow more bending.
    bend: f32,
    /// Texture layer.
    layer: u32,
    /// `square_sail`, `triangular_sail`, `gaff_sail` or 0 for a flag.
    kind: u32,
    /// Average distance in metres between neighbouring points.
    spacing: f32,
    /// Index in `solid_ropes` of the rope the sail slides along, or `hull_body` if none. Skip
    /// collisions with this rope.
    stay: u32,
}

/// A rope that sails collide with. It runs straight from its start to its end.
public struct SolidRope {
    start: vec3f,
    start_body: u32,
    end: vec3f,
    end_body: u32,
    /// Index of the supporting rope in `tethers`. One simulated rope can represent several
    /// parallel ropes.
    tether: u32,
    /// Index of the mast whose square sails should stay in front of this rope.
    /// Count from zero at the front of the ship. Use `hull_body` for other ropes.
    mast: u32,
}

/// One point of a sail or flag.
public struct ClothPoint {
    position: vec3f,
    /// Attachment index in `pins`, or `hull_body` for a free point.
    pin: u32,
    velocity: vec3f,
    /// Last object touched. Use a spar index, `spar_count` plus a `solid_ropes` index, or
    /// `hull_body` for no contact.
    touched: u32,
    /// Average force the cloth exerts on contact, in newtons along the ship's axes.
    touch: vec3f,
}

/// Two attachments. The point lies `share` of the way from the first to the second.
public struct Pin {
    a_point: vec3f,
    a: u32,
    b_point: vec3f,
    b: u32,
    share: f32,
    /// 1 to pass the pull to the hull instead of the bodies.
    load_hull: u32,
    /// Rope stretch in metres per newton. Zero attaches the point directly to a yard.
    give: f32,
    /// The pin that this point moves to when the crew takes the sail in.
    gathers_to: u32,
    sheet: u32,
    /// Pull in newtons that rips the sail off this point.
    strength: f32,
    /// Supporting rope index in `tethers`, or `hull_body` if none. The point comes loose when
    /// the rope breaks.
    stay: u32,
}

/// A point used to draw a rope. Interpolate between the attachments as in `Pin`, then add
/// `offset`.
public struct RopePoint {
    a_point: vec3f,
    a: u32,
    b_point: vec3f,
    b: u32,
    offset: vec3f,
    share: f32,
    /// Index of the matching simulated rope in `tethers`, or `hull_body` if none. Both break
    /// together.
    tether: u32,
    /// Index in `pins` of the sail corner this rope holds. Draw the rope as broken when
    /// the corner tears free. Use `hull_body` if the rope holds no corner.
    pin: u32,
    /// Original length of this stretch of rope in metres. It limits how far the
    /// loose ends can hang after a break. For ladder rungs, use the ladder height.
    length: f32,
}

@group(0) @binding(0) var<uniform> scene: OceanScene;
@group(0) @binding(1) var<storage, read_write> ship: Ship;
@group(0) @binding(2) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(3) var<storage, read_write> cloth_points: array<ClothPoint>;
@group(0) @binding(4) var<storage, read> sheets: array<Sheet>;
@group(0) @binding(5) var<storage, read> pins: array<Pin>;
/// `xyz` gives the force on the pin in newtons along the ship's axes. `w` is 1 while the pin
/// holds.
@group(0) @binding(6) var<storage, read_write> pulls: array<vec4f>;
@group(0) @binding(7) var<storage, read> joints: array<RiggingJoint>;
@group(0) @binding(9) var<uniform> passes: array<RiggingPass, pass_count>;
@group(0) @binding(10) var<storage, read> rope_points: array<RopePoint>;
@group(0) @binding(11) var<storage, read_write> rope_places: array<vec4f>;
@group(0) @binding(12) var<storage, read_write> missing: atomic<u32>;
@group(0) @binding(13) var<storage, read> tethers: array<RiggingTether>;
@group(0) @binding(14) var<storage, read> solid_ropes: array<SolidRope>;

/// Returns the fraction of the frame elapsed at the start of this exchange, or at the end if
/// `is_now` is true. After all exchanges, both give 1.
@must_use
public fn frame_share(is_now: bool) -> f32 {
    return min(f32(ship.exchange + u32(is_now)) / f32(exchanges), 1.0);
}

/// Returns the share of a sail that is set at the start or at the end of the current exchange.
@must_use
public fn hoisted_at(sheet: u32, is_now: bool) -> f32 {
    return mix(ship.old_hoisted[sheet], ship.hoisted[sheet], frame_share(is_now));
}

/// Returns the moving frame used to simulate objects on board the ship.
@must_use
public fn on_board() -> MovingFrame_3d {
    return moving_frame_3d(ship.before, ship.now, earth_gravity, scene.dt);
}

/// Returns an attachment's position in ship coordinates. Set `is_now` to false for its
/// position before the spars last moved.
@must_use
public fn mounted(body: u32, point: vec3f, is_now: bool) -> vec3f {
    if body == mirrored_hull {
        return vec3f(point.x * mix(ship.old_side, ship.side, frame_share(is_now)), point.yz);
    }
    if body >= body_count {
        return point;
    }
    if is_now {
        return rigid_point_position_3d(bodies[body].now.pose, point);
    }
    return rigid_point_position_3d(bodies[body].before.pose, point);
}

/// Returns true if all joints connecting `body` to the hull are intact.
/// Pass the index of a pole such as a mast section or yard. Hull attachments
/// always return true.
@must_use
public fn is_rigged(body: u32) -> bool {
    var spar = body;
    for (var i = 0; i < 4 && spar < spar_count; i++) {
        if bodies[spar].broken != whole {
            return false;
        }
        spar = bodies[spar].below;
    }
    return true;
}

/// Returns the first spar with a torn joint on the path from `body` to the hull, starting
/// with `body` itself. Returns `hull_body` if the path is intact.
///
/// Pass a spar index or a hull attachment ID. Matching results mean the two attachments
/// are on the same piece of the ship, even if that piece has broken away. Ropes do not
/// count as joints.
@must_use
public fn wreck_of(body: u32) -> u32 {
    var spar = body;
    for (var i = 0; i < 4 && spar < spar_count; i++) {
        if bodies[spar].broken == torn {
            return spar;
        }
        spar = bodies[spar].below;
    }
    return hull_body;
}

/// Returns the attachment position in ship coordinates for a fully raised sail.
@must_use
public fn pin_place(pin: Pin, is_now: bool) -> vec3f {
    return mix(mounted(pin.a, pin.a_point, is_now), mounted(pin.b, pin.b_point, is_now), pin.share);
}
