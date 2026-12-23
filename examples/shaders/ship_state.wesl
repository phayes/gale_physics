//! Everything the ship's compute shaders share: the hull, the spars, the sails and the crew.
//!
//! `misc/tall_ship/pack_demo.py` writes the buffers. The ship's axes are x to port, y up and z
//! towards the bow, measured from her centre of mass. Each spar has its own axes and its own
//! centre.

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

/// Masts, yards and sprits, followed by the rudder and the wheel.
public const spar_count = 26u;
public const body_count = 28u;
public const rudder_body = 26u;
public const wheel_body = 27u;

/// Points kept for each sail or flag, used or not.
public const sheet_points = 512u;

/// Sails, followed by the flags.
public const sail_count = 20u;
public const sheet_count = 24u;

/// How the crew takes in a sheet: up to its yard, down to its lowest corner or in to the mast.
/// Flags stay up.
public const square_sail = 1u;
public const triangular_sail = 2u;
public const gaff_sail = 3u;

/// Body numbers for points that sit on the hull. Points on the mirrored hull move to the other
/// side with the lower corners of the staysails.
public const hull_body = 0xffffffffu;
public const mirrored_hull = 0xfffffffeu;

/// Smallest body number that stands for a point of a sail.
public const first_cloth_body = 0x10000u;

/// Ropes that can hold up the masts, and groups of them that are solved together. Some of the last
/// groups can be empty.
public const most_ropes = 96u;
public const pass_count = 24u;

/// States of a joint. A limp joint keeps its two parts together but lets them swing. A torn one
/// holds nothing.
public const whole = 0u;
public const limp = 1u;
public const torn = 2u;

/// How often the sails and spars pass forces to each other in each frame.
public const exchanges = 2u;

public const earth_gravity = vec3f(0.0, -9.81, 0.0);

/// Density of sea water in kilograms per cubic metre.
public const sea_density = 1025.0;

/// The hull and her crew.
public struct Ship {
    /// The hull now and at the end of the previous frame, in the scene.
    now: RigidState_3d,
    before: RigidState_3d,
    /// Load of the sails and spars on the hull over the previous frame, in her own axes. This is
    /// the load times the frame's length: an impulse in newton seconds, and in newton metre
    /// seconds for the turning part.
    rig_load: RigidLoad_3d,
    /// Direction the crew tries to steer, in radians about the y axis from +z towards +x.
    course: f32,
    /// Angle of the rudder in radians. Positive values turn the bow to port.
    rudder: f32,
    /// 1 while the crew has set the staysails for wind from port and -1 for wind from starboard,
    /// at the end of this frame and at its start. It changes gradually while the sails move across.
    side: f32,
    old_side: f32,
    /// Turn of each spar from the way it was modelled, in radians.
    angles: array<f32, body_count>,
    /// Share of each sail that is set, from nearly 0 for a furled sail to 1, at the end of this
    /// frame and at its start. Use `hoisted_at` for the times between.
    hoisted: array<f32, sheet_count>,
    old_hoisted: array<f32, sheet_count>,
    /// How many of this frame's `exchanges` are done.
    exchange: u32,
    /// 1 for each rope in `tethers` that has parted, otherwise 0.
    parted: array<u32, most_ropes>,
}

/// A spar, with its pose, velocity and spin in the ship's axes.
public struct Body {
    now: RigidState_3d,
    before: RigidState_3d,
    mass: RigidBody_3d,
    /// 1 for a yard of the fore mast, 2 for any other yard, 3 for the gaff or the boom, 4 for the
    /// rudder or the wheel, and 5 for a part of a mast or a sprit at the bow, which bend. 0 for the
    /// yard below the bowsprit, which never turns.
    kind: u32,
    /// Angle in radians that a yard, the gaff or the boom was modelled at.
    turned: f32,
    /// What makes the joint go limp: a bend in radians for kind 5, and a torque in newton metres
    /// for the other spars.
    snap: f32,
    /// Force in newtons that tears off a limp joint.
    tear: f32,
    /// Ends of the rod that stands for the spar in collisions, in the spar's own axes, and its
    /// radius. For kind 5, the first end is the one at the joint. For the rudder and the wheel, `end`
    /// is their axis.
    start: vec3f,
    radius: f32,
    end: vec3f,
    /// State of the joint that holds the spar: `whole`, `limp` or `torn`.
    broken: u32,
    /// Push of the sails that lie against the spar or its ropes, in the ship's axes.
    press: RigidLoad_3d,
    /// Force and torque in the joint, averaged over a short time.
    strain: vec2f,
    /// The body that the joint fixes the spar to, or `hull_body`.
    below: u32,
    /// Mass of the sails fastened to the spar, as a multiple of its own.
    canvas: f32,
    /// Where the spar's centre is on the ship as she was built, in the ship's axes.
    home: vec3f,
}

/// One sail or flag.
public struct Sheet {
    cut: ClothCut,
    /// Positions in the cloth buffer count from here, in the ship's axes.
    origin: vec3f,
    columns: u32,
    rows: u32,
    first_pin: u32,
    pin_count: u32,
    /// Mass in kilograms per square metre.
    weight: f32,
    /// Bend compliance of the cloth.
    bend: f32,
    /// Texture layer.
    layer: u32,
    /// `square_sail`, `triangular_sail`, `gaff_sail` or 0 for a flag.
    kind: u32,
    /// Average distance in metres between neighbouring points.
    spacing: f32,
    /// Index in `solid_ropes` of the rope that the sail slides on, or `hull_body`. The sail does not
    /// collide with it.
    stay: u32,
}

/// A rope that sails collide with. It runs straight from its start to its end.
public struct SolidRope {
    start: vec3f,
    start_body: u32,
    end: vec3f,
    end_body: u32,
    /// Index in `tethers` of the rope that does its work of holding up a mast. That one can stand
    /// for several side by side.
    tether: u32,
}

/// One point of a sail or flag.
public struct ClothPoint {
    position: vec3f,
    /// Index of what holds this point, or `hull_body` if it moves freely.
    pin: u32,
    velocity: vec3f,
    /// What this point lies against: a spar's index, `spar_count` plus an index in `solid_ropes`,
    /// or `hull_body` for nothing.
    touched: u32,
    /// Push on it in newtons, along the ship's axes.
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
    /// Distance in metres that the ropes holding this point give per newton. Zero for a point
    /// laced straight to a yard.
    give: f32,
    /// The pin that this point moves to when the crew takes the sail in.
    gathers_to: u32,
    sheet: u32,
    /// Pull in newtons that rips the sail off this point.
    strength: f32,
    /// Index in `tethers` of the stay that carries this point, or `hull_body`. The sail comes loose
    /// when the stay parts.
    stay: u32,
}

/// A point of a rope that is only drawn. It lies between its attachments as in `Pin`, moved by
/// `offset`.
public struct RopePoint {
    a_point: vec3f,
    a: u32,
    b_point: vec3f,
    b: u32,
    offset: vec3f,
    share: f32,
    /// Index in `tethers` of the rope that does its work, or `hull_body`. Both part together.
    tether: u32,
}

@group(0) @binding(0) var<uniform> scene: OceanScene;
@group(0) @binding(1) var<storage, read_write> ship: Ship;
@group(0) @binding(2) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(3) var<storage, read_write> cloth_points: array<ClothPoint>;
@group(0) @binding(4) var<storage, read> sheets: array<Sheet>;
@group(0) @binding(5) var<storage, read> pins: array<Pin>;
/// Force on each pin in newtons, along the ship's axes, and 1 while it holds its sail.
@group(0) @binding(6) var<storage, read_write> pulls: array<vec4f>;
@group(0) @binding(7) var<storage, read> joints: array<RiggingJoint>;
@group(0) @binding(9) var<uniform> passes: array<RiggingPass, pass_count>;
@group(0) @binding(10) var<storage, read> rope_points: array<RopePoint>;
@group(0) @binding(11) var<storage, read_write> rope_places: array<vec4f>;
@group(0) @binding(12) var<storage, read_write> missing: atomic<u32>;
@group(0) @binding(13) var<storage, read> tethers: array<RiggingTether>;
@group(0) @binding(14) var<storage, read> solid_ropes: array<SolidRope>;

/// Returns how much of the frame has passed at the start of the current exchange, or at its end
/// for `is_now`. After the last exchange, the result is 1 either way.
@must_use
public fn frame_share(is_now: bool) -> f32 {
    return min(f32(ship.exchange + u32(is_now)) / f32(exchanges), 1.0);
}

/// Returns the share of a sail that is set at the start or at the end of the current exchange.
@must_use
public fn hoisted_at(sheet: u32, is_now: bool) -> f32 {
    return mix(ship.old_hoisted[sheet], ship.hoisted[sheet], frame_share(is_now));
}

/// Returns how the hull's motion in this frame feels on board.
@must_use
public fn on_board() -> MovingFrame_3d {
    return moving_frame_3d(ship.before, ship.now, earth_gravity, scene.dt);
}

/// Returns where a point of the hull or of a spar is in the ship's axes, now or before the
/// spars last moved.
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

/// Returns where a held point of a fully set sail belongs, in the ship's axes.
@must_use
public fn pin_place(pin: Pin, is_now: bool) -> vec3f {
    return mix(mounted(pin.a, pin.a_point, is_now), mounted(pin.b, pin.b_point, is_now), pin.share);
}
