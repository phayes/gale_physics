//! Settings shared by the shaders of the ocean demo.

import gale_physics::effects::ocean::{OceanSea, OceanTile};

/// Written by `demo/ocean.js` and `demo/ship.js` every frame. Match the field order there.
public struct OceanScene {
    /// Wind velocity along x and z in m/s.
    wind: vec2f,
    /// Seconds from 0 to `repeat_time`.
    time: f32,
    /// Simulation step in seconds for this frame.
    dt: f32,
    /// Camera angles in radians. The first turns around the boat, starting directly behind
    /// it. The second raises the camera above the horizontal.
    view_angles: vec2f,
    /// Distance in metres from the camera to its target before lifting it above waves.
    view_distance: f32,
    /// Width of the picture divided by its height.
    aspect: f32,
    /// How far the crests are sharpened, as in `ocean_fields`.
    sharpness: f32,
    /// From 0 in fair weather to 1 in a storm.
    storm: f32,
    /// 1 to draw foam, otherwise 0.
    has_foam: u32,
    /// Frames since the page loaded or the demo was reset.
    frame: u32,
    /// How far the wind has carried the clouds, in units of the cloud pattern.
    cloud_drift: vec2f,
    /// Share of the engine's force, from -1 to 1. Negative values reverse.
    throttle: f32,
    /// Steering angle in radians. Positive values turn the boat right under forward power.
    rudder: f32,
    /// 1 for automatic course control on the tall ship, 0 for manual steering with `rudder`.
    hold_course: u32,
    /// Target angles in radians for the poles carrying the square sails on the front mast and
    /// on the other masts. Zero points the poles across the ship. Limit each angle to
    /// `widest_trim` from `ship_float.wesl` in either direction.
    fore_trim: f32,
    main_trim: f32,
    /// Fraction of each sail to expose, from 0 to 1.
    sails: f32,
    /// Height of the ship demo's canvas in pixels.
    picture_height: f32,
    /// Distance the wind has blown over open water, in metres. A shorter one gives shorter,
    /// steeper waves.
    fetch: f32,
    /// Multiplies the height of the largest waves. Use 1 for a natural sea.
    wave_scale: f32,
    /// Distance the ship demo's gusts have travelled along x and z, in metres.
    /// Each component wraps back to zero after `gust_period` metres.
    gust_drift: vec2f,
}

/// The ship's wind pattern repeats every `gust_period` metres. Keep this equal to
/// `GUST_PERIOD` in `demo/ship.js` so wrapping the drift doesn't shift the gusts.
public const gust_period = 512.0;

/// The camera and the area that holds lingering foam. Written by `ocean_camera.wesl`.
public struct View {
    /// Matrix that maps world positions to clip coordinates for drawing.
    clip: mat4x4f,
    /// Unit vectors to the right, up and backwards in world space.
    axes: mat3x3f,
    /// Position of the camera in metres.
    eye: vec3f,
    /// How far the camera is raised to stay above the waves, in metres.
    lift: f32,
    /// First cell of the foam grid this frame.
    foam_first: vec2i,
    /// First cell of the foam grid in the previous frame.
    old_foam_first: vec2i,
    /// The point near the boat that the camera looks at. It follows the waves only slowly.
    look_at: vec3f,
    /// Horizontal heading the camera follows as it gradually catches up with the boat's
    /// turns.
    ahead: vec2f,
}

/// Vertical field of view in radians.
public const view_angle = 0.85;

/// Grid points along each side of a tile.
public const points = 256u;

/// The three tiles that make up the sea. The largest comes first.
public const tiles = array<OceanTile, 3>(
    OceanTile(800.0, points, 16.0, 1e6, 1u),
    OceanTile(120.0, points, 2.4, 16.0, 2u),
    OceanTile(18.0, points, 0.25, 2.4, 3u),
);

/// Seconds after which the sea repeats.
public const repeat_time = 1200.0;

/// Cells along each side of the foam grid, and their size in metres.
public const foam_cells = 512;
public const foam_spacing = 0.4;

/// Returns the scene's wind and open water with Earth gravity.
@must_use
public fn open_sea(scene: OceanScene) -> OceanSea {
    return OceanSea(scene.wind, scene.fetch, 9.81);
}
