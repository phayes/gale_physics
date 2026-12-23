//! Move the ship's sails and flags in the wind and measure how hard they pull.

public import workgroup::context::WORKGROUP_SIZE;
import gale_physics::dynamics::moving_frame::moving_frame_acceleration_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d, plate_step};
import gale_physics::effects::cloth::{
    ClothCut,
    ClothMaterial,
    cloth_advance,
    cloth_begin_with_pull,
    cloth_count,
    cloth_end,
    cloth_finish,
    cloth_load,
    cloth_mass,
    cloth_move_pin,
    cloth_normal,
    cloth_ok,
    cloth_pinned,
    cloth_predict,
    cloth_pull,
    cloth_relax_xpbd,
    cloth_share_pins,
    cloth_solved,
    cloth_store
};
import gale_physics::fields::wind::{Wind, wind_velocity};
import gale_physics::solvers::xpbd::xpbd_multiplier_change_vec3f;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::ship_state::{
    Pin,
    Sheet,
    cloth_points,
    exchanges,
    gaff_sail,
    hull_body,
    missing,
    on_board,
    pin_place,
    pins,
    pulls,
    scene,
    sheet_points,
    sheets,
    ship,
    square_sail,
    triangular_sail
};
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_report_exhaustion;

const steps_per_second = 1200.0;
const air_density = 1.2;

// Seconds that a stretched rope takes to recover most of its length without a load.
const rope_resist_seconds = 0.02;

// Largest number of points that one of at least 64 invocations handles.
const own_points = 8u;

// Returns the wind at a place on board, as felt by something that moves with the hull. Use the
// ship's axes.
fn wind_on_board(place: vec3f) -> vec3f {
    let hull = ship.now;
    let offset = quat_rotate(hull.pose.orientation, place);
    let position = hull.pose.position + offset;

    // Gusts about 60 m wide and swirls about 8 m wide drift with the wind.
    let mean = vec3f(scene.wind.x, 0.0, scene.wind.y);
    let speed = length(mean);
    let drift = vec3f(scene.cloud_drift.x, 0.0, scene.cloud_drift.y) / 0.0012;
    let period = vec3f(512.0);
    let wind = Wind(mean, 0.18 * speed, drift, 0.07 * speed, period, 7u, vec3i(8), vec3i(64));

    // The sea slows the wind near the surface. The weather report gives the wind at 10 m.
    let height = pow(max(position.y, 1.0) / 10.0, 0.12);
    let moving = hull.velocity + cross(hull.spin, offset);
    return quat_rotate(quat_conjugate(hull.pose.orientation), height * wind_velocity(position, wind) - moving);
}

// Returns the pattern of a sail with only a share of it set. The crew folds the rest away.
fn shortened(sheet: Sheet, hoisted: f32) -> ClothCut {
    var cut = sheet.cut;
    if sheet.kind == square_sail {
        cut.last_row_start = mix(cut.first_row_start, cut.last_row_start, hoisted);
        cut.last_row_end = mix(cut.first_row_end, cut.last_row_end, hoisted);
        cut.last_row_bulge *= hoisted;
    } else if sheet.kind == triangular_sail {
        cut.first_row_end = mix(cut.first_row_start, cut.first_row_end, hoisted);
        cut.last_row_start = mix(cut.first_row_start, cut.last_row_start, hoisted);
        cut.last_row_end = mix(cut.first_row_start, cut.last_row_end, hoisted);
    } else if sheet.kind == gaff_sail {
        cut.first_row_end = mix(cut.first_row_start, cut.first_row_end, hoisted);
        cut.last_row_end = mix(cut.last_row_start, cut.last_row_end, hoisted);
    }
    return cut;
}

// Returns where a held point is with a share of the sail set, measured from the sheet's origin.
fn held_place(pin: Pin, hoisted: f32, origin: vec3f, is_now: bool) -> vec3f {
    let place = pin_place(pin, is_now);
    if hoisted == 1.0 {
        return place - origin;
    }
    return mix(pin_place(pins[pin.gathers_to], is_now), place, hoisted) - origin;
}

// Returns the pull on a rope's far end times `dt * dt`. `offset` is how far the held point is from
// where the rope is fixed, and `slip` is how much of that it gained in this step. The rope also
// resists a sudden pull, which stops it from twanging.
fn rope_pull(offset: vec3f, slip: vec3f, give: f32, mass: f32, dt: f32) -> vec3f {
    let resist = rope_resist_seconds / dt;
    let error = (offset + resist * slip) / (1.0 + resist);
    return -xpbd_multiplier_change_vec3f(error, 1.0 / mass, give / (1.0 + resist), vec3f(0.0), dt);
}

// Dispatch one workgroup per sheet.
@compute @workgroup_size(WORKGROUP_SIZE)
fn move_sheet(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let sheet = sheets[group.x];
    let base = group.x * sheet_points;
    // A sail keeps its weight when the crew folds it up.
    let hoisted = ship.hoisted[group.x];
    let area = select(hoisted, hoisted * hoisted, sheet.kind == triangular_sail);
    let material = ClothMaterial(sheet.weight / area, 1e-6, 1e-4, sheet.bend);
    let steps = clamp(u32(ceil(scene.dt * steps_per_second / f32(exchanges))), 1u, 20u);
    let dt = scene.dt / f32(exchanges * steps);
    let frame = on_board();

    // Find the wind and the path of each held point once. The yards hold their points firmly.
    // Ropes hold the others and give a little.
    var cloth = cloth_begin_with_pull(sheet.columns, sheet.rows, shortened(sheet, hoisted), sheet.pin_count, ctx);
    var winds = array<vec3f, own_points>();
    var starts = array<vec3f, own_points>();
    var ends = array<vec3f, own_points>();
    var gives = array<f32, own_points>();
    var tensions = array<vec3f, own_points>();
    for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
        let own = point / WORKGROUP_SIZE;
        let stored = cloth_points[base + point];
        winds[own] = wind_on_board(sheet.origin + stored.position);
        let is_held = stored.pin != hull_body;
        if is_held {
            starts[own] = held_place(pins[stored.pin], hoisted, sheet.origin, false);
            ends[own] = held_place(pins[stored.pin], hoisted, sheet.origin, true);
            gives[own] = pins[stored.pin].give;
        }
        let state = ParticleState_3d(stored.position, stored.velocity);
        cloth_store(cloth, point, state, is_held && gives[own] == 0.0);
    }
    cloth_share_pins(cloth, ctx);

    for (var step = 0u; step < steps; step++) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let own = point / WORKGROUP_SIZE;
            let state = cloth_load(cloth, point);
            let gravity = moving_frame_acceleration_3d(frame, sheet.origin + state.position, state.velocity);

            // The push of the wind grows with the square of its speed. It falls off less than
            // the area facing the wind, because air flows around the sail like around a wing.
            let through = winds[own] - state.velocity;
            let speed = length(through);
            let normal = cloth_normal(cloth, point);
            let facing = abs(dot(normal, through)) / max(speed, 1e-3);
            let rate = 0.5 * air_density * speed / material.mass_per_area;
            var moved = plate_step(state, gravity, winds[own], normal, rate * (2.2 - 0.9 * facing), 0.03 * rate, dt);
            if all(normal == vec3f(0.0)) {
                moved = particle_step_3d(state, gravity, winds[own], rate, dt);
            }
            cloth_predict(cloth, point, moved.velocity, dt);
            cloth_move_pin(cloth, point, mix(starts[own], ends[own], f32(step + 1u) / f32(steps)), dt);
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let own = point / WORKGROUP_SIZE;
            let previous = cloth_load(cloth, point).position;
            var solved = cloth_solved(cloth, point);
            if gives[own] > 0.0 {
                let path = (ends[own] - starts[own]) / f32(steps);
                let pull = rope_pull(solved - starts[own] - f32(step + 1u) * path, solved - previous - path, gives[own],
                    cloth_mass(cloth, material, point), dt);
                solved -= pull / cloth_mass(cloth, material, point);
                tensions[own] += pull / (dt * dt * f32(steps));
            }
            cloth_finish(cloth, point, ParticleState_3d(solved, (solved - previous) / dt));
        }
        cloth = cloth_advance(cloth);
    }

    // Save the sheet and the force on everything that holds it.
    if cloth_ok(cloth) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let state = cloth_load(cloth, point);
            cloth_points[base + point].position = state.position;
            cloth_points[base + point].velocity = state.velocity;
            let own = point / WORKGROUP_SIZE;
            if cloth_pinned(cloth, point) {
                pulls[cloth_points[base + point].pin] = vec4f(cloth_pull(cloth, material, point), 0.0);
            } else if gives[own] > 0.0 {
                pulls[cloth_points[base + point].pin] = vec4f(tensions[own], 0.0);
            }
        }
    }
    cloth_end(cloth, ctx);
    scratch_report_exhaustion(&missing, ctx);
}
