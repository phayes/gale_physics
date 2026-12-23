//! Move the ship's sails and flags in the wind and measure how hard they pull.

public import workgroup::context::WORKGROUP_SIZE;
import gale_physics::collision::contact::contact_project_3d;
import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d};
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
import nibe_gpu::sdf::gradient::sdf_capsule_grad_3d;
import package::ship_state::{
    Pin,
    Sheet,
    bodies,
    cloth_points,
    exchanges,
    gaff_sail,
    hull_body,
    missing,
    mounted,
    on_board,
    pin_place,
    pins,
    pulls,
    scene,
    sheet_points,
    sheets,
    ship,
    spar_count,
    square_sail,
    tethers,
    triangular_sail
};
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_report_exhaustion;

const steps_per_second = 1200.0;
const air_density = 1.2;
const water_density = 1000.0;

// How canvas rubs on wood, and how far one step may lift it out of a spar, in metres.
const friction = 0.3;
const max_correction = 0.01;

// Spars and ropes that one point can touch in a frame, and how close they must be at its start,
// in metres.
const near_rods = 4u;
const near_distance = 1.0;
const rope_radius = 0.03;

// Seconds that a stretched rope takes to recover most of its length without a load.
const rope_resist_seconds = 0.02;

// Largest number of points that one of at least 64 invocations handles.
const own_points = 8u;

// What flows past a point: its velocity along the ship's axes as felt on board, and its density.
struct Flow {
    velocity: vec3f,
    density: f32,
}

// Returns the wind or the water at a place in the ship's axes.
fn flow_on_board(place: vec3f) -> Flow {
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

    // A sail that dips into the sea drags through still water. Leave out the waves.
    let wet = smoothstep(0.5, -0.5, position.y);
    let velocity = (1.0 - wet) * height * wind_velocity(position, wind) - moving;
    return Flow(quat_rotate(quat_conjugate(hull.pose.orientation), velocity), mix(air_density, water_density, wet));
}

// A spar or a taut rope close to a point of a sail. Its ends are measured from the sheet's origin.
struct NearRod {
    // The spar, or `spar_count` plus the rope's place in `tethers`.
    index: u32,
    radius: f32,
    start: vec3f,
    end: vec3f,
    // How far each end moves during this dispatch.
    start_path: vec3f,
    end_path: vec3f,
}

// Returns the surface of a rod near a point. `share` is how much of the dispatch has passed, and
// `seconds` is how long all of it takes.
fn rod_surface(rod: NearRod, point: vec3f, share: f32, seconds: f32) -> SurfaceSample_3d {
    let start = rod.start + share * rod.start_path;
    let end = rod.end + share * rod.end_path;
    let line = end - start;
    let along = clamp(dot(point - start, line) / dot(line, line), 0.0, 1.0);
    let velocity = mix(rod.start_path, rod.end_path, along) / seconds;
    return surface_from_grad_3d(sdf_capsule_grad_3d(point, start, end, rod.radius), velocity);
}

// Returns a spar or a rope as the points of a sheet meet it.
fn near_rod(index: u32, sheet: Sheet) -> NearRod {
    var bodies_at = vec2u(index);
    var start = vec3f();
    var end = vec3f();
    var radius = rope_radius;
    if index < spar_count {
        start = bodies[index].start;
        end = bodies[index].end;
        radius = bodies[index].radius;
    } else {
        // Every rope that a sail can reach runs straight from its first point to its last.
        let rope = index - spar_count;
        let first = tethers[rope].points[0];
        let last = tethers[rope].points[tethers[rope].count - 1u];
        bodies_at = vec2u(first.body, last.body);
        start = first.point;
        end = last.point;
    }

    // Only the points of the cloth collide. Keep them far enough away that the cloth between
    // two of them stays outside too.
    let old_start = mounted(bodies_at.x, start, false);
    let old_end = mounted(bodies_at.y, end, false);
    return NearRod(index, length(vec2f(radius, 0.5 * sheet.spacing)), old_start - sheet.origin, old_end - sheet.origin,
        mounted(bodies_at.x, start, true) - old_start, mounted(bodies_at.y, end, true) - old_end);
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
    var flows = array<Flow, own_points>();
    var rods = array<array<NearRod, near_rods>, own_points>();
    var rod_counts = array<u32, own_points>();
    var touches = array<vec3f, own_points>();
    var touched = array<u32, own_points>();
    var starts = array<vec3f, own_points>();
    var ends = array<vec3f, own_points>();
    var gives = array<f32, own_points>();
    var tensions = array<vec3f, own_points>();
    for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
        let own = point / WORKGROUP_SIZE;
        let stored = cloth_points[base + point];
        flows[own] = flow_on_board(sheet.origin + stored.position);
        touched[own] = hull_body;
        let is_held = stored.pin != hull_body;
        if is_held {
            starts[own] = held_place(pins[stored.pin], hoisted, sheet.origin, false);
            ends[own] = held_place(pins[stored.pin], hoisted, sheet.origin, true);
            gives[own] = pins[stored.pin].give;
        } else {
            // Find the spars and ropes that this point can reach. Leave out the stay that a
            // sail slides on, and the yard for the part of a sail that hangs right below it.
            var ignored = spar_count + sheet.stay;
            if sheet.kind == square_sail && f32(point / sheet.columns) * hoisted < 2.0 {
                ignored = pins[sheet.first_pin].a;
            }
            let solid = spar_count + arrayLength(&tethers) - sheet.first_solid_rope;
            for (var number = 0u; number < solid && rod_counts[own] < near_rods; number++) {
                let i = select(number + sheet.first_solid_rope, number, number < spar_count);
                let rod = near_rod(i, sheet);
                if i != ignored && sdf_capsule_grad_3d(stored.position, rod.start, rod.end, rod.radius).x < near_distance {
                    rods[own][rod_counts[own]] = rod;
                    rod_counts[own]++;
                }
            }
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
            let flow = flows[own];
            let through = flow.velocity - state.velocity;
            let speed = length(through);
            let normal = cloth_normal(cloth, point);
            let facing = abs(dot(normal, through)) / max(speed, 1e-3);
            let rate = 0.5 * flow.density * speed / material.mass_per_area;
            var moved = plate_step(state, gravity, flow.velocity, normal, rate * (2.2 - 0.9 * facing), 0.03 * rate, dt);
            if all(normal == vec3f(0.0)) {
                moved = particle_step_3d(state, gravity, flow.velocity, rate, dt);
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
            var state = ParticleState_3d(solved, (solved - previous) / dt);

            // Stop at the nearest spar or rope, and push it by as much as it slows the cloth.
            if rod_counts[own] > 0u {
                let share = f32(step + 1u) / f32(steps);
                let seconds = scene.dt / f32(exchanges);
                var nearest = rod_surface(rods[own][0], solved, share, seconds);
                var index = rods[own][0].index;
                for (var i = 1u; i < rod_counts[own]; i++) {
                    let other = rod_surface(rods[own][i], solved, share, seconds);
                    if other.distance < nearest.distance {
                        nearest = other;
                        index = rods[own][i].index;
                    }
                }
                if nearest.distance < 0.0 {
                    let free = state.velocity;
                    state = contact_project_3d(solved, previous, 0.0, nearest, friction, max_correction, dt);
                    touches[own] += cloth_mass(cloth, material, point) * (free - state.velocity) / (dt * f32(steps));
                    touched[own] = index;
                }
            }
            cloth_finish(cloth, point, state);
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
            cloth_points[base + point].touch = touches[own];
            cloth_points[base + point].touched = touched[own];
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
