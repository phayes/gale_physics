//! Move the ship's sails and flags in the wind and measure how hard they pull.

public import workgroup::context::WORKGROUP_SIZE;
import gale_physics::collision::contact::contact_project_3d;
import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d};
import gale_physics::dynamics::moving_frame::moving_frame_acceleration_3d;
import gale_physics::dynamics::particle::{ParticleState_3d, particle_step_3d, plate_step};
import gale_physics::effects::cloth::{
    ClothCut,
    ClothMaterial,
    ClothOptions,
    cloth_advance,
    cloth_begin_with,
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
import gale_physics::fields::wind::Wind;
import gale_physics::solvers::xpbd::xpbd_multiplier_change_vec3f;
import nibe_gpu::collectives::reduce::{reduce_max_vec3f, reduce_min_vec3f, reduce_or_u32};
import nibe_gpu::geom::box::{Box_3d_f32, box_pad_3d, box_ray_interval_3d};
import nibe_gpu::geom::segment::segment_closest_parameter_3d;
import nibe_gpu::math::vector::cross_2d;
import nibe_gpu::sdf::gradient::sdf_capsule_grad_3d;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::breeze::{baked_wind, wind_seed};
import package::ocean_scene::gust_period;
import package::ship_state::{
    Pin,
    Sheet,
    bodies,
    cloth_points,
    exchanges,
    first_yard,
    gaff_sail,
    hoisted_at,
    hull_body,
    is_rigged,
    mast_sections,
    mast_yards,
    missing,
    mounted,
    on_board,
    pin_place,
    pins,
    pulls,
    scene,
    sea_density,
    sheet_points,
    sheets,
    ship,
    solid_ropes,
    spar_count,
    square_sail,
    triangular_sail,
    wreck_of
};
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_report_exhaustion;

const steps_per_second = 1200.0;
const air_density = 1.2;

// Friction coefficient for canvas on wood and maximum overlap correction in metres per step.
const friction = 0.3;
const max_correction = 0.01;

// Keep at most `near_rods` nearby spars or ropes per cloth point. Measure the search distance
// and rope radius in metres.
const near_rods = 4u;
const near_distance = 1.0;
const rope_radius = 0.03;

// Each side of the wedge slopes back at 45 degrees.
const wedge_side = vec2f(0.7071, 0.7071);

// Words that hold one bit for each spar and rope.
const rod_words = 8u;

// Seconds that a stretched rope takes to recover most of its length without a load.
const rope_resist_seconds = 0.02;

// Maximum points per invocation. Use at least 64 invocations for 512 points.
const own_points = 8u;

// Air or water velocity relative to the ship, in ship axes, and density in kg/m³.
struct Flow {
    velocity: vec3f,
    density: f32,
}

// Return the flow of air or water at a point in ship coordinates.
fn flow_on_board(place: vec3f) -> Flow {
    let hull = ship.now;
    let offset = quat_rotate(hull.pose.orientation, place);
    let position = hull.pose.position + offset;

    // The mean wind carries gusts 64 m wide and swirls 8 m wide past the sails.
    let mean = vec3f(scene.wind.x, 0.0, scene.wind.y);
    let speed = length(mean);
    let drift = vec3f(scene.gust_drift.x, 0.0, scene.gust_drift.y);
    let period = vec3f(gust_period);
    let wind = Wind(mean, 0.18 * speed, drift, 0.07 * speed, period, wind_seed, vec3i(8), vec3i(64));

    // Wind slows near the sea surface. The wind control sets the speed at 10 m.
    let height = pow(max(position.y, 1.0) / 10.0, 0.12);
    let moving = hull.velocity + cross(hull.spin, offset);

    // Ignore waves when calculating drag on submerged cloth.
    let wet = smoothstep(0.5, -0.5, position.y);
    let velocity = (1.0 - wet) * height * baked_wind(position, wind) - moving;
    return Flow(quat_rotate(quat_conjugate(hull.pose.orientation), velocity), mix(air_density, sea_density, wet));
}

// Represent a spar or taut rope as a rod relative to the cloth grid's origin.
struct Rod {
    start: vec3f,
    end: vec3f,
    radius: f32,
}

// A nearby rod at the start and end of this update.
struct NearRod {
    // The spar, or `spar_count` plus the rope's index in `solid_ropes`.
    index: u32,
    before: Rod,
    after: Rod,
    // Direction to push the sail if it slips behind the rod. Zero lets it pass on either side.
    front: vec3f,
}

// Sample the rod surface at a cloth point. `share` runs from 0 to 1 over the update.
// Pass its duration in `seconds`.
fn rod_surface(rod: NearRod, point: vec3f, share: f32, seconds: f32) -> SurfaceSample_3d {
    let start = mix(rod.before.start, rod.after.start, share);
    let end = mix(rod.before.end, rod.after.end, share);
    let along = segment_closest_parameter_3d(point, start, end);
    let velocity = mix(rod.after.start - rod.before.start, rod.after.end - rod.before.end, along) / seconds;

    // The sail can wrap around the rounded front of the rod. Beyond that curve,
    // push points forward to the sloping sides of the wedge. Keep the rod ends round.
    if any(rod.front != vec3f(0.0)) && along > 0.0 && along < 1.0 {
        let offset = point - mix(start, end, along);
        let depth = dot(offset, rod.front);
        let aside = length(offset - depth * rod.front);
        if wedge_side.x * aside > wedge_side.y * depth {
            let height = (rod.before.radius - wedge_side.y * aside) / wedge_side.x;
            return SurfaceSample_3d(depth - height, rod.front, velocity);
        }
    }
    return surface_from_grad_3d(sdf_capsule_grad_3d(point, start, end, rod.before.radius), velocity);
}

// A square sail hangs from a horizontal pole called a yard. Return its mast index,
// starting at zero at the bow. Use `hull_body` for other sails or if either top
// corner comes loose or a joint from the yard to the hull is damaged.
fn mast_behind(sheet: Sheet) -> u32 {
    let first = sheet.first_pin;
    let yard = pins[first].a;
    if sheet.kind != square_sail || !is_rigged(yard) || pulls[first].w * pulls[first + sheet.columns - 1u].w == 0.0 {
        return hull_body;
    }
    return (yard - first_yard) / mast_yards;
}

// For the mast from `mast_behind` and its supporting ropes, find the direction
// perpendicular to both the rod and the yard that points towards the bow.
// Return zero for rods that let the sail pass on either side.
fn front_of(index: u32, rod: Rod, sheet: Sheet, mast: u32) -> vec3f {
    var is_behind = false;
    if index < spar_count {
        is_behind = index < first_yard && index / mast_sections == mast && is_rigged(index);
    } else {
        let rope = solid_ropes[index - spar_count];
        is_behind = rope.mast == mast && is_rigged(rope.start_body) && is_rigged(rope.end_body);
    }
    if mast == hull_body || !is_behind {
        return vec3f(0.0);
    }
    let yard = rod_at(pins[sheet.first_pin].a, sheet, true);
    let front = normalize(cross(rod.end - rod.start, yard.end - yard.start));
    return select(-front, front, front.z > 0.0);
}

// Return the rod's current or previous position relative to the cloth grid's origin.
fn rod_at(index: u32, sheet: Sheet, is_now: bool) -> Rod {
    var held_by = vec2u(index);
    var start = vec3f();
    var end = vec3f();
    var radius = rope_radius;
    if index < spar_count {
        start = bodies[index].start;
        end = bodies[index].end;
        radius = bodies[index].radius;
    } else {
        let rope = solid_ropes[index - spar_count];
        held_by = vec2u(rope.start_body, rope.end_body);
        start = rope.start;
        end = rope.end;
    }

    // Only grid points collide. Allow extra clearance so the cloth between points is less
    // likely to pass through a rod.
    return Rod(mounted(held_by.x, start, is_now) - sheet.origin, mounted(held_by.y, end, is_now) - sheet.origin,
        length(vec2f(radius, 0.5 * sheet.spacing)));
}

// Returns one bit for each rod that comes near a sheet. Bit `i` of word `w` stands for rod
// `32 * w + i`. Every invocation must call this.
fn rods_near_sheet(sheet: Sheet, base: u32, ctx: WorkgroupContext) -> array<u32, rod_words> {
    // Find the box around the whole sheet.
    var low = vec3f(1e9);
    var high = vec3f(-1e9);
    for (var point = ctx.index; point < sheet.columns * sheet.rows; point += WORKGROUP_SIZE) {
        let position = cloth_points[base + point].position;
        low = min(low, position);
        high = max(high, position);
    }
    let box = Box_3d_f32(reduce_min_vec3f(low, ctx), reduce_max_vec3f(high, ctx));

    // Divide rods among invocations and skip broken ropes.
    var near = array<u32, rod_words>();
    for (var i = ctx.index; i < spar_count + arrayLength(&solid_ropes); i += WORKGROUP_SIZE) {
        if i < spar_count || ship.parted[solid_ropes[i - spar_count].tether] == 0u {
            let rod = rod_at(i, sheet, false);
            let reach = box_pad_3d(box, vec3f(near_distance + rod.radius));
            let hit = box_ray_interval_3d(reach, rod.start, rod.end - rod.start, 0.0, 1.0);
            if hit.x <= hit.y {
                near[i / 32u] |= 1u << (i % 32u);
            }
        }
    }
    for (var word = 0u; word < rod_words; word++) {
        near[word] = reduce_or_u32(near[word], ctx);
    }
    return near;
}

// Return the pattern for the exposed fraction of the sail. The rest is folded away.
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

// Return the pattern area in square metres. A curved edge changes the area by two thirds of
// the area of the parallelogram spanned by the edge and its bulge.
fn cut_area(cut: ClothCut) -> f32 {
    let straight = 0.5 * cross_2d(cut.last_row_end - cut.first_row_start, cut.last_row_start - cut.first_row_end);
    let curved = 2.0 / 3.0 * cross_2d(cut.last_row_end - cut.last_row_start, cut.last_row_bulge);
    return abs(straight + curved);
}

// Return the attachment position relative to the cloth origin at the start or end of this
// exchange.
fn held_place(pin: Pin, origin: vec3f, is_now: bool) -> vec3f {
    let place = pin_place(pin, is_now);
    let hoisted = hoisted_at(pin.sheet, is_now);
    if hoisted == 1.0 {
        return place - origin;
    }
    return mix(pin_place(pins[pin.gathers_to], is_now), place, hoisted) - origin;
}

// Return the force on the rope's anchor times `dt * dt`. `offset` is the displacement from the
// anchor and `slip` is its change this step. Resist sudden changes to damp vibrations.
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

    // Folding a sail reduces its exposed area but keeps its mass.
    let hoisted = hoisted_at(group.x, true);
    let cut = shortened(sheet, hoisted);
    let material = ClothMaterial(sheet.weight * cut_area(sheet.cut) / cut_area(cut), 1e-6, 1e-4, sheet.bend, 0.0);
    let steps = clamp(u32(ceil(scene.dt * steps_per_second / f32(exchanges))), 1u, 20u);
    let dt = scene.dt / f32(exchanges * steps);
    let frame = on_board();
    let near = rods_near_sheet(sheet, base, ctx);
    let mast = mast_behind(sheet);

    // Sample the wind and each attachment's path once per exchange. Points tied directly to a
    // yard follow it exactly. Ropes can stretch.
    var cloth = cloth_begin_with(sheet.columns, sheet.rows, cut, ClothOptions(sheet.pin_count, false), ctx);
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
            starts[own] = held_place(pins[stored.pin], sheet.origin, false);
            ends[own] = held_place(pins[stored.pin], sheet.origin, true);
            gives[own] = pins[stored.pin].give;
        } else {
            // Skip the rope the sail slides along. For points just below a square sail's
            // supporting pole, skip that pole.
            var ignored = hull_body;
            if sheet.stay != hull_body {
                ignored = spar_count + sheet.stay;
            }
            if sheet.kind == square_sail && f32(point / sheet.columns) * hoisted < 2.0 {
                ignored = pins[sheet.first_pin].a;
            }
            var gaps = array<f32, near_rods>();
            for (var word = 0u; word < rod_words; word++) {
                for (var bits = near[word]; bits != 0u; bits &= bits - 1u) {
                    let i = 32u * word + countTrailingZeros(bits);
                    let after = rod_at(i, sheet, true);
                    let rod = NearRod(i, rod_at(i, sheet, false), after, front_of(i, after, sheet, mast));
                    let gap = rod_surface(rod, stored.position, 0.0, 1.0).distance;
                    if i == ignored || gap >= near_distance {
                        continue;
                    }

                    // Once the list is full, replace the furthest one if this one is closer.
                    var slot = rod_counts[own];
                    if slot == near_rods {
                        slot = 0u;
                        for (var other = 1u; other < near_rods; other++) {
                            slot = select(slot, other, gaps[other] > gaps[slot]);
                        }
                        if gap >= gaps[slot] {
                            continue;
                        }
                    } else {
                        rod_counts[own]++;
                    }
                    gaps[slot] = gap;
                    rods[own][slot] = rod;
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

            // Wind pressure grows with speed squared. Like a wing, an angled sail can still
            // generate force when it presents little area to the wind.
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

            // Resolve contact with the nearest rod. Use the cloth's change in momentum to
            // estimate the force on the rod.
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

            // Record the pull on the attachment. Release it if the force exceeds its strength
            // or its supporting rope breaks. A corner held by ropes from the hull also comes
            // loose when its yard breaks away.
            let held_by = cloth_points[base + point].pin;
            if held_by != hull_body {
                var pull = tensions[own];
                if cloth_pinned(cloth, point) {
                    pull = cloth_pull(cloth, material, point);
                }
                let pin = pins[held_by];
                pulls[held_by] = vec4f(pull, 1.0);
                let has_lost_stay = pin.stay != hull_body && ship.parted[pin.stay] == 1u;
                let has_left_hull = pin.load_hull == 1u && wreck_of(pin.a) != hull_body;
                if length(pull) > pin.strength || has_lost_stay || has_left_hull {
                    cloth_points[base + point].pin = hull_body;
                    pulls[held_by].w = 0.0;
                }
            }
        }
    }
    cloth_end(cloth, ctx);
    scratch_report_exhaustion(&missing, ctx);
}
