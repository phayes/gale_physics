//! Add up how hard the sails press on the spars and ropes that they lie against.

public import workgroup::context::WORKGROUP_SIZE;
import gale_physics::dynamics::rigid_body::{RigidLoad_3d, rigid_force_at_3d, rigid_load_add_3d};
import gale_physics::effects::rigging::rigging_total_load;
import nibe_gpu::geom::segment::segment_closest_parameter_3d;
import package::ship_state::{
    bodies,
    cloth_points,
    exchanges,
    hull_body,
    missing,
    mounted,
    scene,
    sheet_points,
    sheets,
    ship,
    solid_ropes,
    spar_count
};
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_report_exhaustion;

// Returns the load on a spar about its `centre` when a sail pushes on a rod at `place`. Use
// `spar_count` for the hull. A rope passes the push on at its two ends, more at the nearer one.
fn press_load(touched: u32, place: vec3f, force: vec3f, holder: u32, centre: vec3f) -> RigidLoad_3d {
    var load = RigidLoad_3d();
    if touched < spar_count {
        if touched == holder {
            load = rigid_force_at_3d(place - centre, force);
        }
        return load;
    }
    let rope = solid_ropes[touched - spar_count];
    let start = mounted(rope.start_body, rope.start, true);
    let end = mounted(rope.end_body, rope.end, true);
    let along = segment_closest_parameter_3d(place, start, end);
    if min(rope.start_body, spar_count) == holder {
        load = rigid_force_at_3d(start - centre, (1.0 - along) * force);
    }
    if min(rope.end_body, spar_count) == holder {
        load = rigid_load_add_3d(load, rigid_force_at_3d(end - centre, along * force));
    }
    return load;
}

// Dispatch one workgroup per spar, and one more for the hull.
@compute @workgroup_size(WORKGROUP_SIZE)
fn press_spar(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let is_hull = group.x == spar_count;
    var centre = vec3f(0.0);
    if !is_hull {
        centre = bodies[group.x].now.pose.position;
    }

    var load = RigidLoad_3d();
    for (var point = ctx.index; point < arrayLength(&cloth_points); point += WORKGROUP_SIZE) {
        // Few points touch anything, so read the rest of a point only when it does.
        let touched = cloth_points[point].touched;
        if touched != hull_body {
            let place = sheets[point / sheet_points].origin + cloth_points[point].position;
            load = rigid_load_add_3d(load, press_load(touched, place, cloth_points[point].touch, group.x, centre));
        }
    }

    let total = rigging_total_load(load, ctx);
    if ctx.index == 0u {
        if is_hull {
            let part = scene.dt / f32(exchanges);
            ship.rig_load = rigid_load_add_3d(ship.rig_load, RigidLoad_3d(part * total.force, part * total.torque));
        } else {
            bodies[group.x].press = total;
        }
    }
    scratch_report_exhaustion(&missing, ctx);
}
