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

// Returns how much of a push at `place` on a rod goes to a spar, or to the hull for `spar_count`.
// A rope passes a push on to what holds its two ends, more to the nearer one.
fn share_of(touched: u32, place: vec3f, holder: u32) -> f32 {
    if touched < spar_count {
        return f32(touched == holder);
    }
    let rope = solid_ropes[touched - spar_count];
    let start = mounted(rope.start_body, rope.start, true);
    let end = mounted(rope.end_body, rope.end, true);
    let along = segment_closest_parameter_3d(place, start, end);
    return (1.0 - along) * f32(min(rope.start_body, spar_count) == holder)
        + along * f32(min(rope.end_body, spar_count) == holder);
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
            let force = share_of(touched, place, group.x) * cloth_points[point].touch;
            load = rigid_load_add_3d(load, rigid_force_at_3d(place - centre, force));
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
