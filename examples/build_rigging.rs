//! Prepare buffers for `gale_physics::effects::rigging` by grouping ropes and joints into passes
//! the shader can solve in order.
//!
//! Reuse `order_passes` in your application. The example builds the fore mast of a full-rigged
//! ship, including four yards and 61 ropes. It uses metres and kilograms.
//! Run `cargo run --example build_rigging` to write the shader test buffers to
//! `tests/fixtures/fore_mast.json`.

use std::{collections::HashSet, error::Error, f32::consts::PI, fmt::Write, fs, path::Path};

/// Use this in place of a body index for the ship's frame. It matches `rigging_frame`.
const FRAME: u32 = u32::MAX;

/// Returns indices into `bodies` grouped into passes. Each input list names the bodies held by
/// one rope or joint. Use `FRAME` for the frame. Within a pass, only the frame may be shared
/// between constraints.
fn order_passes(bodies: &[Vec<u32>]) -> Vec<Vec<usize>> {
    // A rope can touch a body several times. Count it once and ignore the shared frame.
    let held: Vec<HashSet<u32>> = bodies
        .iter()
        .map(|list| list.iter().copied().filter(|&body| body != FRAME).collect())
        .collect();

    // Place constraints on the most frequently used bodies first because they have the fewest
    // options.
    let busyness = |set: &HashSet<u32>| {
        let uses = |body| held.iter().filter(|other| other.contains(body)).count();
        set.iter().map(uses).max().unwrap_or(0)
    };
    let mut order: Vec<usize> = (0..held.len()).collect();
    order.sort_by_key(|&constraint| std::cmp::Reverse(busyness(&held[constraint])));

    // Choose the earliest pass with all the required bodies free, creating one if needed.
    let mut passes: Vec<(HashSet<u32>, Vec<usize>)> = Vec::new();
    for constraint in order {
        let free = passes
            .iter()
            .position(|(taken, _)| taken.is_disjoint(&held[constraint]))
            .unwrap_or_else(|| {
                passes.push(Default::default());
                passes.len() - 1
            });
        passes[free].0.extend(&held[constraint]);
        passes[free].1.push(constraint);
    }
    passes.into_iter().map(|(_, members)| members).collect()
}

type Vector = [f32; 3];

/// A spar is a mast section or a yard that carries a sail. Rotate the ship's axes by `yaw` about
/// y to get the spar's axes.
struct Spar {
    mass: f32,
    /// Moments of inertia about the spar's local axes.
    inertia: Vector,
    centre: Vector,
    /// Rotation about the vertical axis in degrees.
    yaw: f32,
    /// Sail area in square metres used to calculate wind force on this spar.
    sail: f32,
}

/// A joint with a vertical twist axis. Express each attachment in its body's coordinates.
struct Joint {
    a: (u32, Vector),
    b: (u32, Vector),
    /// Allowed twist in degrees relative to the starting pose. Set equal limits to hold one
    /// angle.
    twist: [f32; 2],
    /// Angular deflection in radians per newton metre of torque.
    give: f32,
}

/// A rope path with points in their respective bodies' coordinates. Use ship coordinates for
/// `FRAME`.
struct Rope {
    points: Vec<(u32, Vector)>,
    radius: f32,
    /// Fraction of the initial path length to subtract for a tighter rope.
    tightness: f32,
}

struct Structure {
    spars: Vec<Spar>,
    joints: Vec<Joint>,
    ropes: Vec<Rope>,
}

const LOWER: u32 = 0;
const TOPMAST: u32 = 1;
const TOPGALLANT: u32 = 2;
const COURSE_YARD: u32 = 3;
const TOPSAIL_YARD: u32 = 4;
const TOPGALLANT_YARD: u32 = 5;
const ROYAL_YARD: u32 = 6;

/// Builds the fore mast in ship coordinates. Positive y points up, z towards the bow and x to
/// port.
fn fore_mast() -> Structure {
    // Model each spar as tapered solid pine with a density of 600 kg per cubic metre.
    let spar = |mass, inertia, centre, yaw, sail| Spar {
        mass,
        inertia,
        centre,
        yaw,
        sail,
    };
    #[rustfmt::skip]
    let spars = vec![
        spar(5982.0, [299500.0, 379.4, 299500.0], [0.0, 7.436, 16.4], 0.0, 0.0),
        spar(1193.0, [21800.0, 26.16, 21800.0], [0.0, 24.151, 17.02], 0.0, 0.0),
        spar(294.8, [3798.0, 1.991, 3798.0], [0.0, 36.153, 17.64], 0.0, 0.0),
        spar(1587.0, [34.31, 43510.0, 43510.0], [0.0, 16.8, 17.476], -26.0, 177.3),
        spar(565.8, [6.031, 8113.0, 8113.0], [0.0, 29.3, 17.607], -28.0, 201.8),
        spar(155.6, [0.6716, 1028.0, 1028.0], [0.0, 37.3, 17.975], -30.0, 93.45),
        spar(49.03, [0.09407, 163.0, 163.0], [0.0, 41.9, 17.907], -32.0, 35.69),
    ];

    // Fixed joints let the mast sections flex slightly. The yards can swing around the mast.
    let joint = |a, b, twist, give| Joint { a, b, twist, give };
    #[rustfmt::skip]
    let joints = vec![
        joint((FRAME, [0.0, 8.0, 16.4]), (LOWER, [0.0, 0.564, 0.0]), [0.0, 0.0], 9.557e-8),
        joint((LOWER, [0.0, 12.164, 0.31]), (TOPMAST, [0.0, -4.551, -0.31]), [0.0, 0.0], 4.311e-7),
        joint((TOPMAST, [0.0, 7.849, 0.31]), (TOPGALLANT, [0.0, -4.153, -0.31]), [0.0, 0.0], 3.65e-6),
        joint((LOWER, [0.0, 9.364, 1.076]), (COURSE_YARD, [0.0; 3]), [-12.0, 64.0], 1e-8),
        joint((TOPMAST, [0.0, 5.149, 0.587]), (TOPSAIL_YARD, [0.0; 3]), [-10.0, 66.0], 1e-8),
        joint((TOPGALLANT, [0.0, 1.147, 0.335]), (TOPGALLANT_YARD, [0.0; 3]), [-8.0, 68.0], 1e-8),
        joint((TOPGALLANT, [0.0, 5.747, 0.267]), (ROYAL_YARD, [0.0; 3]), [-6.0, 70.0], 1e-8),
    ];

    // Start the stays and shrouds under tension to support the mast.
    let mut ropes = Vec::new();
    let mut rope = |radius, tightness, points: &[(u32, Vector)]| {
        ropes.push(Rope {
            points: points.to_vec(),
            radius,
            tightness,
        });
    };
    #[rustfmt::skip]
    let stays = [
        (0.046, (TOPMAST, [0.0, -6.071, 0.243]), (FRAME, [0.0, 11.045, 28.289])),
        (0.034, (TOPMAST, [0.0, -6.271, 0.245]), (FRAME, [0.0, 10.591, 27.398])),
        (0.034, (TOPMAST, [0.0, 6.499, 0.175]), (FRAME, [-0.27, 13.52, 33.762])),
        (0.028, (TOPMAST, [0.0, 6.769, 0.172]), (FRAME, [0.0, 17.702, 40.497])),
        (0.018, (TOPGALLANT, [0.0, 2.247, 0.104]), (FRAME, [0.0, 20.155, 45.42])),
        (0.013, (TOPGALLANT, [0.0, 6.747, 0.068]), (FRAME, [0.0, 20.312, 45.733])),
        (0.052, (LOWER, [0.0, -0.466, -0.372]), (FRAME, [0.0, 20.53, -1.986])),
        (0.036, (LOWER, [0.0, -1.016, -0.375]), (FRAME, [0.0, 20.32, -1.98])),
        (0.034, (LOWER, [0.0, 11.264, -0.285]), (FRAME, [0.0, 35.2, -2.334])),
        (0.018, (TOPMAST, [0.0, 7.649, -0.152]), (FRAME, [0.0, 43.3, -1.89])),
        (0.013, (TOPGALLANT, [0.0, 1.847, -0.106]), (FRAME, [0.0, 48.5, -2.027])),
        (0.040, (COURSE_YARD, [0.0, 0.235, 0.0]), (LOWER, [0.0, 10.584, 1.176])),
    ];
    for (radius, start, end) in stays {
        rope(radius, 0.001, &[start, end]);
    }

    #[rustfmt::skip]
    let pairs = [
        (0.034, (FRAME, [4.992, 6.576, 16.448]), (LOWER, [0.269, 10.204, 0.03])),
        (0.034, (FRAME, [5.169, 6.519, 15.707]), (LOWER, [0.268, 10.234, -0.003])),
        (0.034, (FRAME, [5.322, 6.463, 14.963]), (LOWER, [0.267, 10.264, -0.036])),
        (0.034, (FRAME, [5.454, 6.408, 14.217]), (LOWER, [0.266, 10.294, -0.068])),
        (0.034, (FRAME, [5.627, 6.322, 13.021]), (LOWER, [0.266, 10.324, -0.1])),
        (0.034, (FRAME, [5.713, 6.272, 12.269]), (LOWER, [0.265, 10.354, -0.132])),
        (0.034, (FRAME, [5.786, 6.223, 11.515]), (LOWER, [0.264, 10.384, -0.164])),
        (0.030, (FRAME, [6.064, 6.1, 10.563]), (TOPMAST, [0.134, 6.899, -0.084])),
        (0.022, (LOWER, [2.218, 11.305, 0.331]), (TOPMAST, [0.149, 6.949, 0.0])),
        (0.022, (LOWER, [2.218, 11.304, -0.015]), (TOPMAST, [0.149, 6.949, -0.017])),
        (0.022, (LOWER, [2.218, 11.303, -0.361]), (TOPMAST, [0.149, 6.949, -0.033])),
        (0.022, (LOWER, [2.218, 11.302, -0.708]), (TOPMAST, [0.149, 6.949, -0.05])),
        (0.022, (LOWER, [2.219, 11.3, -1.054]), (TOPMAST, [0.149, 6.949, -0.066])),
        (0.014, (TOPMAST, [1.915, 7.119, 0.0]), (TOPGALLANT, [0.081, 2.931, 0.02])),
        (0.014, (TOPMAST, [1.915, 7.119, -0.47]), (TOPGALLANT, [0.081, 2.931, -0.01])),
    ];
    let to_starboard = |(body, [x, y, z]): (u32, Vector)| (body, [-x, y, z]);
    for (radius, start, end) in pairs {
        rope(radius, 0.001, &[start, end]);
        rope(radius, 0.001, &[to_starboard(start), to_starboard(end)]);
    }

    // Lifts support the yard ends. Braces turn the yards, with the lowest yard's brace passing
    // over a pulley on the ship.
    #[rustfmt::skip]
    let yard_ropes = [
        (0.0177, [(COURSE_YARD, [10.64, 0.113, 0.0]), (LOWER, [0.273, 14.064, 0.0])]),
        (0.0147, [(TOPSAIL_YARD, [7.695, 0.08, 0.0]), (TOPMAST, [0.142, 8.749, 0.0])]),
        (0.0123, [(TOPGALLANT_YARD, [5.225, 0.051, 0.0]), (TOPGALLANT, [0.098, 3.547, 0.0])]),
        (0.0107, [(ROYAL_YARD, [3.705, 0.034, 0.0]), (TOPGALLANT, [0.066, 6.897, 0.0])]),
        (0.0164, [(TOPSAIL_YARD, [7.816, 0.0, -0.093]), (FRAME, [0.14, 32.935, 0.064])]),
        (0.0136, [(TOPGALLANT_YARD, [5.307, 0.0, -0.059]), (FRAME, [0.1, 42.05, -0.014])]),
        (0.0119, [(ROYAL_YARD, [3.764, 0.0, -0.04]), (FRAME, [0.06, 46.655, 1.298])]),
    ];
    for (radius, points) in yard_ropes {
        rope(radius, 0.0, &points);
        rope(radius, 0.0, &points.map(to_starboard));
    }
    let brace = [
        (COURSE_YARD, [10.808, 0.0, -0.133]),
        (FRAME, [0.16, 16.095, 3.547]),
        (FRAME, [4.348, 6.731, 14.738]),
    ];
    rope(0.0196, 0.0, &brace);
    rope(0.0196, 0.0, &brace.map(to_starboard));

    // Halyards lift the yards. Each runs from a yard over both sides of the mast, past the lower
    // mast's platform and down to the deck.
    #[rustfmt::skip]
    let halyards = [
        (0.0180, (TOPSAIL_YARD, 0.165), (TOPMAST, 0.052, 6.699, 0.174, -0.182), -0.32, 0.831),
        (0.0150, (TOPGALLANT_YARD, 0.105), (TOPGALLANT, 0.03, 3.047, 0.1, -0.105), 0.0, 0.594),
        (0.0131, (ROYAL_YARD, 0.07), (TOPGALLANT, 0.02, 6.747, 0.068, -0.071), 0.32, 0.356),
    ];
    for (radius, (yard, up), (mast, x, y, front, back), platform, deck) in halyards {
        rope(
            radius,
            0.0,
            &[
                (yard, [0.0, up, 0.0]),
                (mast, [x, y, front]),
                (mast, [x, y, back]),
                (LOWER, [platform, 10.064, -0.41]),
                (FRAME, [deck, 6.755, 15.55]),
            ],
        );
    }

    Structure {
        spars,
        joints,
        ropes,
    }
}

/// Builds a shader buffer one 32-bit word at a time.
#[derive(Default)]
struct Words(Vec<u32>);

impl Words {
    fn float(&mut self, value: f32) {
        self.0.push(value.to_bits());
    }

    /// Packs a `vec3f` and one number into a single 16-byte block.
    fn point(&mut self, point: Vector, last: u32) {
        self.0.extend(point.map(f32::to_bits));
        self.0.push(last);
    }

    /// Encodes a rotation about y as a quaternion.
    fn yaw(&mut self, degrees: f32) {
        let half = 0.5 * degrees.to_radians();
        self.point([0.0, half.sin(), 0.0], half.cos().to_bits());
    }
}

/// Packed buffers ready for the rigging shader.
struct Buffers {
    /// Each body uses 28 words for `RigidState_3d`, `RigidBody_3d` and `RigidLoad_3d` together.
    bodies: Words,
    /// Joints in pass order, with 24 words per `RiggingJoint`.
    joints: Words,
    /// Ropes in pass order, with 24 words per `RiggingTether`.
    tethers: Words,
    /// Passes in execution order, with 4 words per `RiggingPass`.
    passes: Words,
}

/// Returns the initial position of a point on a spar or the ship in ship coordinates.
fn place(structure: &Structure, (body, [x, y, z]): (u32, Vector)) -> Vector {
    let Some(spar) = structure.spars.get(body as usize) else {
        return [x, y, z];
    };
    let (sin, cos) = spar.yaw.to_radians().sin_cos();
    let [cx, cy, cz] = spar.centre;
    [cx + cos * x + sin * z, cy + y, cz + cos * z - sin * x]
}

/// Packs the structure for `gale_physics::effects::rigging`. Give the wind `pressure` on each
/// sail in newtons per square metre.
fn lay_out(structure: &Structure, pressure: f32) -> Buffers {
    // Start all bodies at rest and apply each sail's force perpendicular to its yard.
    let mut bodies = Words::default();
    for spar in &structure.spars {
        bodies.point(spar.centre, 0);
        bodies.yaw(spar.yaw);
        bodies.0.extend([0; 8]);
        bodies.point(spar.inertia.map(f32::recip), spar.mass.recip().to_bits());
        let (sin, cos) = spar.yaw.to_radians().sin_cos();
        let force = pressure * spar.sail;
        bodies.point([force * sin, 0.0, force * cos], 0);
        bodies.0.extend([0; 4]);
    }

    // Solve joints after ropes to minimise visible gaps between connected parts.
    let rope_passes = order_passes(
        &structure
            .ropes
            .iter()
            .map(|rope| rope.points.iter().map(|&(body, _)| body).collect())
            .collect::<Vec<_>>(),
    );
    let joint_passes = order_passes(
        &structure
            .joints
            .iter()
            .map(|joint| vec![joint.a.0, joint.b.0])
            .collect::<Vec<_>>(),
    );
    let mut passes = Words::default();
    let mut first = 0;
    for pass in &rope_passes {
        passes.0.extend([first, pass.len() as u32, 0, 0]);
        first += pass.len() as u32;
    }
    first = 0;
    for pass in &joint_passes {
        passes.0.extend([0, 0, first, pass.len() as u32]);
        first += pass.len() as u32;
    }

    // Stretch per newton is `length / (E * A)` for elastic modulus `E` and cross-sectional area
    // `A`.
    let mut tethers = Words::default();
    for rope in rope_passes.iter().flatten().map(|&i| &structure.ropes[i]) {
        for i in 0..5 {
            let (body, point) = rope.points.get(i).copied().unwrap_or((FRAME, [0.0; 3]));
            tethers.point(point, body);
        }
        let length: f32 = rope
            .points
            .windows(2)
            .map(|ends| {
                let [a, b] = [place(structure, ends[0]), place(structure, ends[1])];
                (0..3).map(|i| (b[i] - a[i]).powi(2)).sum::<f32>().sqrt()
            })
            .sum();
        tethers.0.push(rope.points.len() as u32);
        tethers.float(length * (1.0 - rope.tightness));
        tethers.float(length / (6e8 * PI * rope.radius * rope.radius));
        tethers.0.push(0);
    }

    let mut joints = Words::default();
    for joint in joint_passes.iter().flatten().map(|&i| &structure.joints[i]) {
        joints.point(joint.a.1, joint.a.0);
        joints.point(joint.b.1, joint.b.0);
        joints.point([0.0, 1.0, 0.0], 1e-9_f32.to_bits());
        let yaw = |body: u32| structure.spars.get(body as usize).map_or(0.0, |s| s.yaw);
        joints.yaw(yaw(joint.b.0) - yaw(joint.a.0));
        joints.float(0.0);
        joints.float(joint.twist[0].to_radians());
        joints.float(joint.twist[1].to_radians());
        joints.float(joint.give);
        joints.float(joint.give);
        joints.0.extend([0; 3]);
    }

    Buffers {
        bodies,
        joints,
        tethers,
        passes,
    }
}

/// Encodes each buffer as a JSON array of 32-bit words.
fn to_json(buffers: &Buffers) -> String {
    let fields = [
        ("bodies", &buffers.bodies),
        ("joints", &buffers.joints),
        ("tethers", &buffers.tethers),
        ("passes", &buffers.passes),
    ];
    let mut json = String::from("{");
    for (i, (name, words)) in fields.into_iter().enumerate() {
        let separator = if i == 0 { "" } else { "," };
        write!(json, "{separator}\n  \"{name}\": {:?}", words.0).unwrap();
    }
    json + "\n}\n"
}

fn main() -> Result<(), Box<dyn Error>> {
    let buffers = lay_out(&fore_mast(), 100.0);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fore_mast.json");
    fs::create_dir_all(path.parent().unwrap())?;
    fs::write(&path, to_json(&buffers))?;
    println!(
        "wrote {}: {} bodies, {} joints, {} ropes, {} passes",
        path.display(),
        buffers.bodies.0.len() / 28,
        buffers.joints.0.len() / 24,
        buffers.tethers.0.len() / 24,
        buffers.passes.0.len() / 4,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_body_appears_once_per_pass() {
        // Body 1 appears in four constraints, so they need at least four passes. Its two
        // appearances in the third constraint must count as one use.
        let bodies = [
            vec![FRAME, 1],
            vec![1, 2],
            vec![1, 3, 1, FRAME],
            vec![2, 3],
            vec![FRAME, 4],
            vec![4, 1],
            vec![FRAME, FRAME],
        ];
        let passes = order_passes(&bodies);
        assert_eq!(passes.len(), 4);

        let mut placed: Vec<usize> = passes.iter().flatten().copied().collect();
        placed.sort_unstable();
        assert_eq!(placed, [0, 1, 2, 3, 4, 5, 6]);
        for pass in passes {
            let mut taken = HashSet::new();
            for constraint in pass {
                let held: HashSet<u32> = bodies[constraint].iter().copied().collect();
                for body in held.into_iter().filter(|&body| body != FRAME) {
                    assert!(taken.insert(body), "body {body} appears twice");
                }
            }
        }
    }

    #[test]
    fn the_mast_needs_as_many_passes_as_its_busiest_body() {
        // The lower mast carries 14 shrouds of its own, 10 topmast shrouds, 3 stays, 2 lifts, the
        // course yard's sling and 3 halyards. That gives 33 ropes. The joints form a tree with at
        // most 3 joints per mast section.
        let buffers = lay_out(&fore_mast(), 100.0);
        assert_eq!(buffers.passes.0.len(), 4 * (33 + 3));
        assert_eq!(buffers.tethers.0.len(), 24 * 61);
    }

    #[test]
    fn the_shader_tests_use_this_mast() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fore_mast.json");
        let words = |json: &str| -> Vec<String> {
            json.split(|c: char| !c.is_alphanumeric())
                .filter(|word| !word.is_empty())
                .map(str::to_owned)
                .collect()
        };
        let committed = words(&fs::read_to_string(path).unwrap());
        let built = words(&to_json(&lay_out(&fore_mast(), 100.0)));
        assert_eq!(committed.len(), built.len());

        // Allow a few units in the last place for ordinary floating-point values because sines
        // and square roots can round differently across machines. Names, counts and body indices
        // must match exactly. The small integer fields fall well below the bit patterns for
        // ordinary floats.
        let ordinary = 1e-20_f32.to_bits();
        for (committed, built) in committed.iter().zip(&built) {
            let same = match (committed.parse::<u32>(), built.parse::<u32>()) {
                (Ok(a), Ok(b)) if a != FRAME && b != FRAME && a.min(b) >= ordinary => {
                    a.abs_diff(b) <= 4
                }
                _ => committed == built,
            };
            assert!(same, "run `cargo run --example build_rigging`");
        }
    }
}
