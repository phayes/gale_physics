//! Build the WebGPU shaders and pipeline settings for the demo and benchmark pages.
//!
//! Run `cargo run --example link_demo` from the repository root, then serve `demo/`
//! with a static file server.

use std::{error::Error, fs, path::Path};

use workgroup::config::WorkgroupConfig;

// Build the simulation shaders for each effect. At startup the main demo runs `bake_rock`
// and `bake_wind` once. It renders the scene with `draw` and adds
// flames with `volume`. Only the benchmark uses `benchmark_water` and `benchmark_ground`.
// The ocean page uses the `ocean_` shaders. The ship page combines some of those with
// `bake_wind` and its own `ship_` shaders.
const SHADERS: [&str; 38] = [
    "meadow",
    "grass",
    "step_campfire",
    "leaves",
    "embers",
    "smoke_trail",
    "rain",
    "hair",
    "ferns",
    "tree",
    "swing",
    "flag",
    "pond",
    "snow",
    "bake_rock",
    "bake_wind",
    "draw",
    "volume",
    "benchmark_water",
    "benchmark_ground",
    "ocean_waves",
    "ocean_shrink",
    "ocean_float",
    "ocean_camera",
    "ocean_foam",
    "ocean_draw",
    "ocean_objects",
    "ship_textures",
    "ship_float",
    "ship_sails",
    "ship_press",
    "ship_rig",
    "ship_ropes",
    "ship_foam",
    "ship_sea",
    "ship_mesh",
    "ship_cloth",
    "ship_lines",
];

// Each entry gives the shader name, invocations per workgroup and shared memory in 32-bit
// words. One workgroup updates one object or transforms one row or column of an ocean tile.
//
// Reserve 7 words per tree point, 3 per rope point and 6 per flag point. Use one extra
// word per 32 flag points to mark which points stay pinned to the pole.
// Use at least 128 invocations so each handles at most 4 flag points. Nibe's
// Fourier transform uses 4 words per invocation.
//
// The largest sail uses 506 of 512 points. Reserve 3 words for the force at each of its 45
// attachments. Rigging needs 17 words for each of the 26 spars.
const WORKGROUPS: [(&str, u32, u32); 7] = [
    ("tree", 64, 7 * 64),
    ("swing", 32, 3 * 32),
    ("flag", 128, 6 * 512 + 16),
    ("ocean_waves", 64, 4 * 64),
    ("ship_sails", 256, 6 * 512 + 2 * 16 + 3 * 45 + 1),
    ("ship_press", 256, 4 * 256),
    ("ship_rig", 64, 17 * 26 + 4 * 64),
];

// Resolve imports from the example directory and Gale's packages. Write one WGSL
// file per entry module to `demo/generated/`, replacing any previous version.
fn main() -> Result<(), Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("demo/generated");
    fs::create_dir_all(&out)?;

    for name in SHADERS {
        let mut resolver = wesl::resolver::StandardResolver::new(root.join("examples/shaders"));
        for package in gale_physics::shader_packages() {
            resolver.add_package(package);
        }
        let wgsl = wesl::Compiler::default()
            .with_resolver(resolver)
            .compile_module(&format!("package::{name}").parse()?)?
            .to_string();
        let path = out.join(name).with_extension("wgsl");
        fs::write(&path, wgsl)?;
        println!("Wrote {}", path.display());
    }

    let path = out.join("constants.json");
    fs::write(&path, pipeline_constants()?)?;
    println!("Wrote {}", path.display());
    Ok(())
}

// Return the pipeline constants for each effect in `WORKGROUPS` as JSON. WebGPU needs
// the names the linker gives these constants in the generated WGSL.
fn pipeline_constants() -> Result<String, Box<dyn Error>> {
    let mut effects = Vec::new();
    for (effect, size, words) in WORKGROUPS {
        let constants: Vec<_> = WorkgroupConfig::linear(size)
            .with_scratch_words(words)
            .pipeline_constants(&wesl::mangler::EscapeMangler)?
            .into_iter()
            .map(|(name, value)| format!("\"{name}\": {value}"))
            .collect();
        effects.push(format!("  \"{effect}\": {{ {} }}", constants.join(", ")));
    }
    Ok(format!("{{\n{}\n}}\n", effects.join(",\n")))
}
