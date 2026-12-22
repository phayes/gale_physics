//! Build the WebGPU shaders and pipeline settings for the demo and benchmark pages.
//!
//! Run `cargo run --example link_demo` from the repository root, then serve `demo/`
//! with a static file server.

use std::{error::Error, fs, path::Path};

use workgroup::config::WorkgroupConfig;

// Each effect has a simulation shader. The demo uses `bake_rock` once at startup and
// renders the scene with `draw`, then adds flames with `volume`. Only the benchmark uses
// `benchmark_water` and `benchmark_ground`. The `ocean_` shaders belong to the ocean page.
const SHADERS: [&str; 26] = [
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
];

// Each workgroup updates one object, or adds up the waves along one line of the ocean. Each
// entry lists the shader name, the number of invocations and the shared memory size in 32-bit
// words. Reserve 7 words per tree point, 3 per rope point or 6 per flag point. Flags need one
// extra word per 32 points to record which points are pinned to the pole. Nibe's Fourier
// transform needs 4 words per invocation.
const WORKGROUPS: [(&str, u32, u32); 4] = [
    ("tree", 64, 7 * 64),
    ("swing", 32, 3 * 32),
    ("flag", 128, 6 * 512 + 16),
    ("ocean_waves", 64, 4 * 64),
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
