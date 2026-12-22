//! Build the WGSL files that the WebGPU demo and the benchmark page load.
//!
//! Run `cargo run --example link_demo` from the repository root, then serve `demo/`
//! with a static file server.

use std::{error::Error, fs, path::Path};

use workgroup::config::WorkgroupConfig;

// Each effect has its own simulation shader. `bake_rock` runs once at startup, and the shared
// `draw` shader renders everything. Only `demo/benchmark.html` uses the last two.
const SHADERS: [&str; 16] = [
    "meadow",
    "grass",
    "leaves",
    "sparks",
    "rain",
    "ropes",
    "hair",
    "ferns",
    "trees",
    "flag",
    "pond",
    "snow",
    "bake_rock",
    "draw",
    "benchmark_water",
    "benchmark_ground",
];

// Each entry gives the effect name, invocations per workgroup and 32-bit words of
// shared memory per workgroup. One group updates one object. Allow 3 words per rope
// point, 7 per tree point and 6 per flag point plus
// one word per 32 flag points for pins.
const WORKGROUPS: [(&str, u32, u32); 3] = [
    ("ropes", 32, 3 * 32),
    ("trees", 32, 7 * 32),
    ("flag", 128, 6 * 512 + 16),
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
