//! Build the WGSL files that the WebGPU demo loads.
//!
//! Run `cargo run --example link_demo` from the repository root, then serve `demo/`
//! with a static file server.

use std::{error::Error, fs, path::Path};

const SHADERS: [&str; 5] = ["grass", "leaves", "sparks", "rain", "draw"];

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
    Ok(())
}
