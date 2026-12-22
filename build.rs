//! Validate the WESL modules in `shaders/` and bundle them with their dependency
//! references. The crate exposes the result as `gale_physics` in `src/lib.rs`.

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=wesl.toml");

    wesl::package::PackageBuilder::new("gale_physics")
        .add_packages([&nibe_gpu::nibe_gpu::PACKAGE, &workgroup::workgroup::PACKAGE])
        .scan_toml(".")
        .expect("scan the Gale shader package")
        .validate()
        .inspect_err(|error| eprintln!("{error}"))
        .expect("validate the Gale shader modules")
        .build_artifact()
        .expect("emit the Gale shader package");
}
