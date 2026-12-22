//! Check that a Rust application can register Gale's dependencies, link shaders and
//! validate the resulting WGSL.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};
use wesl::syntax::{GlobalDeclaration, Visibility};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Returns sorted paths to all WESL files under `dir`, including subdirectories and
/// excluding `.test.wesl` files.
fn shaders(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if path.is_dir() {
            found.extend(shaders(&path));
        } else if name.ends_with(".wesl") && !name.ends_with(".test.wesl") {
            found.push(path);
        }
    }
    found.sort();
    found
}

#[test]
fn dependencies_are_shared_with_nibe() {
    let ours = gale_physics::gale_physics::PACKAGE.dependencies;
    let mut names: Vec<_> = ours.iter().map(|package| package.root.name).collect();
    names.sort_unstable();
    assert_eq!(names, ["nibe_gpu", "workgroup"]);

    // Both packages must reference the same `workgroup` instance so a shader has a
    // single workgroup size configuration.
    for package in [
        &gale_physics::gale_physics::PACKAGE,
        &nibe_gpu::nibe_gpu::PACKAGE,
    ] {
        assert!(
            package
                .dependencies
                .iter()
                .any(|dependency| std::ptr::eq(*dependency, &workgroup::workgroup::PACKAGE))
        );
    }
}

#[test]
fn application_shaders_validate_without_extra_capabilities() {
    for dir in ["tests/shaders", "examples/shaders"] {
        let dir = root().join(dir);
        let files = shaders(&dir);
        assert!(!files.is_empty(), "no shaders in {}", dir.display());

        for file in files {
            // Register the same packages an application uses, then compile each module
            // to WGSL.
            let name = file.file_stem().unwrap().to_str().unwrap();
            let mut resolver = wesl::resolver::StandardResolver::new(&dir);
            for package in gale_physics::shader_packages() {
                resolver.add_package(package);
            }
            let wgsl = wesl::Compiler::default()
                .with_resolver(resolver)
                .compile_module(&format!("package::{name}").parse().unwrap())
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .to_string();

            // Validate with optional capabilities disabled to catch accidental
            // dependencies on extra device features.
            let module = naga::front::wgsl::parse_str(&wgsl)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&wgsl)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        }
    }
}

#[test]
fn building_blocks_do_not_depend_on_effects_or_scratch_memory() {
    let library = root().join("shaders");
    let effects = library.join("effects");
    let (effects, blocks): (Vec<_>, Vec<_>) = shaders(&library)
        .into_iter()
        .partition(|file| file.starts_with(&effects));
    assert!(!effects.is_empty() && !blocks.is_empty());

    for file in blocks {
        // Print the parsed module to drop comments, which may mention effects, and to
        // normalize the spacing of paths.
        let source = fs::read_to_string(&file).unwrap();
        let module: wesl::syntax::TranslationUnit = source.parse().unwrap();
        let imports: String = module.imports.iter().map(ToString::to_string).collect();
        let code = module.to_string();
        for name in ["effects", "scratch"] {
            // An import can rename a module, so look for its name anywhere in the imports.
            assert!(
                !imports.contains(name) && !code.contains(&format!("{name}::")),
                "{} uses {name}",
                file.display()
            );
        }
    }
}

#[test]
fn public_functions_take_values_and_have_a_consumer() {
    // The linker removes unused functions. Require a call in a test shader so each
    // public function reaches validation.
    let mut called = BTreeSet::new();
    for file in shaders(&root().join("tests/shaders")) {
        // Count names immediately followed by `(`. This skips imports but assumes calls
        // have no intervening space and comments contain no call examples.
        let source = fs::read_to_string(file).unwrap();
        for (end, _) in source.match_indices('(') {
            let name = source[..end]
                .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                .next()
                .unwrap();
            called.insert(name.to_owned());
        }
    }

    let mut checked = 0;
    for file in shaders(&root().join("shaders")) {
        let source = fs::read_to_string(&file).unwrap();
        let module: wesl::syntax::TranslationUnit = source.parse().unwrap();
        for declaration in &module.global_declarations {
            let GlobalDeclaration::Function(function) = declaration.node() else {
                continue;
            };
            if function.visibility != Visibility::Public {
                continue;
            }
            let name = function.ident.to_string();
            for parameter in &function.parameters {
                let ty = parameter.ty.to_string();
                assert!(!ty.starts_with("ptr"), "{name} takes a pointer: {ty}");
            }
            assert!(
                called.contains(&name),
                "no shader in tests/shaders calls {name}"
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "found no public functions");
}
