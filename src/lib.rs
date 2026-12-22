//! Add springs, particles, wind and collisions to your own compute shaders.
//!
//! Gale uses signed distance fields to describe surfaces. A negative distance
//! places a point inside an object. To use Gale from Rust, register the packages
//! returned by [`shader_packages`] with the `wesl` compiler.

wesl_core::wesl_pkg!(
    /// Gale's bundled shaders. Each shader has a corresponding Rust module
    /// whose `MODULE` static contains its WESL source.
    pub gale_physics
);

/// Returns Gale and its shader dependencies. Add each package to your WESL
/// resolver so shaders can import `gale_physics`, `nibe_gpu` and `workgroup`
/// by name.
///
/// ```
/// let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
/// for package in gale_physics::shader_packages() {
///     resolver.add_package(package);
/// }
/// ```
pub fn shader_packages() -> impl Iterator<Item = &'static wesl_core::StaticPackage> {
    std::iter::once(&gale_physics::PACKAGE)
        .chain(gale_physics::PACKAGE.dependencies.iter().copied())
}
