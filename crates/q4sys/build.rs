// Links libq4 from Q4_LIB_DIR (default: the core's build directory) and passes that directory on to dependents
// (DEP_Q4_LIB_DIR), whose binaries take it as their run path.
fn main() {
    let dir = std::env::var("Q4_LIB_DIR")
        .unwrap_or_else(|_| format!("{}/../../core/build", std::env::var("CARGO_MANIFEST_DIR").unwrap()));
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=q4");
    println!("cargo:lib_dir={dir}");
    println!("cargo:rerun-if-env-changed=Q4_LIB_DIR");
}
