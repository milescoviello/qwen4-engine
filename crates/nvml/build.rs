// Links NVML (libnvidia-ml, installed with the driver).
fn main() {
    println!("cargo:rustc-link-lib=dylib=nvidia-ml");
}
