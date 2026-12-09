// The run path of libq4, from q4sys.
fn main() {
    println!(
        "cargo:rustc-link-arg-bins=-Wl,-rpath,{}",
        std::env::var("DEP_Q4_LIB_DIR").unwrap()
    );
}
