// The run path of libq4: the binary's own directory first (an install with libq4.so beside it), then q4sys's.
fn main() {
    let dir = std::env::var("DEP_Q4_LIB_DIR").unwrap();
    println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN:{dir}");
}
