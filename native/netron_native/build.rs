fn main() {
    println!("cargo:rerun-if-changed=csrc/netron_hash.c");
    println!("cargo:rerun-if-changed=csrc/netron_hash.h");
    cc::Build::new()
        .file("csrc/netron_hash.c")
        .include("csrc")
        .flag_if_supported("-std=c99")
        .warnings(true)
        .compile("netron_hash");
}
