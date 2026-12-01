fn main() {
    println!("cargo:rerun-if-changed=csrc/netron_hash.c");
    println!("cargo:rerun-if-changed=csrc/netron_hash.h");
    println!("cargo:rerun-if-changed=csrc/netron_svd.c");
    println!("cargo:rerun-if-changed=csrc/netron_svd.h");
    cc::Build::new()
        .file("csrc/netron_hash.c")
        .file("csrc/netron_svd.c")
        .include("csrc")
        .flag_if_supported("-std=c99")
        .warnings(true)
        .compile("netron_hash");
}
