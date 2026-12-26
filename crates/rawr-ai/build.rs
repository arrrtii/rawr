fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    #[cfg(feature = "onnx")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // Prebuilt ONNX Runtime CoreML EP static archives reference Clang's
        // `@available` runtime helper `___isPlatformVersionAtLeast`, which lives
        // in `libclang_rt.osx.a`. Under release ThinLTO (`-nodefaultlibs`), the
        // macOS linker may not pull `libclang_rt.osx.a` in automatically.
        if let Ok(output) = std::process::Command::new("clang")
            .arg("--print-resource-dir")
            .output()
            && output.status.success()
        {
            let resource_dir = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            let darwin_lib_dir = std::path::Path::new(&resource_dir).join("lib/darwin");
            if darwin_lib_dir.join("libclang_rt.osx.a").is_file() {
                println!(
                    "cargo:rustc-link-search=native={}",
                    darwin_lib_dir.display()
                );
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
        }
    }
}
