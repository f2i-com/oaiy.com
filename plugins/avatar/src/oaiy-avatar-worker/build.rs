fn main() {
    // A source checkout can still build the timing-only fallback offline.
    // The release packager installs the pinned Google model before invoking Cargo.
    const MODEL: &str = "src/landmarks/face_landmarks_detector.tflite";
    println!("cargo:rustc-check-cfg=cfg(avatar_landmarks)");
    println!("cargo:rerun-if-changed={MODEL}");
    if std::path::Path::new(MODEL).is_file() {
        println!("cargo:rustc-cfg=avatar_landmarks");
    } else {
        println!("cargo:warning=Avatar landmark weights absent, using audiovisual fallback. See plugins/avatar/README.md");
    }
}
