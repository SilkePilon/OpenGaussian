use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

#[test]
#[ignore = "downloads micromamba + solves conda env (~400 MB); set OPENGAUSSIAN_INSTALL_TEST=1"]
fn cpu_install_end_to_end() {
    if std::env::var("OPENGAUSSIAN_INSTALL_TEST").is_err() {
        eprintln!("OPENGAUSSIAN_INSTALL_TEST not set; skipping");
        return;
    }
    let dest = std::env::var("OPENGAUSSIAN_INSTALL_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("og-install-test"));
    let cancel = AtomicBool::new(false);
    let mut lines = Vec::new();
    og_sfm::install::install(&dest, og_sfm::install::Variant::Cpu, &cancel, &mut |line| {
        lines.push(line)
    })
    .expect("install");
    assert!(dest.join("bin/colmap").exists());
    assert!(dest.join("bin/glomap").exists());
    assert!(og_sfm::install::InstallMeta::load(&dest).is_some());
    assert!(!lines.is_empty());
}
