use std::path::Path;
use std::process::Command;

pub fn total_vram_mb() -> Option<u64> {
    nvidia_vram_mb().or_else(|| drm_vram_mb(Path::new("/sys/class/drm")))
}

fn nvidia_vram_mb() -> Option<u64> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout))
}

fn parse_nvidia_smi(stdout: &str) -> Option<u64> {
    stdout
        .lines()
        .filter_map(|line| line.trim().parse::<u64>().ok())
        .max()
}

fn drm_vram_mb(drm_root: &Path) -> Option<u64> {
    let entries = std::fs::read_dir(drm_root).ok()?;
    entries
        .flatten()
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            name.strip_prefix("card")
                .is_some_and(|rest| rest.chars().all(|c| c.is_ascii_digit()))
        })
        .filter_map(|e| {
            let text = std::fs::read_to_string(e.path().join("device/mem_info_vram_total")).ok()?;
            text.trim().parse::<u64>().ok()
        })
        .max()
        .map(|bytes| bytes / (1024 * 1024))
}

pub fn recommended_max_splats(vram_mb: u64) -> u64 {
    (vram_mb * 175).clamp(500_000, 8_000_000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_smi_output_parses_and_picks_largest_gpu() {
        assert_eq!(parse_nvidia_smi("8188\n"), Some(8188));
        assert_eq!(parse_nvidia_smi("8188\n24564\n"), Some(24564));
        assert_eq!(parse_nvidia_smi(""), None);
        assert_eq!(parse_nvidia_smi("N/A\n"), None);
    }

    #[test]
    fn drm_vram_reads_amdgpu_layout() {
        let tmp = tempfile::tempdir().unwrap();
        let dev = tmp.path().join("card0/device");
        std::fs::create_dir_all(&dev).unwrap();
        std::fs::write(dev.join("mem_info_vram_total"), "17163091968\n").unwrap();
        assert_eq!(drm_vram_mb(tmp.path()), Some(16368));
        assert_eq!(drm_vram_mb(&tmp.path().join("nope")), None);
    }

    #[test]
    fn recommendation_scales_with_vram_and_clamps() {
        assert_eq!(recommended_max_splats(8188), 1_432_900);
        assert_eq!(recommended_max_splats(24_564), 4_298_700);
        assert_eq!(recommended_max_splats(1_000), 500_000);
        assert_eq!(recommended_max_splats(100_000), 8_000_000);
    }
}
