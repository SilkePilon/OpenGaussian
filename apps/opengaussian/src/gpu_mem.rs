use std::path::Path;
use std::process::Command;

pub fn total_vram_mb() -> Option<u64> {
    nvidia_query_mb("memory.total").or_else(|| drm_vram_mb(Path::new("/sys/class/drm")))
}

/// VRAM not currently claimed by other processes (compositor, browsers, …).
/// The splat budget is sized from this rather than the card total, since a
/// desktop session can easily hold back 1+ GB. Falls back to the total when
/// no free-memory probe is available.
pub fn available_vram_mb() -> Option<u64> {
    nvidia_query_mb("memory.free")
        .or_else(|| drm_free_vram_mb(Path::new("/sys/class/drm")))
        .or_else(total_vram_mb)
}

fn nvidia_query_mb(field: &str) -> Option<u64> {
    let output = Command::new("nvidia-smi")
        .args([&format!("--query-gpu={field}"), "--format=csv,noheader,nounits"])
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

fn drm_free_vram_mb(drm_root: &Path) -> Option<u64> {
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
            let dev = e.path().join("device");
            let total: u64 = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()?
                .trim()
                .parse()
                .ok()?;
            let used: u64 = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                .ok()?
                .trim()
                .parse()
                .ok()?;
            Some(total.saturating_sub(used))
        })
        .max()
        .map(|bytes| bytes / (1024 * 1024))
}

// An 8 GB card dies around 1.5M splats (~190/GB all-in: params, Adam state,
// gradients, densification transients, viewer buffers). 150/GB leaves ~20%
// headroom below that observed death point; 175/GB left only ~13% and still
// produced out-of-memory crashes at the default setting.
pub fn recommended_max_splats(vram_mb: u64) -> u64 {
    (vram_mb * 150).clamp(500_000, 8_000_000)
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
    fn drm_free_vram_subtracts_used_from_total() {
        let tmp = tempfile::tempdir().unwrap();
        let dev = tmp.path().join("card0/device");
        std::fs::create_dir_all(&dev).unwrap();
        std::fs::write(dev.join("mem_info_vram_total"), "17163091968\n").unwrap();
        std::fs::write(dev.join("mem_info_vram_used"), "2147483648\n").unwrap();
        assert_eq!(drm_free_vram_mb(tmp.path()), Some(14320));
        // Missing the `used` file means no free-memory probe, not zero.
        let dev2 = tmp.path().join("card1/device");
        std::fs::create_dir_all(&dev2).unwrap();
        std::fs::write(dev2.join("mem_info_vram_total"), "1073741824\n").unwrap();
        assert_eq!(drm_free_vram_mb(tmp.path()), Some(14320));
    }

    #[test]
    fn recommendation_scales_with_vram_and_clamps() {
        assert_eq!(recommended_max_splats(8188), 1_228_200);
        assert_eq!(recommended_max_splats(24_564), 3_684_600);
        assert_eq!(recommended_max_splats(1_000), 500_000);
        assert_eq!(recommended_max_splats(100_000), 8_000_000);
    }
}
