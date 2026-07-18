//! Stage panels shown inside the wizard pages (one per pipeline stage).

pub mod export;
pub mod import;
pub mod poses;
pub mod train;

/// `h:mm:ss` (hours only when non-zero) — used for elapsed/ETA readouts.
pub fn format_duration_secs(secs: u64) -> String {
    if secs >= 3600 {
        format!("{}:{:02}:{:02}", secs / 3600, (secs % 3600) / 60, secs % 60)
    } else {
        format!("{}:{:02}", secs / 60, secs % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_formats_minutes_and_hours() {
        assert_eq!(format_duration_secs(0), "0:00");
        assert_eq!(format_duration_secs(59), "0:59");
        assert_eq!(format_duration_secs(60), "1:00");
        assert_eq!(format_duration_secs(3599), "59:59");
        assert_eq!(format_duration_secs(3600), "1:00:00");
        assert_eq!(format_duration_secs(3723), "1:02:03");
    }
}
