pub mod export;
pub mod import;
pub mod poses;
pub mod train;

pub fn rate_and_eta(done: u32, dt: std::time::Duration, remaining: u32) -> Option<(f64, u64)> {
    if done == 0 || dt < std::time::Duration::from_secs(1) {
        return None;
    }
    let rate = f64::from(done) / dt.as_secs_f64();
    let eta = (f64::from(remaining) / rate).round() as u64;
    Some((rate, eta))
}

pub fn format_thousands(n: u32) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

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
    fn rate_and_eta_needs_a_meaningful_window() {
        use std::time::Duration;
        assert_eq!(rate_and_eta(0, Duration::from_secs(10), 100), None);
        assert_eq!(rate_and_eta(50, Duration::from_millis(500), 100), None);
    }

    #[test]
    fn rate_and_eta_estimates_from_the_window() {
        use std::time::Duration;
        let (rate, eta) = rate_and_eta(100, Duration::from_secs(10), 3000).unwrap();
        assert!((rate - 10.0).abs() < 1e-9);
        assert_eq!(eta, 300);
    }

    #[test]
    fn thousands_separators_land_every_three_digits() {
        assert_eq!(format_thousands(0), "0");
        assert_eq!(format_thousands(999), "999");
        assert_eq!(format_thousands(1_000), "1,000");
        assert_eq!(format_thousands(30_000), "30,000");
        assert_eq!(format_thousands(1_234_567), "1,234,567");
    }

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
