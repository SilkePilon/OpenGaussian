//! Parses `[done/total]` progress counters out of COLMAP log lines.

/// Extract a `(done, total)` progress pair from a COLMAP output line.
///
/// Matches the first `[<digits>/<digits>` occurrence (the equivalent of
/// the regex `\[(\d+)/(\d+)`), which covers all three COLMAP progress
/// forms:
///
/// - `Processed file [123/456]` (feature extraction)
/// - `Matching block [12/34, 5/34]` (exhaustive matcher — the first pair
///   is the outer block counter)
/// - `Matching image [7/50]` (sequential matcher)
///
/// Lines with non-numeric brackets (e.g. `Elapsed time: 0.005 [minutes]`)
/// yield `None`.
pub fn parse_line(line: &str) -> Option<(u32, u32)> {
    let bytes = line.as_bytes();
    let mut search_from = 0;
    while let Some(off) = line[search_from..].find('[') {
        let start = search_from + off + 1;
        if let Some(pair) = parse_pair_at(bytes, start) {
            return Some(pair);
        }
        search_from = start;
    }
    None
}

/// Try to parse `<digits>/<digits>` starting at byte offset `at`.
fn parse_pair_at(bytes: &[u8], at: usize) -> Option<(u32, u32)> {
    let (done, rest) = take_number(bytes, at)?;
    if bytes.get(rest) != Some(&b'/') {
        return None;
    }
    let (total, _) = take_number(bytes, rest + 1)?;
    Some((done, total))
}

/// Parse a run of ASCII digits at `at`; returns the value and the offset
/// one past the last digit. `None` if there is no digit at `at` or the
/// value overflows `u32`.
fn take_number(bytes: &[u8], at: usize) -> Option<(u32, usize)> {
    let mut end = at;
    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
        end += 1;
    }
    if end == at {
        return None;
    }
    let value = std::str::from_utf8(&bytes[at..end]).ok()?.parse().ok()?;
    Some((value, end))
}

#[cfg(test)]
mod tests {
    use super::parse_line;

    #[test]
    fn parses_feature_extraction_line() {
        let line = "I20260716 13:05:07.553131 140691669684224 feature_extraction.cc:258] Processed file [1/3]";
        assert_eq!(parse_line(line), Some((1, 3)));
    }

    #[test]
    fn parses_exhaustive_matcher_block_line() {
        let line = "I20260716 13:05:07.835438 140622681858048 pairing.cc:201] Matching block [12/34, 5/34]";
        assert_eq!(parse_line(line), Some((12, 34)));
    }

    #[test]
    fn parses_sequential_matcher_line() {
        let line =
            "I20260716 13:05:31.689748 140122930540544 pairing.cc:433] Matching image [7/50]";
        assert_eq!(parse_line(line), Some((7, 50)));
    }

    #[test]
    fn bare_bracket_pair_parses() {
        assert_eq!(parse_line("[450/450]"), Some((450, 450)));
    }

    #[test]
    fn non_progress_lines_yield_none() {
        for line in [
            "",
            "I20260716 13:05:07.605787 140692307300352 timer.cc:91] Elapsed time: 0.005 [minutes]",
            "==============================================================================",
            "Feature extraction",
            "  Features:        590",
            "Warning: Ignoring XDG_SESSION_TYPE=wayland on Gnome.",
            "[/3] missing done",
            "[3] no slash",
            "no brackets 4/5 at all",
        ] {
            assert_eq!(parse_line(line), None, "line: {line:?}");
        }
    }

    #[test]
    fn first_numeric_bracket_wins() {
        assert_eq!(
            parse_line("x [minutes] then [2/9] then [5/9]"),
            Some((2, 9))
        );
    }

    /// Feed every line of the captured real-COLMAP fixture logs through the
    /// parser: progress must be monotonically non-decreasing and the final
    /// parsed line must report completion (`done == total`).
    #[test]
    fn fixture_logs_parse_monotonic_and_complete() {
        for (name, content, min_hits) in [
            (
                "feature_log.txt",
                include_str!("../tests/fixtures/feature_log.txt"),
                3,
            ),
            (
                "matcher_log.txt",
                include_str!("../tests/fixtures/matcher_log.txt"),
                4,
            ),
        ] {
            let hits: Vec<(u32, u32)> = content.lines().filter_map(parse_line).collect();
            assert!(
                hits.len() >= min_hits,
                "{name}: expected at least {min_hits} progress lines, got {}",
                hits.len()
            );
            for pair in hits.windows(2) {
                assert!(
                    pair[1].0 >= pair[0].0,
                    "{name}: progress went backwards: {pair:?}"
                );
            }
            let (done, total) = *hits.last().unwrap();
            assert_eq!(done, total, "{name}: final progress line not complete");
        }
    }
}
