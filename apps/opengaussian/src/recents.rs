//! Recent-projects list: JSON at `glib::user_config_dir()/opengaussian/recent.json`.
//!
//! Most-recent-first, deduped by path, capped at [`MAX_RECENTS`]. A missing or
//! corrupt file is treated as an empty list — the welcome screen must never
//! crash over it.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const MAX_RECENTS: usize = 10;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecentEntry {
    pub name: String,
    pub path: PathBuf,
}

/// Prepend `entry`, dropping any older entry with the same path and keeping at
/// most [`MAX_RECENTS`] entries.
pub fn push(mut entries: Vec<RecentEntry>, entry: RecentEntry) -> Vec<RecentEntry> {
    entries.retain(|e| e.path != entry.path);
    entries.insert(0, entry);
    entries.truncate(MAX_RECENTS);
    entries
}

/// Drop any entry whose path is `path`.
pub fn remove_path(mut entries: Vec<RecentEntry>, path: &Path) -> Vec<RecentEntry> {
    entries.retain(|e| e.path != path);
    entries
}

/// Load entries from `file`; missing or unparseable content yields an empty list.
pub fn load_from(file: &Path) -> Vec<RecentEntry> {
    let Ok(raw) = std::fs::read_to_string(file) else {
        return Vec::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

/// Write `entries` to `file` as pretty JSON, creating parent directories.
pub fn save_to(file: &Path, entries: &[RecentEntry]) -> std::io::Result<()> {
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(entries).expect("recents serialize cannot fail");
    std::fs::write(file, json)
}

/// Path of the on-disk recents file for this user.
pub fn recents_file() -> PathBuf {
    gtk4::glib::user_config_dir()
        .join("opengaussian")
        .join("recent.json")
}

/// Load the user's recents list (empty on any failure).
pub fn load() -> Vec<RecentEntry> {
    load_from(&recents_file())
}

/// Record `entry` as the most recent project. Failures are logged, not fatal.
pub fn add(entry: RecentEntry) {
    let file = recents_file();
    let entries = push(load_from(&file), entry);
    if let Err(e) = save_to(&file, &entries) {
        tracing::warn!("failed to save recent projects to {}: {e}", file.display());
    }
}

/// Remove any entry at `path` from the list. Failures are logged, not fatal.
pub fn remove(path: &Path) {
    let file = recents_file();
    let entries = remove_path(load_from(&file), path);
    if let Err(e) = save_to(&file, &entries) {
        tracing::warn!("failed to save recent projects to {}: {e}", file.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, path: &str) -> RecentEntry {
        RecentEntry {
            name: name.into(),
            path: PathBuf::from(path),
        }
    }

    #[test]
    fn save_load_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("nested").join("recent.json");
        let entries = vec![entry("A", "/a"), entry("B", "/b")];
        save_to(&file, &entries).unwrap();
        assert_eq!(load_from(&file), entries);
    }

    #[test]
    fn missing_file_is_empty() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(load_from(&tmp.path().join("nope.json")).is_empty());
    }

    #[test]
    fn corrupt_file_is_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("recent.json");
        std::fs::write(&file, "{ not json !!").unwrap();
        assert!(load_from(&file).is_empty());
        std::fs::write(&file, "{\"wrong\": \"shape\"}").unwrap();
        assert!(load_from(&file).is_empty());
    }

    #[test]
    fn push_puts_newest_first_and_dedupes_by_path() {
        let list = push(vec![entry("A", "/a"), entry("B", "/b")], entry("B2", "/b"));
        assert_eq!(list.len(), 2);
        assert_eq!(list[0], entry("B2", "/b"));
        assert_eq!(list[1], entry("A", "/a"));
    }

    #[test]
    fn remove_path_drops_only_the_matching_entry() {
        let list = vec![entry("A", "/a"), entry("B", "/b")];
        let list = remove_path(list, Path::new("/a"));
        assert_eq!(list, vec![entry("B", "/b")]);
        // Removing an absent path is a no-op.
        let list = remove_path(list, Path::new("/nope"));
        assert_eq!(list, vec![entry("B", "/b")]);
    }

    #[test]
    fn push_truncates_to_max() {
        let mut list = Vec::new();
        for i in 0..20 {
            list = push(list, entry(&format!("p{i}"), &format!("/p{i}")));
        }
        assert_eq!(list.len(), MAX_RECENTS);
        assert_eq!(list[0], entry("p19", "/p19"));
        assert_eq!(list[MAX_RECENTS - 1], entry("p10", "/p10"));
    }
}
