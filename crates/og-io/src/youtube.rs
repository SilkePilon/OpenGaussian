use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, thiserror::Error)]
pub enum YoutubeError {
    #[error("yt-dlp is not installed")]
    Missing,
    #[error("download failed: {0}")]
    Download(String),
    #[error("yt-dlp failed: {0}")]
    Failed(String),
    #[error("yt-dlp is out of date: {0}")]
    Stale(String),
    #[error("cancelled")]
    Cancelled,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, PartialEq)]
pub struct VideoInfo {
    pub id: String,
    pub title: String,
    pub duration_s: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Progress {
    pub percent: f64,
    pub eta: Option<String>,
}

pub fn binary_url(arch: &str) -> Option<&'static str> {
    match arch {
        "x86_64" => Some("https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux"),
        "aarch64" => {
            Some("https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux_aarch64")
        }
        _ => None,
    }
}

pub fn default_bin_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    Some(base.join("opengaussian/bin"))
}

pub fn resolve() -> Option<PathBuf> {
    if let Some(managed) = default_bin_dir().map(|d| d.join("yt-dlp"))
        && is_executable_file(&managed)
    {
        return Some(managed);
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join("yt-dlp"))
        .find(|candidate| is_executable_file(candidate))
}

fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

pub fn install(dest_dir: &Path, cancel: &AtomicBool) -> Result<PathBuf, YoutubeError> {
    let arch = std::env::consts::ARCH;
    let url = binary_url(arch)
        .ok_or_else(|| YoutubeError::Download(format!("unsupported architecture {arch}")))?;
    std::fs::create_dir_all(dest_dir)?;

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(300))
        .build();
    let response = agent
        .get(url)
        .call()
        .map_err(|e| YoutubeError::Download(e.to_string()))?;
    let mut bytes = Vec::new();
    response
        .into_reader()
        .read_to_end(&mut bytes)
        .map_err(|e| YoutubeError::Download(e.to_string()))?;
    if cancel.load(Ordering::Relaxed) {
        return Err(YoutubeError::Cancelled);
    }

    let tmp = dest_dir.join("yt-dlp.partial");
    std::fs::write(&tmp, &bytes)?;
    make_executable(&tmp)?;
    let final_path = dest_dir.join("yt-dlp");
    std::fs::rename(&tmp, &final_path)?;
    Ok(final_path)
}

fn make_executable(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = std::fs::metadata(path)?.permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms)
}

pub fn update(bin: &Path) -> Result<String, YoutubeError> {
    let output = Command::new(bin).arg("-U").output()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if output.status.success() {
        Ok(text)
    } else {
        Err(classify_failure(&last_line(&String::from_utf8_lossy(
            &output.stderr,
        ))))
    }
}

pub fn probe(bin: &Path, url: &str) -> Result<VideoInfo, YoutubeError> {
    let output = Command::new(bin)
        .args(["--dump-json", "--no-playlist", "--no-warnings", url])
        .output()?;
    if !output.status.success() {
        return Err(classify_failure(&last_line(&String::from_utf8_lossy(
            &output.stderr,
        ))));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_info(stdout.lines().next().unwrap_or_default())
}

pub fn parse_info(json: &str) -> Result<VideoInfo, YoutubeError> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| YoutubeError::Failed(e.to_string()))?;
    let id = value
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| YoutubeError::Failed("yt-dlp returned no video id".into()))?;
    Ok(VideoInfo {
        id: id.to_owned(),
        title: value
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or(id)
            .to_owned(),
        duration_s: value
            .get("duration")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
    })
}

pub fn download_args(url: &str, dest_dir: &Path) -> Vec<String> {
    vec![
        "-f".into(),
        "bv*/b".into(),
        "--no-playlist".into(),
        "--no-warnings".into(),
        "--newline".into(),
        "--progress-template".into(),
        "dl:%(progress._percent_str)s:%(progress._eta_str)s".into(),
        "-o".into(),
        dest_dir
            .join("%(id)s.%(ext)s")
            .to_string_lossy()
            .into_owned(),
        url.to_owned(),
    ]
}

pub fn parse_progress(line: &str) -> Option<Progress> {
    let rest = line.strip_prefix("dl:")?;
    let (percent, eta) = rest.split_once(':')?;
    let percent = percent.trim().trim_end_matches('%').parse::<f64>().ok()?;
    let eta = eta.trim();
    Some(Progress {
        percent,
        eta: (eta != "NA" && !eta.is_empty()).then(|| eta.to_owned()),
    })
}

pub fn classify_failure(stderr_tail: &str) -> YoutubeError {
    let lowered = stderr_tail.to_ascii_lowercase();
    let stale = ["signature", "nsig", "unable to extract", "player response"]
        .iter()
        .any(|needle| lowered.contains(needle));
    if stale {
        YoutubeError::Stale(stderr_tail.trim().to_owned())
    } else {
        YoutubeError::Failed(stderr_tail.trim().to_owned())
    }
}

fn last_line(text: &str) -> String {
    text.lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("no output")
        .to_owned()
}

pub fn download(
    bin: &Path,
    url: &str,
    dest_dir: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<PathBuf, YoutubeError> {
    std::fs::create_dir_all(dest_dir)?;
    let before = listing(dest_dir);

    let mut child = Command::new(bin)
        .args(download_args(url, dest_dir))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let stderr = child.stderr.take().expect("piped stderr");
    let stderr_thread = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = BufReader::new(stderr).read_to_string(&mut text);
        text
    });

    let stdout = child.stdout.take().expect("piped stdout");
    let reader = BufReader::new(stdout);
    for line in reader.lines() {
        let line = line?;
        if let Some(p) = parse_progress(&line) {
            progress(p);
        }
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            clean_new_files(dest_dir, &before);
            return Err(YoutubeError::Cancelled);
        }
    }

    let stderr_text = stderr_thread.join().unwrap_or_default();
    let status = child.wait()?;
    if !status.success() {
        clean_new_files(dest_dir, &before);
        return Err(classify_failure(&last_line(&stderr_text)));
    }

    listing(dest_dir)
        .into_iter()
        .find(|p| !before.contains(p) && p.extension().is_some_and(|e| e != "part"))
        .ok_or_else(|| YoutubeError::Failed("yt-dlp wrote no output file".into()))
}

fn listing(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    paths
}

fn clean_new_files(dir: &Path, before: &[PathBuf]) {
    for path in listing(dir) {
        if !before.contains(&path) {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_url_covers_the_supported_arches() {
        assert!(binary_url("x86_64").unwrap().ends_with("yt-dlp_linux"));
        assert!(
            binary_url("aarch64")
                .unwrap()
                .ends_with("yt-dlp_linux_aarch64")
        );
        assert!(binary_url("riscv64").is_none());
    }

    #[test]
    fn download_args_request_the_best_video_stream() {
        let args = download_args("https://youtu.be/abc", std::path::Path::new("/out"));
        let joined = args.join(" ");
        assert!(joined.contains("-f bv*/b"), "{joined}");
        assert!(joined.contains("--no-playlist"), "{joined}");
        assert!(joined.contains("--newline"), "{joined}");
        assert!(joined.contains("/out/%(id)s.%(ext)s"), "{joined}");
        assert_eq!(args.last().unwrap(), "https://youtu.be/abc");
    }

    #[test]
    fn parse_progress_reads_the_template_lines() {
        let p = parse_progress("dl:42.7%:00:31").expect("progress");
        assert!((p.percent - 42.7).abs() < 1e-6);
        assert_eq!(p.eta.as_deref(), Some("00:31"));

        let p = parse_progress("dl:  7.0%:NA").expect("progress");
        assert!((p.percent - 7.0).abs() < 1e-6);
        assert_eq!(p.eta, None);

        assert!(parse_progress("[youtube] abc: Downloading webpage").is_none());
        assert!(parse_progress("dl:NA%:NA").is_none());
    }

    #[test]
    fn parse_info_reads_the_dump_json_fields() {
        let json = r#"{"id":"dQw4w9WgXcQ","title":"Test Clip","duration":212.0,"extra":1}"#;
        let info = parse_info(json).expect("info");
        assert_eq!(info.id, "dQw4w9WgXcQ");
        assert_eq!(info.title, "Test Clip");
        assert!((info.duration_s - 212.0).abs() < 1e-6);
    }

    #[test]
    fn parse_info_rejects_a_missing_id() {
        assert!(parse_info(r#"{"title":"no id"}"#).is_err());
        assert!(parse_info("not json").is_err());
    }

    #[test]
    fn parse_info_tolerates_a_live_stream_without_duration() {
        let info = parse_info(r#"{"id":"live1","title":"Live"}"#).expect("info");
        assert_eq!(info.duration_s, 0.0);
    }

    #[test]
    fn a_signature_failure_is_reported_as_stale() {
        let err = classify_failure("ERROR: unable to extract player signature nsig");
        assert!(matches!(err, YoutubeError::Stale(_)), "{err:?}");
        let err = classify_failure("ERROR: Private video. Sign in if you've been granted access");
        assert!(matches!(err, YoutubeError::Failed(_)), "{err:?}");
    }
}
