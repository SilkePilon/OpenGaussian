use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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
    #[error("the downloaded yt-dlp failed verification: {0}")]
    Verify(String),
    #[error("cancelled")]
    Cancelled,
    #[error("another yt-dlp installation is already running")]
    Busy,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

const SPAWN_ATTEMPTS: u32 = 10;
const SPAWN_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(25);

fn spawn_retrying<T>(mut attempt: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    let mut tries = 1;
    loop {
        match attempt() {
            Err(err)
                if err.kind() == std::io::ErrorKind::ExecutableFileBusy
                    && tries < SPAWN_ATTEMPTS =>
            {
                tries += 1;
                std::thread::sleep(SPAWN_RETRY_DELAY);
            }
            other => return other,
        }
    }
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

/// yt-dlp release fetched by [`install`]. The binary is pinned and checked
/// against the SHA-256 published in that release's `SHA2-256SUMS` (whose GPG
/// signature by the yt-dlp signing key, fingerprint
/// AC0C BBE6 848D 6A87 3464 AF4E 57CF 6593 3B5A 7581, was verified when the
/// hashes below were copied). Later updates go through `yt-dlp -U`
/// ([`update`]), yt-dlp's own updater.
///
/// To bump: pick a tag from https://github.com/yt-dlp/yt-dlp/releases,
/// `gpg --verify SHA2-256SUMS.sig SHA2-256SUMS`, and copy the
/// `yt-dlp_linux` / `yt-dlp_linux_aarch64` lines.
pub const YTDLP_VERSION: &str = "2026.11.23";

pub fn pinned_binary(arch: &str) -> Option<og_net::PinnedDownload> {
    match arch {
        "x86_64" => Some(og_net::PinnedDownload {
            url: "https://github.com/yt-dlp/yt-dlp/releases/download/2026.11.23/yt-dlp_linux",
            sha256: "249ddb058234276bc449b9cd9492aad9f133bda5923c61a9e39983ae114ef17d",
        }),
        "aarch64" => Some(og_net::PinnedDownload {
            url: "https://github.com/yt-dlp/yt-dlp/releases/download/2026.11.23/yt-dlp_linux_aarch64",
            sha256: "fb847a2e4a9ddc8cf5fcfb4bb7f42ba8969ecf72068def0278074f9d300bd13c",
        }),
        _ => None,
    }
}

pub fn binary_url(arch: &str) -> Option<&'static str> {
    pinned_binary(arch).map(|pin| pin.url)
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

static INSTALL_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

struct InFlightGuard;

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        INSTALL_IN_FLIGHT.store(false, Ordering::SeqCst);
    }
}

pub fn install(dest_dir: &Path, cancel: &AtomicBool) -> Result<PathBuf, YoutubeError> {
    if INSTALL_IN_FLIGHT.swap(true, Ordering::SeqCst) {
        return Err(YoutubeError::Busy);
    }
    let _guard = InFlightGuard;
    let arch = std::env::consts::ARCH;
    let pin = pinned_binary(arch)
        .ok_or_else(|| YoutubeError::Download(format!("unsupported architecture {arch}")))?;
    std::fs::create_dir_all(dest_dir)?;

    let agent = og_net::agent(
        std::time::Duration::from_secs(20),
        std::time::Duration::from_secs(300),
    );
    // Nothing is written to disk, let alone executed, unless the hash matches.
    let bytes = og_net::fetch_verified(&agent, &pin).map_err(|e| match e {
        og_net::FetchError::Checksum { .. } => YoutubeError::Verify(e.to_string()),
        other => YoutubeError::Download(other.to_string()),
    })?;
    if cancel.load(Ordering::Relaxed) {
        return Err(YoutubeError::Cancelled);
    }

    let tmp = dest_dir.join("yt-dlp.partial");
    std::fs::write(&tmp, &bytes)?;
    make_executable(&tmp)?;
    let final_path = dest_dir.join("yt-dlp");
    std::fs::rename(&tmp, &final_path)?;
    if let Err(err) = verify_binary(&final_path) {
        let _ = std::fs::remove_file(&final_path);
        return Err(err);
    }
    Ok(final_path)
}

fn verify_binary(bin: &Path) -> Result<String, YoutubeError> {
    let output = spawn_retrying(|| Command::new(bin).arg("--version").output()).map_err(|e| {
        YoutubeError::Verify(format!("{} could not be executed: {e}", bin.display()))
    })?;
    if !output.status.success() {
        return Err(YoutubeError::Verify(last_line(&String::from_utf8_lossy(
            &output.stderr,
        ))));
    }
    let version = last_line(&String::from_utf8_lossy(&output.stdout));
    if !is_plausible_version(&version) {
        return Err(YoutubeError::Verify(format!(
            "--version printed {version:?} instead of a yt-dlp version"
        )));
    }
    Ok(version)
}

fn is_plausible_version(text: &str) -> bool {
    let text = text.trim();
    text.len() <= 64
        && text.starts_with(|c: char| c.is_ascii_digit())
        && text
            .chars()
            .all(|c| c.is_ascii_graphic() || c == ' ' || c == '\t')
}

fn make_executable(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = std::fs::metadata(path)?.permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms)
}

pub fn update(bin: &Path) -> Result<String, YoutubeError> {
    let output = spawn_retrying(|| Command::new(bin).arg("-U").output())?;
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
    let output = spawn_retrying(|| {
        Command::new(bin)
            .args(["--dump-json", "--no-playlist", "--no-warnings", url])
            .output()
    })?;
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

pub fn existing_download(dest_dir: &Path, id: &str) -> Option<PathBuf> {
    if id.is_empty() {
        return None;
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(dest_dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_stem().is_some_and(|s| s == id)
                && p.extension().is_none_or(|e| e != "part")
                && std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0)
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

pub fn download(
    bin: &Path,
    url: &str,
    dest_dir: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<PathBuf, YoutubeError> {
    std::fs::create_dir_all(dest_dir)?;
    let staging = dest_dir.join(staging_name());
    std::fs::create_dir(&staging)?;
    let staging = StagingGuard(staging);
    run_download(bin, url, staging.path(), cancel, progress)
        .and_then(|()| promote(staging.path(), dest_dir))
}

struct StagingGuard(PathBuf);

impl StagingGuard {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

fn staging_name() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let seq = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(".og-ytdlp-{}-{nanos}-{seq}", std::process::id())
}

fn run_download(
    bin: &Path,
    url: &str,
    staging: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<(), YoutubeError> {
    let mut child = spawn_retrying(|| {
        Command::new(bin)
            .args(download_args(url, staging))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
    })?;

    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let child = Mutex::new(child);
    let done = AtomicBool::new(false);

    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                if cancel.load(Ordering::Relaxed) {
                    if let Ok(mut child) = child.lock() {
                        let _ = child.kill();
                    }
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        });

        let stderr_thread = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = BufReader::new(stderr).read_to_string(&mut text);
            text
        });

        let pumped = pump_progress(stdout, cancel, progress);
        let result = match pumped {
            Err(err) => {
                if let Ok(mut child) = child.lock() {
                    let _ = child.kill();
                }
                let _ = wait_without_holding_the_lock(&child);
                let _ = stderr_thread.join();
                Err(err)
            }
            Ok(()) => match wait_without_holding_the_lock(&child) {
                Err(err) => {
                    let _ = stderr_thread.join();
                    Err(YoutubeError::Io(err))
                }
                Ok(status) => {
                    let stderr_text = stderr_thread.join().unwrap_or_default();
                    match status {
                        _ if cancel.load(Ordering::Relaxed) => Err(YoutubeError::Cancelled),
                        s if s.success() => Ok(()),
                        _ => Err(classify_failure(&last_line(&stderr_text))),
                    }
                }
            },
        };
        done.store(true, Ordering::Relaxed);
        result
    })
}

const WAIT_POLL_DELAY: std::time::Duration = std::time::Duration::from_millis(20);

fn wait_without_holding_the_lock(
    child: &Mutex<std::process::Child>,
) -> std::io::Result<std::process::ExitStatus> {
    loop {
        if let Some(status) = child.lock().expect("child lock").try_wait()? {
            return Ok(status);
        }
        std::thread::sleep(WAIT_POLL_DELAY);
    }
}

fn pump_progress(
    stdout: std::process::ChildStdout,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<(), YoutubeError> {
    let mut reader = BufReader::new(stdout);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        if reader.read_until(b'\n', &mut buf)? == 0 {
            return Ok(());
        }
        let line = String::from_utf8_lossy(&buf);
        if let Some(p) = parse_progress(line.trim_end_matches(['\r', '\n'])) {
            progress(p);
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(YoutubeError::Cancelled);
        }
    }
}

fn promote(staging: &Path, dest_dir: &Path) -> Result<PathBuf, YoutubeError> {
    let mut produced: Vec<PathBuf> = std::fs::read_dir(staging)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_none_or(|e| e != "part"))
        .collect();
    produced.sort();
    let source = produced
        .into_iter()
        .next()
        .ok_or_else(|| YoutubeError::Failed("yt-dlp wrote no output file".into()))?;
    let name = source
        .file_name()
        .ok_or_else(|| YoutubeError::Failed("yt-dlp wrote an unnamed output file".into()))?;
    let final_path = dest_dir.join(name);
    std::fs::rename(&source, &final_path)?;
    Ok(final_path)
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
    fn the_binary_is_pinned_to_a_release_and_a_sha256() {
        for arch in ["x86_64", "aarch64"] {
            let pin = pinned_binary(arch).unwrap();
            assert!(
                pin.url
                    .contains(&format!("/releases/download/{YTDLP_VERSION}/")),
                "{arch}: {}",
                pin.url
            );
            assert!(!pin.url.contains("/latest/"), "{arch}: {}", pin.url);
            assert!(og_net::is_sha256_hex(pin.sha256), "{arch}: {}", pin.sha256);
        }
        assert_ne!(
            pinned_binary("x86_64").unwrap().sha256,
            pinned_binary("aarch64").unwrap().sha256
        );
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

    fn fake_ytdlp(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}")).unwrap();
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).unwrap();
        path
    }

    fn ytdlp_script(body: &str) -> String {
        format!(
            "out=\"\"\nprev=\"\"\nfor a in \"$@\"; do\n  if [ \"$prev\" = -o ]; then out=\"$a\"; fi\n  prev=\"$a\"\ndone\ndir=$(dirname \"$out\")\n{body}"
        )
    }

    #[test]
    fn download_moves_the_produced_file_out_of_its_staging_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("dest");
        let bin = fake_ytdlp(
            tmp.path(),
            "yt-dlp",
            &ytdlp_script(
                "echo 'dl: 50.0%:00:10'\necho 'dl:100.0%:NA'\nprintf video > \"$dir/clip.mp4\"\nexit 0\n",
            ),
        );
        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        let path = download(&bin, "https://youtu.be/clip", &dest, &cancel, &mut |p| {
            seen.push(p.percent)
        })
        .expect("download");
        assert_eq!(path, dest.join("clip.mp4"));
        assert_eq!(std::fs::read(&path).unwrap(), b"video");
        assert_eq!(seen, vec![50.0, 100.0]);
        let leftovers: Vec<_> = std::fs::read_dir(&dest)
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(leftovers.len(), 1, "{leftovers:?}");
    }

    #[test]
    fn download_overwrites_an_existing_output_file() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("dest");
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::write(dest.join("clip.mp4"), b"stale").unwrap();
        let bin = fake_ytdlp(
            tmp.path(),
            "yt-dlp",
            &ytdlp_script("printf fresh > \"$dir/clip.mp4\"\nexit 0\n"),
        );
        let cancel = AtomicBool::new(false);
        let path = download(&bin, "u", &dest, &cancel, &mut |_| {}).expect("download");
        assert_eq!(path, dest.join("clip.mp4"));
        assert_eq!(std::fs::read(&path).unwrap(), b"fresh");
    }

    #[test]
    fn download_keeps_concurrent_calls_apart() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("dest");
        std::fs::create_dir_all(&dest).unwrap();
        let good = fake_ytdlp(
            tmp.path(),
            "good",
            &ytdlp_script("sleep 1\nprintf ok > \"$dir/good.mp4\"\nexit 0\n"),
        );
        let bad = fake_ytdlp(
            tmp.path(),
            "bad",
            "sleep 2\necho 'ERROR: Video unavailable' >&2\nexit 1\n",
        );
        let dest_a = dest.clone();
        let winner = std::thread::spawn(move || {
            let cancel = AtomicBool::new(false);
            download(&good, "u", &dest_a, &cancel, &mut |_| {})
        });
        let cancel = AtomicBool::new(false);
        let loser = download(&bad, "u", &dest, &cancel, &mut |_| {});
        assert!(matches!(loser, Err(YoutubeError::Failed(_))), "{loser:?}");
        let produced = winner.join().unwrap().expect("good download");
        assert_eq!(produced, dest.join("good.mp4"));
        assert!(
            produced.exists(),
            "the failing call deleted the other output"
        );
    }

    #[test]
    fn download_reports_a_missing_output_file() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("dest");
        let bin = fake_ytdlp(tmp.path(), "yt-dlp", "exit 0\n");
        let cancel = AtomicBool::new(false);
        let err = download(&bin, "u", &dest, &cancel, &mut |_| {}).unwrap_err();
        assert!(
            matches!(&err, YoutubeError::Failed(m) if m.contains("no output file")),
            "{err:?}"
        );
        assert_eq!(std::fs::read_dir(&dest).unwrap().count(), 0);
    }

    #[test]
    fn download_accepts_an_extensionless_output_and_ignores_part_files() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("dest");
        let bin = fake_ytdlp(
            tmp.path(),
            "yt-dlp",
            &ytdlp_script("printf p > \"$dir/zz.part\"\nprintf v > \"$dir/clip\"\nexit 0\n"),
        );
        let cancel = AtomicBool::new(false);
        let path = download(&bin, "u", &dest, &cancel, &mut |_| {}).expect("download");
        assert_eq!(path, dest.join("clip"));
    }

    #[test]
    fn download_cleans_up_after_a_failure() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("dest");
        let bin = fake_ytdlp(
            tmp.path(),
            "yt-dlp",
            &ytdlp_script(
                "printf junk > \"$dir/half.mp4.part\"\necho 'ERROR: unable to extract player response' >&2\nexit 1\n",
            ),
        );
        let cancel = AtomicBool::new(false);
        let err = download(&bin, "u", &dest, &cancel, &mut |_| {}).unwrap_err();
        assert!(matches!(err, YoutubeError::Stale(_)), "{err:?}");
        assert_eq!(std::fs::read_dir(&dest).unwrap().count(), 0);
    }

    #[test]
    fn download_survives_non_utf8_stdout_without_leaking_the_child() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("dest");
        let bin = fake_ytdlp(
            tmp.path(),
            "yt-dlp",
            &ytdlp_script(
                "printf 'dl: 10.0%%:NA\\n'\nprintf '\\377\\376bad\\n'\nprintf 'dl:100.0%%:NA\\n'\nprintf v > \"$dir/clip.mp4\"\nexit 0\n",
            ),
        );
        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        let path =
            download(&bin, "u", &dest, &cancel, &mut |p| seen.push(p.percent)).expect("download");
        assert_eq!(path, dest.join("clip.mp4"));
        assert_eq!(seen, vec![10.0, 100.0]);
    }

    #[test]
    fn a_stalled_download_still_honours_cancellation() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("dest");
        let bin = fake_ytdlp(
            tmp.path(),
            "yt-dlp",
            &ytdlp_script("echo 'dl:  1.0%:NA'\nexec sleep 30\n"),
        );
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            flag.store(true, Ordering::Relaxed);
        });
        let started = std::time::Instant::now();
        let err = download(&bin, "u", &dest, &cancel, &mut |_| {}).unwrap_err();
        assert!(matches!(err, YoutubeError::Cancelled), "{err:?}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "cancel waited for the stalled child"
        );
        assert_eq!(std::fs::read_dir(&dest).unwrap().count(), 0);
    }

    #[test]
    fn cancelling_after_the_pipes_close_does_not_wedge() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("dest");
        let bin = fake_ytdlp(
            tmp.path(),
            "yt-dlp",
            &ytdlp_script("echo 'dl:  1.0%:NA'\nexec 1>&-\nexec 2>&-\nexec sleep 30\n"),
        );
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            flag.store(true, Ordering::Relaxed);
        });
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = download(&bin, "u", &dest, &cancel, &mut |_| {});
            let _ = tx.send((result, std::fs::read_dir(&dest).map(|d| d.count())));
        });
        let (result, leftovers) = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("cancel wedged behind a child that closed its pipes but kept running");
        let err = result.unwrap_err();
        assert!(matches!(err, YoutubeError::Cancelled), "{err:?}");
        assert_eq!(leftovers.unwrap(), 0);
    }

    #[test]
    fn existing_download_finds_a_previously_downloaded_id() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(existing_download(tmp.path(), "abc"), None);
        std::fs::write(tmp.path().join("abc.mp4.part"), b"half").unwrap();
        std::fs::write(tmp.path().join("abcdef.mp4"), b"other").unwrap();
        std::fs::write(tmp.path().join("empty.mp4"), b"").unwrap();
        assert_eq!(existing_download(tmp.path(), "abc"), None);
        assert_eq!(existing_download(tmp.path(), "empty"), None);
        std::fs::write(tmp.path().join("abc.mp4"), b"video").unwrap();
        assert_eq!(
            existing_download(tmp.path(), "abc"),
            Some(tmp.path().join("abc.mp4"))
        );
        assert_eq!(existing_download(tmp.path(), "nope"), None);
        assert_eq!(existing_download(&tmp.path().join("absent"), "abc"), None);
    }

    #[test]
    fn verify_binary_accepts_a_yt_dlp_version() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = fake_ytdlp(tmp.path(), "yt-dlp", "echo 2025.06.30\nexit 0\n");
        assert_eq!(verify_binary(&bin).unwrap(), "2025.06.30");
    }

    #[test]
    fn verify_binary_rejects_an_html_interstitial() {
        let tmp = tempfile::tempdir().unwrap();
        let page = tmp.path().join("yt-dlp");
        std::fs::write(&page, "<html><body>Not Found</body></html>").unwrap();
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&page).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&page, perms).unwrap();
        let got = verify_binary(&page);
        assert!(
            matches!(got, Err(YoutubeError::Verify(_))),
            "an HTML page must not pass as a yt-dlp binary; got {got:?}"
        );
    }

    #[test]
    fn verify_binary_rejects_a_non_zero_exit_and_junk_output() {
        let tmp = tempfile::tempdir().unwrap();
        let broken = fake_ytdlp(tmp.path(), "broken", "echo 'boom' >&2\nexit 127\n");
        let got = verify_binary(&broken);
        assert!(matches!(got, Err(YoutubeError::Verify(_))), "{got:?}");
        let chatty = fake_ytdlp(tmp.path(), "chatty", "echo '<!DOCTYPE html>'\nexit 0\n");
        let got = verify_binary(&chatty);
        assert!(matches!(got, Err(YoutubeError::Verify(_))), "{got:?}");
        let got = verify_binary(&tmp.path().join("absent"));
        assert!(got.is_err(), "{got:?}");
    }

    #[test]
    fn a_signature_failure_is_reported_as_stale() {
        let err = classify_failure("ERROR: unable to extract player signature nsig");
        assert!(matches!(err, YoutubeError::Stale(_)), "{err:?}");
        let err = classify_failure("ERROR: Private video. Sign in if you've been granted access");
        assert!(matches!(err, YoutubeError::Failed(_)), "{err:?}");
    }

    #[test]
    fn install_returns_busy_when_concurrent_install_in_progress() {
        let was_inflight = INSTALL_IN_FLIGHT.swap(true, Ordering::SeqCst);
        let tmp = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let err = install(tmp.path(), &cancel).unwrap_err();
        assert!(matches!(err, YoutubeError::Busy), "{err:?}");
        INSTALL_IN_FLIGHT.store(was_inflight, Ordering::SeqCst);
    }

    /// Downloads the pinned yt-dlp (~35 MB). Run with
    /// `cargo test -p og-io youtube::tests::install_ -- --ignored`.
    #[test]
    #[ignore = "needs network"]
    fn install_fetches_and_verifies_the_pinned_release() {
        let tmp = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let bin = install(tmp.path(), &cancel).expect("install");
        assert_eq!(verify_binary(&bin).unwrap(), YTDLP_VERSION);
    }

    #[test]
    #[ignore = "needs network"]
    fn a_download_with_the_wrong_hash_is_refused() {
        let pin = og_net::PinnedDownload {
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            ..pinned_binary(std::env::consts::ARCH).unwrap()
        };
        let agent = og_net::agent(
            std::time::Duration::from_secs(20),
            std::time::Duration::from_secs(300),
        );
        let err = og_net::fetch_verified(&agent, &pin).unwrap_err();
        assert!(matches!(err, og_net::FetchError::Checksum { .. }), "{err}");
    }

    #[test]
    fn in_flight_guard_clears_install_flag() {
        let was_inflight = INSTALL_IN_FLIGHT.swap(true, Ordering::SeqCst);
        {
            let _guard = InFlightGuard;
        }
        let still_set = INSTALL_IN_FLIGHT.load(Ordering::SeqCst);
        assert!(!still_set, "{still_set}");
        INSTALL_IN_FLIGHT.store(was_inflight, Ordering::SeqCst);
    }
}
