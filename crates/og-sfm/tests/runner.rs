use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use og_sfm::runner::run_sfm;
use og_sfm::{Matcher, SfmBinaries, SfmError, SfmEvent, SfmPhase, SfmResult};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

fn images_bin(names: &[&str]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&(names.len() as u64).to_le_bytes());
    for (i, name) in names.iter().enumerate() {
        b.extend_from_slice(&(i as i32 + 1).to_le_bytes());
        for q in [1.0f64, 0.0, 0.0, 0.0] {
            b.extend_from_slice(&q.to_le_bytes());
        }
        for t in [0.1 * i as f64, 0.0, 2.0] {
            b.extend_from_slice(&t.to_le_bytes());
        }
        b.extend_from_slice(&1i32.to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.push(0);
        b.extend_from_slice(&2u64.to_le_bytes());
        for p in 0..2 {
            b.extend_from_slice(&(10.0 * p as f64).to_le_bytes());
            b.extend_from_slice(&(20.0 * p as f64).to_le_bytes());
            b.extend_from_slice(&(-1i64).to_le_bytes());
        }
    }
    b
}

fn cameras_bin() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1i32.to_le_bytes());
    b.extend_from_slice(&4i32.to_le_bytes());
    b.extend_from_slice(&320u64.to_le_bytes());
    b.extend_from_slice(&240u64.to_le_bytes());
    for p in [384.0f64, 384.0, 160.0, 120.0, 0.0, 0.0, 0.0, 0.0] {
        b.extend_from_slice(&p.to_le_bytes());
    }
    b
}

fn points3d_bin() -> Vec<u8> {
    0u64.to_le_bytes().to_vec()
}

#[tokio::test]
async fn fixture_bytes_parse_with_colmap_reader() {
    let bytes = images_bin(&["a.jpg", "b.jpg", "c.jpg"]);
    let reader = std::io::Cursor::new(bytes);
    let images = colmap_reader::read_images(reader, true, true)
        .await
        .unwrap();
    assert_eq!(images.len(), 3);
    assert_eq!(images[0].name, "a.jpg");
    assert_eq!(images[2].name, "c.jpg");
    assert_eq!(images[1].camera_id, 1);
    assert_eq!(images[1].points.as_ref().unwrap().xys.len(), 2);

    let reader = std::io::Cursor::new(cameras_bin());
    let cameras = colmap_reader::read_cameras(reader, true).await.unwrap();
    assert_eq!(cameras.len(), 1);
    assert_eq!(cameras[0].width, 320);

    let reader = std::io::Cursor::new(points3d_bin());
    let points = colmap_reader::read_points3d(reader, true, false)
        .await
        .unwrap();
    assert!(points.is_empty());
}

struct StubEnv {
    #[expect(dead_code, reason = "keeps the tempdir alive")]
    tmp: tempfile::TempDir,
    bins: SfmBinaries,
    images_dir: PathBuf,
    database: PathBuf,
    sparse_out: PathBuf,
    call_log: PathBuf,
}

const PROBE: &str = "#!/bin/sh\nif [ \"$1\" = help ]; then echo '  global_mapper'; exit 0; fi\n";

fn write_exec(path: &Path, content: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, content).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn colmap_stub_script(call_log: &Path, fixture_dir: &Path) -> String {
    format!(
        r#"#!/bin/sh
# `help` is the capability probe, not a pipeline step, so it stays out of the
# call log the assertions count.
if [ "$1" = "help" ]; then
  echo "  global_mapper"
  exit 0
fi
echo "colmap $*" >> "{log}"
case "$1" in
  feature_extractor)
    echo "starting feature extraction on stdout"
    for i in 1 2 3; do
      echo "I20260716 13:05:07.553131 1 feature_extraction.cc:258] Processed file [$i/3]" >&2
    done
    ;;
  sequential_matcher)
    echo "I20260716 13:05:31.689748 1 pairing.cc:433] Matching image [1/3]" >&2
    echo "I20260716 13:05:31.689772 1 pairing.cc:433] Matching image [2/3]" >&2
    echo "I20260716 13:05:31.689779 1 pairing.cc:433] Matching image [3/3]" >&2
    ;;
  exhaustive_matcher)
    echo "I20260716 13:05:07.835438 1 pairing.cc:201] Matching block [1/1, 1/1]" >&2
    ;;
  global_mapper)
    out=""
    prev=""
    for a in "$@"; do
      [ "$prev" = "--output_path" ] && out="$a"
      prev="$a"
    done
    if [ -z "$out" ]; then
      echo "global_mapper stub: no --output_path given" >&2
      exit 2
    fi
    mkdir -p "$out/0"
    cp "{fix}/images.bin" "{fix}/cameras.bin" "{fix}/points3D.bin" "$out/0/"
    echo "global mapping done"
    ;;
  *)
    echo "unexpected colmap subcommand: $1" >&2
    exit 2
    ;;
esac
exit 0
"#,
        log = call_log.display(),
        fix = fixture_dir.display()
    )
}

fn stub_env(n_images: usize, registered: usize) -> StubEnv {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let call_log = root.join("calls.log");

    let names: Vec<String> = (0..registered)
        .map(|i| format!("frame_{i:03}.jpg"))
        .collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let fixture_dir = root.join("model_fixture");
    fs::create_dir_all(&fixture_dir).unwrap();
    fs::write(fixture_dir.join("images.bin"), images_bin(&name_refs)).unwrap();
    fs::write(fixture_dir.join("cameras.bin"), cameras_bin()).unwrap();
    fs::write(fixture_dir.join("points3D.bin"), points3d_bin()).unwrap();

    let colmap = root.join("bin/colmap");
    write_exec(&colmap, &colmap_stub_script(&call_log, &fixture_dir));

    let images_dir = root.join("images");
    fs::create_dir_all(&images_dir).unwrap();
    for i in 0..n_images {
        fs::write(images_dir.join(format!("frame_{i:03}.jpg")), b"jpg").unwrap();
    }
    fs::write(images_dir.join("notes.txt"), b"not an image").unwrap();

    StubEnv {
        bins: SfmBinaries { colmap },
        images_dir,
        database: root.join("db.db"),
        sparse_out: root.join("sparse"),
        call_log,
        tmp,
    }
}

async fn run_with_events(
    env: &StubEnv,
    matcher: Matcher,
    cancel: CancellationToken,
) -> (Result<SfmResult, SfmError>, Vec<SfmEvent>) {
    let (tx, mut rx) = mpsc::channel(16);
    let collector = tokio::spawn(async move {
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        events
    });
    let result = run_sfm(
        &env.bins,
        &env.images_dir,
        &env.database,
        &env.sparse_out,
        matcher,
        tx,
        cancel,
    )
    .await;
    let events = collector.await.unwrap();
    (result, events)
}

#[tokio::test]
async fn happy_path_emits_phases_progress_and_result() {
    let env = stub_env(3, 3);
    let (result, events) =
        run_with_events(&env, Matcher::Sequential, CancellationToken::new()).await;

    let result = result.unwrap();
    assert_eq!(
        result,
        SfmResult {
            registered: 3,
            total: 3
        }
    );

    let phases: Vec<SfmPhase> = events
        .iter()
        .filter_map(|e| match e {
            SfmEvent::Phase(p) => Some(*p),
            _ => None,
        })
        .collect();
    assert_eq!(
        phases,
        vec![SfmPhase::Features, SfmPhase::Matching, SfmPhase::Mapping]
    );

    let progress: Vec<(u32, u32)> = events
        .iter()
        .filter_map(|e| match e {
            SfmEvent::Progress { done, total } => Some((*done, *total)),
            _ => None,
        })
        .collect();
    assert!(progress.contains(&(1, 3)), "progress: {progress:?}");
    assert!(progress.contains(&(3, 3)), "progress: {progress:?}");

    let logs: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            SfmEvent::Log(l) => Some(l.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        logs.iter()
            .any(|l| l.contains("starting feature extraction on stdout"))
    );
    assert!(logs.iter().any(|l| l.contains("Processed file [2/3]")));
    assert!(logs.iter().any(|l| l.contains("global mapping done")));

    let calls = fs::read_to_string(&env.call_log).unwrap();
    let lines: Vec<&str> = calls.lines().collect();
    assert_eq!(lines.len(), 3, "calls:\n{calls}");
    assert!(lines[0].starts_with("colmap feature_extractor"));
    assert!(lines[0].contains(&format!("--database_path {}", env.database.display())));
    assert!(lines[0].contains(&format!("--image_path {}", env.images_dir.display())));
    assert!(lines[0].contains("--ImageReader.single_camera 1"));
    assert!(lines[0].contains("--ImageReader.camera_model OPENCV"));
    assert!(
        !lines[0].contains("use_gpu"),
        "GPU flags must not be forced"
    );
    assert!(lines[1].starts_with("colmap sequential_matcher"));
    assert!(lines[1].contains(&format!("--database_path {}", env.database.display())));
    assert!(
        lines[2].starts_with("colmap global_mapper"),
        "mapping must run COLMAP's global mapper, not the retired glomap binary: {}",
        lines[2]
    );
    assert!(lines[2].contains(&format!("--image_path {}", env.images_dir.display())));
    assert!(lines[2].contains(&format!("--output_path {}", env.sparse_out.display())));
}

#[tokio::test]
async fn exhaustive_matcher_is_selected() {
    let env = stub_env(3, 3);
    let (result, _) = run_with_events(&env, Matcher::Exhaustive, CancellationToken::new()).await;
    result.unwrap();
    let calls = fs::read_to_string(&env.call_log).unwrap();
    assert!(
        calls
            .lines()
            .any(|l| l.starts_with("colmap exhaustive_matcher")),
        "calls:\n{calls}"
    );
}

#[tokio::test]
async fn failing_process_reports_phase_and_stderr_tail() {
    let env = stub_env(3, 3);
    write_exec(
        &env.bins.colmap,
        &format!(
            "{PROBE}\
             echo \"E0716 feature_extraction.cc:100] could not open database\" >&2\n\
             echo \"E0716 misc.cc:10] fatal: giving up\" >&2\n\
             exit 1\n"
        ),
    );

    let (result, _) = run_with_events(&env, Matcher::Sequential, CancellationToken::new()).await;
    match result {
        Err(SfmError::ProcessFailed { phase, stderr_tail }) => {
            assert_eq!(phase, SfmPhase::Features);
            assert!(
                stderr_tail.contains("fatal: giving up"),
                "tail: {stderr_tail}"
            );
            assert!(
                stderr_tail.contains("could not open database"),
                "tail: {stderr_tail}"
            );
        }
        other => panic!("expected ProcessFailed, got {other:?}"),
    }
}

#[tokio::test]
async fn a_colmap_without_the_global_mapper_is_refused_before_anything_runs() {
    let env = stub_env(3, 3);
    write_exec(
        &env.bins.colmap,
        &format!(
            "#!/bin/sh\n\
             echo \"colmap $*\" >> \"{log}\"\n\
             if [ \"$1\" = help ]; then echo '  hierarchical_mapper'; exit 0; fi\n\
             exit 0\n",
            log = env.call_log.display()
        ),
    );

    let (result, _) = run_with_events(&env, Matcher::Sequential, CancellationToken::new()).await;
    assert!(
        matches!(result, Err(SfmError::ColmapTooOld)),
        "got {result:?}"
    );

    let calls = fs::read_to_string(&env.call_log).unwrap_or_default();
    assert!(
        !calls.contains("feature_extractor"),
        "no pipeline step may run against an unusable COLMAP; calls:\n{calls}"
    );
}

#[tokio::test]
async fn cancel_kills_child_promptly() {
    let env = stub_env(3, 3);
    write_exec(
        &env.bins.colmap,
        &format!(
            "{PROBE}echo $$ > \"{pid}\"\nexec sleep 30\n",
            pid = env.call_log.with_file_name("stub.pid").display()
        ),
    );

    let cancel = CancellationToken::new();
    let fire = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        fire.cancel();
    });

    let start = Instant::now();
    let (result, _) = run_with_events(&env, Matcher::Sequential, cancel).await;
    let elapsed = start.elapsed();

    assert!(matches!(result, Err(SfmError::Cancelled)), "got {result:?}");
    assert!(elapsed < Duration::from_secs(2), "took {elapsed:?}");

    let pid: i32 = fs::read_to_string(env.call_log.with_file_name("stub.pid"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        !Path::new(&format!("/proc/{pid}")).exists(),
        "stub process {pid} still alive after cancel"
    );
}

#[tokio::test]
async fn cancel_wins_over_stalled_event_receiver() {
    let env = stub_env(3, 3);
    let pid_file = env.call_log.with_file_name("stub.pid");
    write_exec(
        &env.bins.colmap,
        &format!(
            "{PROBE}\
             echo $$ > \"{pid}\"\n\
             echo \"line one fills the channel\"\n\
             echo \"line two blocks the sender\"\n\
             echo \"line three for good measure\"\n\
             exec sleep 30\n",
            pid = pid_file.display()
        ),
    );

    let (tx, _stalled_rx) = mpsc::channel(1);
    let cancel = CancellationToken::new();
    let fire = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        fire.cancel();
    });

    let start = Instant::now();
    let result = run_sfm(
        &env.bins,
        &env.images_dir,
        &env.database,
        &env.sparse_out,
        Matcher::Sequential,
        tx,
        cancel,
    )
    .await;
    let elapsed = start.elapsed();

    assert!(matches!(result, Err(SfmError::Cancelled)), "got {result:?}");
    assert!(elapsed < Duration::from_secs(2), "took {elapsed:?}");

    let pid: i32 = fs::read_to_string(&pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        !Path::new(&format!("/proc/{pid}")).exists(),
        "stub process {pid} still alive after cancel"
    );
}

#[tokio::test]
async fn too_few_registered_by_ratio() {
    let env = stub_env(20, 3);
    let (result, _) = run_with_events(&env, Matcher::Sequential, CancellationToken::new()).await;
    match result {
        Err(SfmError::TooFewRegistered { registered, total }) => {
            assert_eq!((registered, total), (3, 20));
        }
        other => panic!("expected TooFewRegistered, got {other:?}"),
    }
}

#[tokio::test]
async fn too_few_registered_by_absolute_minimum() {
    let env = stub_env(3, 2);
    let (result, _) = run_with_events(&env, Matcher::Sequential, CancellationToken::new()).await;
    match result {
        Err(SfmError::TooFewRegistered { registered, total }) => {
            assert_eq!((registered, total), (2, 3));
        }
        other => panic!("expected TooFewRegistered, got {other:?}"),
    }
}

#[tokio::test]
#[ignore = "needs real SfM binaries and OPENGAUSSIAN_TEST_DATASET"]
async fn real_binaries_full_pipeline() {
    let dataset = std::env::var("OPENGAUSSIAN_TEST_DATASET")
        .expect("set OPENGAUSSIAN_TEST_DATASET to an image directory");
    let bins = og_sfm::discover::find_binaries().expect("SfM binaries not found");

    let tmp = tempfile::tempdir().unwrap();
    let (tx, mut rx) = mpsc::channel(64);
    let collector = tokio::spawn(async move {
        let mut n = 0usize;
        while let Some(ev) = rx.recv().await {
            if let SfmEvent::Phase(p) = &ev {
                eprintln!("phase: {p:?}");
            }
            n += 1;
        }
        n
    });

    let result = run_sfm(
        &bins,
        Path::new(&dataset),
        &tmp.path().join("db.db"),
        &tmp.path().join("sparse"),
        Matcher::Sequential,
        tx,
        CancellationToken::new(),
    )
    .await
    .expect("real SfM run failed");

    assert!(result.registered >= 3, "registered: {}", result.registered);
    assert!(collector.await.unwrap() > 0, "no events emitted");
}
