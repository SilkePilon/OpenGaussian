//! GLB writer tests for KHR_gaussian_splatting.

use og_io::export::SplatBuffers;
use og_io::export::gltf::write_glb;

fn sample_splats(sh_degree: u8) -> SplatBuffers {
    let n = 16;
    let dim = match sh_degree {
        0 => 0,
        1 => 3,
        2 => 8,
        _ => 15,
    };
    let mut s = SplatBuffers {
        sh_degree,
        ..Default::default()
    };
    for i in 0..n {
        let f = i as f32;
        s.means.push([f, -f, f * 0.5]);
        s.scales.push([-4.0, -3.0, -5.0]);
        s.rotations.push([0.0, 0.0, 0.0, 1.0]);
        s.alphas.push(f * 0.2 - 1.5);
        s.colors.push([0.1, 0.2, 0.3]);
        for k in 0..dim * 3 {
            s.sh.push((i * dim * 3 + k) as f32 * 0.001);
        }
    }
    s
}

fn write_to_vec(splats: &SplatBuffers) -> Vec<u8> {
    let mut out = Vec::new();
    write_glb(&mut out, splats).expect("write_glb failed");
    out
}

/// Split a GLB into its parsed JSON chunk and its binary chunk.
fn split_glb(glb: &[u8]) -> (serde_json::Value, Vec<u8>) {
    assert_eq!(&glb[0..4], b"glTF", "magic");
    assert_eq!(
        u32::from_le_bytes(glb[4..8].try_into().unwrap()),
        2,
        "version"
    );
    assert_eq!(
        u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize,
        glb.len(),
        "header length must match the file size"
    );

    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    assert_eq!(&glb[16..20], b"JSON", "first chunk must be JSON");
    assert_eq!(json_len % 4, 0, "JSON chunk must be 4-byte aligned");
    let json_end = 20 + json_len;
    let json: serde_json::Value =
        serde_json::from_slice(&glb[20..json_end]).expect("JSON chunk is not valid JSON");

    let bin_len = u32::from_le_bytes(glb[json_end..json_end + 4].try_into().unwrap()) as usize;
    assert_eq!(&glb[json_end + 4..json_end + 8], b"BIN\0", "second chunk");
    assert_eq!(bin_len % 4, 0, "BIN chunk must be 4-byte aligned");
    let bin = glb[json_end + 8..json_end + 8 + bin_len].to_vec();
    (json, bin)
}

#[test]
fn declares_the_extension_as_required() {
    let (json, _) = split_glb(&write_to_vec(&sample_splats(0)));
    let used: Vec<&str> = json["extensionsUsed"]
        .as_array()
        .expect("extensionsUsed")
        .iter()
        .map(|v| v.as_str().expect("string"))
        .collect();
    assert!(used.contains(&"KHR_gaussian_splatting"));
    let required: Vec<&str> = json["extensionsRequired"]
        .as_array()
        .expect("extensionsRequired")
        .iter()
        .map(|v| v.as_str().expect("string"))
        .collect();
    assert!(required.contains(&"KHR_gaussian_splatting"));
}

/// The scene node must carry the PLY -> glTF coordinate rotation.
///
/// [`SplatBuffers`] is PLY-space data; glTF's reference tooling
/// (splat-transform) bakes such data into identity space before writing GLB
/// and emits a bare `{ "mesh": 0 }` node. We keep the mesh-local data in PLY
/// space and put the 180-degree rotation about Z on the node instead, so the
/// world-space result matches. Dropping the rotation would silently ship a
/// scene that is upside-down relative to every other viewer, with nothing
/// else in the file to hint at it — hence this test.
#[test]
fn node_carries_the_ply_to_gltf_rotation() {
    let (json, _) = split_glb(&write_to_vec(&sample_splats(0)));
    let nodes = json["nodes"].as_array().expect("nodes");
    assert_eq!(nodes.len(), 1, "one node holds the whole splat mesh");
    assert_eq!(nodes[0]["mesh"], 0);

    let rotation: Vec<f64> = nodes[0]["rotation"]
        .as_array()
        .expect("node must have a rotation")
        .iter()
        .map(|v| v.as_f64().expect("float"))
        .collect();
    // glTF quaternions are [x, y, z, w]. 180 degrees about Z is
    // (0, 0, sin 90, cos 90) = (0, 0, 1, 0).
    assert_eq!(rotation, vec![0.0, 0.0, 1.0, 0.0], "180 degrees about Z");

    // Spell the rotation out as a matrix so the test fails on a quaternion
    // that is merely unit-length rather than the one we mean: R * (x, y, z)
    // must be (-x, -y, z).
    let (x, y, z, w) = (
        rotation[0] as f32,
        rotation[1] as f32,
        rotation[2] as f32,
        rotation[3] as f32,
    );
    let v = [1.0f32, 2.0, 3.0];
    // q * v * q^-1 for a unit quaternion.
    let t = [
        2.0 * (y * v[2] - z * v[1]),
        2.0 * (z * v[0] - x * v[2]),
        2.0 * (x * v[1] - y * v[0]),
    ];
    let rotated = [
        v[0] + w * t[0] + (y * t[2] - z * t[1]),
        v[1] + w * t[1] + (z * t[0] - x * t[2]),
        v[2] + w * t[2] + (x * t[1] - y * t[0]),
    ];
    for (got, want) in rotated.iter().zip([-1.0f32, -2.0, 3.0]) {
        assert!(
            (got - want).abs() < 1e-6,
            "rotation maps (1, 2, 3) to {rotated:?}, expected (-1, -2, 3)"
        );
    }

    assert_eq!(json["scenes"][0]["nodes"][0], 0, "the scene uses that node");
}

#[test]
fn primitive_is_points_with_required_attributes() {
    let (json, _) = split_glb(&write_to_vec(&sample_splats(0)));
    let prim = &json["meshes"][0]["primitives"][0];
    assert_eq!(prim["mode"], 0, "mode must be POINTS");
    let attrs = prim["attributes"].as_object().expect("attributes");
    for name in [
        "POSITION",
        "KHR_gaussian_splatting:ROTATION",
        "KHR_gaussian_splatting:SCALE",
        "KHR_gaussian_splatting:OPACITY",
        "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0",
    ] {
        assert!(attrs.contains_key(name), "missing attribute {name}");
    }
    let ext = &prim["extensions"]["KHR_gaussian_splatting"];
    assert_eq!(ext["kernel"], "ellipse");
    assert!(ext["colorSpace"].is_string());
}

#[test]
fn sh_degrees_are_complete_and_cumulative() {
    for (degree, expected) in [(0u8, 1usize), (1, 4), (2, 9), (3, 16)] {
        let (json, _) = split_glb(&write_to_vec(&sample_splats(degree)));
        let attrs = json["meshes"][0]["primitives"][0]["attributes"]
            .as_object()
            .expect("attributes");
        let sh_count = attrs
            .keys()
            .filter(|k| k.starts_with("KHR_gaussian_splatting:SH_DEGREE_"))
            .count();
        assert_eq!(sh_count, expected, "degree {degree} SH attribute count");
        // Every degree up to `degree` must be fully present.
        for d in 0..=degree {
            for m in 0..(2 * d + 1) {
                let key = format!("KHR_gaussian_splatting:SH_DEGREE_{d}_COEF_{m}");
                assert!(attrs.contains_key(&key), "missing {key}");
            }
        }
    }
}

#[test]
fn accessors_cover_the_bin_chunk_and_decode_correctly() {
    let splats = sample_splats(0);
    let (json, bin) = split_glb(&write_to_vec(&splats));
    let accessors = json["accessors"].as_array().expect("accessors");
    let views = json["bufferViews"].as_array().expect("bufferViews");

    for accessor in accessors {
        assert_eq!(accessor["count"], splats.means.len());
        let view = &views[accessor["bufferView"].as_u64().expect("view") as usize];
        let end =
            view["byteOffset"].as_u64().unwrap_or(0) + view["byteLength"].as_u64().expect("len");
        assert!(
            end as usize <= bin.len(),
            "bufferView runs past the BIN chunk"
        );
    }

    let read_floats = |accessor_index: usize, components: usize| -> Vec<f32> {
        let accessor = &accessors[accessor_index];
        let view = &views[accessor["bufferView"].as_u64().expect("view") as usize];
        let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().expect("len") as usize;
        bin[offset..offset + len]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
            .collect::<Vec<f32>>()
            .chunks_exact(components)
            .flatten()
            .copied()
            .collect()
    };

    let attrs = json["meshes"][0]["primitives"][0]["attributes"]
        .as_object()
        .expect("attributes");

    let positions = read_floats(attrs["POSITION"].as_u64().expect("index") as usize, 3);
    for (i, want) in splats.means.iter().enumerate() {
        for c in 0..3 {
            assert!((positions[i * 3 + c] - want[c]).abs() < 1e-6);
        }
    }

    // Scales are exponentiated out of log domain and must be non-negative.
    let scales = read_floats(
        attrs["KHR_gaussian_splatting:SCALE"]
            .as_u64()
            .expect("index") as usize,
        3,
    );
    for (i, want) in splats.scales.iter().enumerate() {
        for c in 0..3 {
            let got = scales[i * 3 + c];
            assert!(got >= 0.0, "scale must not be negative");
            assert!((got - want[c].exp()).abs() < 1e-5);
        }
    }

    // Opacity is sigmoid-decoded out of logit space.
    let opacity = read_floats(
        attrs["KHR_gaussian_splatting:OPACITY"]
            .as_u64()
            .expect("index") as usize,
        1,
    );
    for (i, logit) in splats.alphas.iter().enumerate() {
        let want = 1.0 / (1.0 + (-logit).exp());
        assert!((opacity[i] - want).abs() < 1e-6);
    }
}

/// glTF 2.0 core requires `min`/`max` on accessors referenced by POSITION.
/// (Not in the brief's tests; added after comparing against splat-transform's
/// own GLB output, which includes them.)
#[test]
fn position_accessor_declares_bounds() {
    let splats = sample_splats(0);
    let (json, _) = split_glb(&write_to_vec(&splats));
    let pos_index = json["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        .as_u64()
        .expect("index") as usize;
    let accessor = &json["accessors"][pos_index];
    let read3 = |key: &str| -> [f32; 3] {
        let arr = accessor[key]
            .as_array()
            .unwrap_or_else(|| panic!("POSITION accessor lacks {key}"));
        [0, 1, 2].map(|c| arr[c].as_f64().expect("number") as f32)
    };
    let (min, max) = (read3("min"), read3("max"));
    for c in 0..3 {
        let want_min = splats
            .means
            .iter()
            .map(|m| m[c])
            .fold(f32::INFINITY, f32::min);
        let want_max = splats
            .means
            .iter()
            .map(|m| m[c])
            .fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(min[c], want_min, "min[{c}]");
        assert_eq!(max[c], want_max, "max[{c}]");
    }
}

#[test]
fn rejects_inconsistent_buffers() {
    let mut splats = sample_splats(0);
    splats.colors.pop();
    let mut out = Vec::new();
    assert!(write_glb(&mut out, &splats).is_err());
}

#[test]
fn rejects_empty_input_without_panicking() {
    let mut out = Vec::new();
    let err = write_glb(&mut out, &SplatBuffers::default())
        .expect_err("an empty scene has nothing to export");
    assert!(err.to_string().contains("no splats"));
}
