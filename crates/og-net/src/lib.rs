//! HTTPS for OpenGaussian's own downloads (yt-dlp, micromamba).
//!
//! Two jobs:
//!
//! * **Post-quantum TLS.** Connections use rustls with the aws-lc-rs crypto
//!   provider. Built with `prefer-post-quantum`, its first key-exchange group
//!   is the hybrid X25519MLKEM768, so a recorded session cannot be decrypted
//!   later by a quantum computer. Servers without ML-KEM still get X25519.
//! * **Integrity.** Executables are only fetched from a pinned release URL and
//!   are rejected unless their SHA-256 matches the value published with that
//!   release. TLS alone does not protect against a compromised release or
//!   mirror.

use std::io::Read;
use std::sync::Arc;
use std::time::Duration;

use sha2::{Digest, Sha256};

/// The rustls crypto provider for every connection OpenGaussian makes.
pub fn crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::aws_lc_rs::default_provider())
}

/// Installs aws-lc-rs as the process-wide rustls provider.
///
/// Some dependencies (the rerun stack) also compile rustls with `ring`. With
/// two providers compiled in, rustls cannot pick a default on its own, so any
/// library that builds a `ClientConfig` without naming a provider would fail.
/// Installing one at startup makes those fall back to aws-lc-rs as well.
/// Calling it more than once is harmless.
pub fn install_default_crypto_provider() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
}

/// A blocking HTTPS agent that uses [`crypto_provider`].
pub fn agent(connect_timeout: Duration, global_timeout: Duration) -> ureq::Agent {
    use ureq::tls::{TlsConfig, TlsProvider};
    ureq::Agent::config_builder()
        .timeout_connect(Some(connect_timeout))
        .timeout_global(Some(global_timeout))
        .tls_config(
            TlsConfig::builder()
                .provider(TlsProvider::Rustls)
                .unversioned_rustls_crypto_provider(crypto_provider())
                .build(),
        )
        .build()
        .into()
}

/// A release artifact at a fixed URL with its published SHA-256.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedDownload {
    pub url: &'static str,
    /// Lower-case hex SHA-256, copied from the upstream release's checksums.
    pub sha256: &'static str,
}

#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    #[error("{0}")]
    Http(String),
    #[error("{url} is larger than {limit} bytes")]
    TooLarge { url: String, limit: u64 },
    #[error("SHA-256 mismatch for {url}: expected {expected}, got {actual}")]
    Checksum {
        url: String,
        expected: String,
        actual: String,
    },
}

/// Largest artifact we are willing to buffer in memory.
pub const MAX_DOWNLOAD_BYTES: u64 = 256 * 1024 * 1024;

/// Downloads `pin.url` and returns the bytes only if their SHA-256 matches
/// `pin.sha256`.
pub fn fetch_verified(agent: &ureq::Agent, pin: &PinnedDownload) -> Result<Vec<u8>, FetchError> {
    let mut response = agent
        .get(pin.url)
        .call()
        .map_err(|e| FetchError::Http(e.to_string()))?;
    let mut bytes = Vec::new();
    response
        .body_mut()
        .as_reader()
        .take(MAX_DOWNLOAD_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| FetchError::Http(e.to_string()))?;
    if bytes.len() as u64 > MAX_DOWNLOAD_BYTES {
        return Err(FetchError::TooLarge {
            url: pin.url.to_owned(),
            limit: MAX_DOWNLOAD_BYTES,
        });
    }
    verify_sha256(&bytes, pin.sha256).map_err(|actual| FetchError::Checksum {
        url: pin.url.to_owned(),
        expected: pin.sha256.to_owned(),
        actual,
    })?;
    Ok(bytes)
}

/// Lower-case hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `Ok(())` if `bytes` hash to `expected` (hex, case-insensitive); otherwise
/// the actual hash.
pub fn verify_sha256(bytes: &[u8], expected: &str) -> Result<(), String> {
    let actual = sha256_hex(bytes);
    if actual.eq_ignore_ascii_case(expected.trim()) {
        Ok(())
    } else {
        Err(actual)
    }
}

/// True for a 64-character lower-case hex string.
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_prefers_hybrid_post_quantum_key_exchange() {
        let provider = crypto_provider();
        let first = provider.kx_groups.first().expect("kx groups");
        assert_eq!(first.name(), rustls::NamedGroup::X25519MLKEM768);
        // Classical fallback stays available for servers without ML-KEM.
        assert!(
            provider
                .kx_groups
                .iter()
                .any(|g| g.name() == rustls::NamedGroup::X25519)
        );
    }

    #[test]
    fn sha256_matches_the_fips_180_test_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(
            verify_sha256(
                b"abc",
                "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD"
            )
            .is_ok()
        );
    }

    #[test]
    fn a_mismatched_hash_is_rejected_with_the_actual_value() {
        let err = verify_sha256(b"tampered", &"0".repeat(64)).unwrap_err();
        assert_eq!(err, sha256_hex(b"tampered"));
    }

    #[test]
    fn is_sha256_hex_accepts_only_lower_case_64_hex() {
        assert!(is_sha256_hex(&sha256_hex(b"")));
        assert!(!is_sha256_hex("abc"));
        assert!(!is_sha256_hex(&"A".repeat(64)));
    }

    /// Needs network: Cloudflare's trace endpoint reports the negotiated key
    /// exchange. Run with `cargo test -p og-net -- --ignored`.
    #[test]
    #[ignore = "needs network"]
    fn live_handshake_negotiates_x25519mlkem768() {
        let agent = agent(Duration::from_secs(10), Duration::from_secs(20));
        let body = agent
            .get("https://www.cloudflare.com/cdn-cgi/trace")
            .call()
            .expect("request")
            .body_mut()
            .read_to_string()
            .expect("body");
        assert!(body.lines().any(|l| l == "kex=X25519MLKEM768"), "{body}");
    }
}
