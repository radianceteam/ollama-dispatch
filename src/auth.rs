//! Key to client: sha256 of the presented key, compared in constant time with every client's hash.

use crate::config::Client;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

pub fn bearer_token(header: Option<&str>) -> Option<&str> {
    let h = header?.trim();
    let (scheme, rest) = h.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let t = rest.trim();
    if t.is_empty() {
        None
    } else {
        Some(t)
    }
}

/// Index of the client whose key this is. Every client is compared, with no early exit.
pub fn find_client(clients: &[Client], key: &str) -> Option<usize> {
    let digest: [u8; 32] = Sha256::digest(key.as_bytes()).into();
    let mut found = None;
    for (i, c) in clients.iter().enumerate() {
        if bool::from(c.key_hash.ct_eq(&digest)) {
            found = Some(i);
        }
    }
    found
}
