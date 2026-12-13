//! GCS v2 messages. Read results point into the original response buffer.
//! Writes append the caller's payload directly to the encoded header.

mod objects;
mod read;
mod redirect;
mod write;

pub use objects::*;
pub use read::*;
pub use redirect::*;
pub use write::*;

pub(crate) const BIDI_READ_OBJECT_PATH: &str = "/google.storage.v2.Storage/BidiReadObject";
pub(crate) const READ_OBJECT_PATH: &str = "/google.storage.v2.Storage/ReadObject";
pub(crate) const BIDI_WRITE_OBJECT_PATH: &str = "/google.storage.v2.Storage/BidiWriteObject";
pub(crate) const GET_OBJECT_PATH: &str = "/google.storage.v2.Storage/GetObject";
pub(crate) const DELETE_OBJECT_PATH: &str = "/google.storage.v2.Storage/DeleteObject";
pub(crate) const LIST_OBJECTS_PATH: &str = "/google.storage.v2.Storage/ListObjects";

/// The method used for route discovery must match the RPC that opens the stream.
pub(crate) fn read_rpc_path(appendable: bool) -> &'static str {
    if appendable {
        BIDI_READ_OBJECT_PATH
    } else {
        READ_OBJECT_PATH
    }
}

pub fn normalize_bucket(bucket: &str) -> &str {
    let bucket = bucket.trim();
    bucket
        .strip_prefix("gs://")
        .unwrap_or(bucket)
        .trim_end_matches('/')
}

/// Formats the canonical GCS bucket path `projects/_/buckets/{bucket}`.
#[inline]
pub fn canonical_bucket_name(bucket: &str) -> String {
    let trimmed = normalize_bucket(bucket);
    if trimmed.starts_with("projects/") {
        trimmed.to_string()
    } else {
        format!("projects/_/buckets/{trimmed}")
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObjectMeta {
    pub name: String,
    pub generation: i64,
    pub size: u64,
    /// Presence of Object.finalize_time. Rapid exposes metadata during uploads.
    pub has_finalize_time: bool,
    /// Creation time in microseconds since the epoch (0 when the server sent none).
    pub create_time_us: i64,
}

impl ObjectMeta {
    pub fn is_complete(&self, appendable: bool) -> bool {
        !appendable || self.has_finalize_time
    }
}
