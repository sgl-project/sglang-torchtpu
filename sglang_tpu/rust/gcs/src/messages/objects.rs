//! Object metadata, listings and name-based deletes.

use bytes::Bytes;

use super::ObjectMeta;
use crate::wire::*;

// Maximum number of entries requested per ListObjects RPC.
const MAX_LIST_PAGE_SIZE: u64 = 1000;

pub fn decode_object_meta(buf: &[u8]) -> Result<ObjectMeta, String> {
    let mut name = String::new();
    let mut generation = 0i64;
    let mut size = 0u64;
    let mut create_time_us = 0i64;
    let mut has_finalize_time = false;

    let mut pos = 0usize;
    while pos < buf.len() {
        let (field, wt) = read_tag(buf, &mut pos)?;
        match (field, wt) {
            (1, 2) => {
                name = std::str::from_utf8(read_length_delimited(buf, &mut pos)?)
                    .map_err(|_| "Invalid UTF-8 in GCS object name")?
                    .to_owned();
            }
            (3, 0) => generation = read_varint(buf, &mut pos)? as i64,
            (6, 0) => size = read_varint(buf, &mut pos)?,
            (36, 2) => {
                decode_timestamp_us(read_length_delimited(buf, &mut pos)?)?;
                has_finalize_time = true;
            }
            (14, 2) => create_time_us = decode_timestamp_us(read_length_delimited(buf, &mut pos)?)?,
            _ => skip_field(buf, &mut pos, wt)?,
        }
    }

    Ok(ObjectMeta {
        name,
        generation,
        size,
        has_finalize_time,
        create_time_us,
    })
}

/// A `google.protobuf.Timestamp` (seconds 1, nanos 2) as microseconds since the epoch.
fn decode_timestamp_us(buf: &[u8]) -> Result<i64, String> {
    let (mut secs, mut nanos) = (0i64, 0i64);
    let mut pos = 0usize;
    while pos < buf.len() {
        let (field, wt) = read_tag(buf, &mut pos)?;
        match (field, wt) {
            (1, 0) => secs = read_varint(buf, &mut pos)? as i64,
            (2, 0) => nanos = read_varint(buf, &mut pos)? as i64,
            _ => skip_field(buf, &mut pos, wt)?,
        }
    }
    if !(0..1_000_000_000).contains(&nanos) {
        return Err("Invalid timestamp nanoseconds".into());
    }
    secs.checked_mul(1_000_000)
        .and_then(|us| us.checked_add(nanos / 1000))
        .ok_or_else(|| "Object timestamp overflow".into())
}

/// GetObject and DeleteObject use the same bucket and key fields.
pub fn encode_object_request(bucket: &str, object: &str) -> Bytes {
    let mut out = Vec::with_capacity(112);
    put_str_field(1, bucket, &mut out);
    put_str_field(2, object, &mut out);
    Bytes::from(out)
}

pub fn encode_list_objects_request(bucket: &str, prefix: &str, page_token: Option<&str>) -> Bytes {
    let mut out = Vec::with_capacity(128);
    put_str_field(1, bucket, &mut out);
    put_varint_field(2, MAX_LIST_PAGE_SIZE, &mut out);
    if let Some(tok) = page_token.filter(|s| !s.is_empty()) {
        put_str_field(3, tok, &mut out);
    }
    put_str_field(6, prefix, &mut out);
    // read_mask (field 8, a FieldMask): only the fields a listing consumer reads, which keeps a
    // page of 1000 objects small. The default mask returns every metadata field.
    let mut mask = Vec::new();
    for path in ["name", "size", "create_time"] {
        put_str_field(1, path, &mut mask);
    }
    put_bytes_field(8, &mask, &mut out);
    Bytes::from(out)
}

/// Object name, size in bytes and creation time in Unix microseconds.
pub type ListedObject = (String, u64, i64);

#[derive(Clone, Debug, Default)]
pub struct ListObjectsPage {
    pub objects: Vec<ListedObject>,
    pub next_page_token: Option<String>,
}

pub fn decode_list_objects_response(buf: &[u8]) -> Result<ListObjectsPage, String> {
    let mut objects = Vec::new();
    let mut next_page_token = None;
    let mut pos = 0usize;
    while pos < buf.len() {
        let (field, wt) = read_tag(buf, &mut pos)?;
        match (field, wt) {
            (1, 2) => {
                let sub = read_length_delimited(buf, &mut pos)?;
                let meta = decode_object_meta(sub)?;
                objects.push((meta.name, meta.size, meta.create_time_us));
            }
            (3, 2) => {
                let tok =
                    String::from_utf8_lossy(read_length_delimited(buf, &mut pos)?).into_owned();
                if !tok.is_empty() {
                    next_page_token = Some(tok);
                }
            }
            _ => skip_field(buf, &mut pos, wt)?,
        }
    }
    Ok(ListObjectsPage {
        objects,
        next_page_token,
    })
}
