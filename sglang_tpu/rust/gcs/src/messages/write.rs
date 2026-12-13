//! BidiWriteObject messages and checksums.

use bytes::{BufMut, Bytes, BytesMut};

use super::{decode_object_meta, ObjectMeta};
use crate::wire::*;

/// Maximum payload size per `BidiWriteObjectRequest` message (2 MiB), the GCS v2 API limit
/// (`ServiceConstants.MAX_WRITE_CHUNK_BYTES`).
pub const MAX_WRITE_CHUNK_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub struct FirstWriteSpec<'a> {
    pub bucket: &'a str,
    pub object: &'a str,
    /// Fail instead of replacing an existing object (if_generation_match = 0).
    pub create_only: bool,
}

/// Build owned messages before handing the stream to tonic. A transport task
/// can outlive the caller's buffer if a write times out.
pub fn encode_page_write(
    spec: FirstWriteSpec<'_>,
    page: &[u8],
    full_crc: Option<u32>,
    appendable: bool,
) -> Vec<Bytes> {
    let chunks = page.chunks(MAX_WRITE_CHUNK_BYTES);
    let count = chunks.len();
    chunks
        .enumerate()
        .map(|(i, chunk)| {
            let last = i + 1 == count;
            encode_bidi_write_request(
                (i == 0).then_some(spec),
                (i * MAX_WRITE_CHUNK_BYTES) as i64,
                chunk,
                last,
                full_crc.filter(|_| last),
                appendable,
            )
        })
        .collect()
}

/// Encodes a single `BidiWriteObjectRequest` message into `Bytes` with single-pass payload placement.
/// The first message of an object carries the spec. `appendable` asks for an appendable object
/// (a Rapid bucket accepts nothing else, a regional bucket rejects it). `finish` marks the last
/// message: it finishes the write with `full_object_crc32c` (default: this payload's), and for
/// an appendable object also flushes and asks for the object state.
pub fn encode_bidi_write_request(
    first_spec: Option<FirstWriteSpec<'_>>,
    write_offset: i64,
    payload: &[u8],
    finish: bool,
    full_object_crc32c: Option<u32>,
    appendable: bool,
) -> Bytes {
    let chunk_crc = crc32c::crc32c(payload);
    let mut prefix = Vec::with_capacity(192);

    if let Some(FirstWriteSpec {
        bucket,
        object,
        create_only,
    }) = first_spec
    {
        let mut obj_msg = Vec::with_capacity(64);
        put_str_field(1, object, &mut obj_msg);
        put_str_field(2, bucket, &mut obj_msg);

        let mut wspec = Vec::with_capacity(obj_msg.len() + 16);
        put_bytes_field(1, &obj_msg, &mut wspec);
        if create_only {
            put_varint_field(3, 0, &mut wspec);
        }
        if appendable {
            put_varint_field(9, 1, &mut wspec);
        }
        put_bytes_field(2, &wspec, &mut prefix);
    }

    if write_offset != 0 {
        put_varint_field(3, write_offset as u64, &mut prefix);
    }
    if finish {
        if appendable {
            put_varint_field(7, 1, &mut prefix);
            put_varint_field(8, 1, &mut prefix);
        }
        put_varint_field(9, 1, &mut prefix);
        let obj_crc = full_object_crc32c.unwrap_or(chunk_crc);
        put_tag(6, 2, &mut prefix);
        put_varint(5, &mut prefix);
        put_fixed32_field(1, obj_crc, &mut prefix);
    }

    let payload_len = payload.len();
    let mut buf = BytesMut::with_capacity(prefix.len() + 24 + payload_len);
    buf.put_slice(&prefix);

    if payload_len > 0 {
        let content_tag_and_len = 1 + varint_len(payload_len as u64);
        let checksummed_data_inner_len = 5 + content_tag_and_len + payload_len;

        put_tag(4, 2, &mut buf);
        put_varint(checksummed_data_inner_len as u64, &mut buf);
        // field 2: fixed32 crc32c
        put_tag(2, 5, &mut buf);
        buf.put_slice(&chunk_crc.to_le_bytes());
        // field 1: bytes content
        put_tag(1, 2, &mut buf);
        put_varint(payload_len as u64, &mut buf);
        buf.put_slice(payload);
    }

    buf.freeze()
}

/// A persisted byte count reports progress. Only a resource can confirm completion.
pub fn decode_write_resource(buf: &[u8]) -> Result<Option<ObjectMeta>, String> {
    let mut resource = None;
    let mut pos = 0;
    while pos < buf.len() {
        let (field, wt) = read_tag(buf, &mut pos)?;
        match (field, wt) {
            (2, 2) => resource = Some(decode_object_meta(read_length_delimited(buf, &mut pos)?)?),
            _ => skip_field(buf, &mut pos, wt)?,
        }
    }
    Ok(resource)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Top-level varint fields of an encoded message (number -> value).
    fn varints(buf: &[u8]) -> std::collections::BTreeMap<u32, u64> {
        let (mut pos, mut out) = (0, std::collections::BTreeMap::new());
        while pos < buf.len() {
            let (f, w) = read_tag(buf, &mut pos).unwrap();
            if w == 0 {
                out.insert(f, read_varint(buf, &mut pos).unwrap());
            } else {
                skip_field(buf, &mut pos, w).unwrap();
            }
        }
        out
    }

    fn spec_of(buf: &[u8]) -> Vec<u8> {
        let mut pos = 0;
        while pos < buf.len() {
            let (f, w) = read_tag(buf, &mut pos).unwrap();
            if f == 2 && w == 2 {
                return read_length_delimited(buf, &mut pos).unwrap().to_vec();
            }
            skip_field(buf, &mut pos, w).unwrap();
        }
        Vec::new()
    }

    #[test]
    fn plain_writes_drop_the_appendable_fields() {
        let first = Some(FirstWriteSpec {
            bucket: "b",
            object: "o",
            create_only: true,
        });
        let plain = encode_bidi_write_request(first, 0, b"x", true, None, false);
        let appendable = encode_bidi_write_request(first, 0, b"x", true, None, true);
        // Spec: if_generation_match (3) in both, appendable (9) only when asked.
        assert_eq!(varints(&spec_of(&plain)).get(&9), None);
        assert_eq!(varints(&spec_of(&appendable)).get(&9), Some(&1));
        assert_eq!(varints(&spec_of(&plain)).get(&3), Some(&0));
        // Finish: finish_write (9) always, state_lookup (7) and flush (8) only when appendable.
        let (p, a) = (varints(&plain), varints(&appendable));
        assert_eq!((p.get(&7), p.get(&8), p.get(&9)), (None, None, Some(&1)));
        assert_eq!(
            (a.get(&7), a.get(&8), a.get(&9)),
            (Some(&1), Some(&1), Some(&1))
        );
    }
}
