// Zero-copy Protobuf & gRPC wire codec for `google.storage.v2.Storage`.
//
// Avoids intermediate allocations on the hot data path:
// - `BidiReadObjectResponse` slices point directly into the received `bytes::Bytes` buffer.
// - `BidiWriteObjectRequest` encodes the header fields + CRC32C prefix and appends the
//   caller's raw slice directly into `BytesMut`.

use bytes::{Buf, BufMut, Bytes, BytesMut};
use std::collections::BTreeMap;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::Status;

/// Maximum payload size per `BidiWriteObjectRequest` message (2 MiB).
pub const MAX_WRITE_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Pass-through `tonic::codec::Codec` operating directly on raw protobuf `Bytes`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RawBytesCodec;

#[derive(Clone, Copy, Debug, Default)]
pub struct RawBytesEncoder;

#[derive(Clone, Copy, Debug, Default)]
pub struct RawBytesDecoder;

impl Codec for RawBytesCodec {
    type Encode = Bytes;
    type Decode = Bytes;
    type Encoder = RawBytesEncoder;
    type Decoder = RawBytesDecoder;

    fn encoder(&mut self) -> Self::Encoder {
        RawBytesEncoder
    }

    fn decoder(&mut self) -> Self::Decoder {
        RawBytesDecoder
    }
}

impl Encoder for RawBytesEncoder {
    type Item = Bytes;
    type Error = Status;

    #[inline]
    fn encode(&mut self, item: Self::Item, buf: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        buf.put_slice(&item);
        Ok(())
    }
}

impl Decoder for RawBytesDecoder {
    type Item = Bytes;
    type Error = Status;

    #[inline]
    fn decode(&mut self, buf: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Self::Error> {
        let len = buf.remaining();
        if len == 0 {
            return Ok(Some(Bytes::new()));
        }
        Ok(Some(buf.copy_to_bytes(len)))
    }
}

// ============================================================================
// Minimal Protobuf Wire Primitives
// ============================================================================

#[inline]
pub fn put_varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
pub fn put_varint_buf(mut v: u64, out: &mut BytesMut) {
    while v >= 0x80 {
        out.put_u8(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.put_u8(v as u8);
}

#[inline]
pub const fn varint_len(mut v: u64) -> usize {
    let mut len = 1usize;
    while v >= 0x80 {
        len += 1;
        v >>= 7;
    }
    len
}

#[inline]
pub fn put_tag(field_number: u32, wire_type: u8, out: &mut Vec<u8>) {
    put_varint(
        ((field_number as u64) << 3) | ((wire_type & 0x7) as u64),
        out,
    );
}

#[inline]
pub fn put_tag_buf(field_number: u32, wire_type: u8, out: &mut BytesMut) {
    put_varint_buf(
        ((field_number as u64) << 3) | ((wire_type & 0x7) as u64),
        out,
    );
}

#[inline]
pub fn put_bytes_field(field_number: u32, bytes: &[u8], out: &mut Vec<u8>) {
    put_tag(field_number, 2, out);
    put_varint(bytes.len() as u64, out);
    out.extend_from_slice(bytes);
}

#[inline]
pub fn put_str_field(field_number: u32, s: &str, out: &mut Vec<u8>) {
    if !s.is_empty() {
        put_bytes_field(field_number, s.as_bytes(), out);
    }
}

#[inline]
pub fn put_varint_field(field_number: u32, v: u64, out: &mut Vec<u8>) {
    put_tag(field_number, 0, out);
    put_varint(v, out);
}

#[inline]
pub fn put_fixed32_field(field_number: u32, v: u32, out: &mut Vec<u8>) {
    put_tag(field_number, 5, out);
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err("Protobuf varint truncated".to_string());
        }
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("Protobuf varint overflow".to_string());
        }
    }
}

#[inline]
pub fn read_tag(buf: &[u8], pos: &mut usize) -> Result<(u32, u8), String> {
    let v = read_varint(buf, pos)?;
    Ok(((v >> 3) as u32, (v & 0x7) as u8))
}

#[inline]
pub fn read_length_delimited<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a [u8], String> {
    let len = read_varint(buf, pos)? as usize;
    if *pos + len > buf.len() {
        return Err("Protobuf length-delimited field truncated".to_string());
    }
    let slice = &buf[*pos..*pos + len];
    *pos += len;
    Ok(slice)
}

#[inline]
pub fn skip_field(buf: &[u8], pos: &mut usize, wire_type: u8) -> Result<(), String> {
    match wire_type {
        0 => {
            let _ = read_varint(buf, pos)?;
        }
        1 => {
            if *pos + 8 > buf.len() {
                return Err("Protobuf fixed64 truncated".to_string());
            }
            *pos += 8;
        }
        2 => {
            let _ = read_length_delimited(buf, pos)?;
        }
        5 => {
            if *pos + 4 > buf.len() {
                return Err("Protobuf fixed32 truncated".to_string());
            }
            *pos += 4;
        }
        _ => return Err(format!("Unsupported Protobuf wire type {wire_type}")),
    }
    Ok(())
}

/// Formats the canonical GCS bucket path `projects/_/buckets/{bucket}`.
#[inline]
pub fn canonical_bucket_name(bucket: &str) -> String {
    let trimmed = bucket.trim().strip_prefix("gs://").unwrap_or(bucket.trim());
    let trimmed = trimmed.trim_end_matches('/');
    if trimmed.starts_with("projects/") {
        trimmed.to_string()
    } else {
        format!("projects/_/buckets/{trimmed}")
    }
}

// ============================================================================
// GCS v2 Object Metadata & Read/Write Messages
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObjectMeta {
    pub name: String,
    pub generation: i64,
    pub size: u64,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug)]
pub struct ReadRangeSpec {
    pub offset: u64,
    pub length: u64,
    pub read_id: u64,
}

/// Zero-copy slice reference inside a decoded `BidiReadObjectResponse`.
#[derive(Clone, Debug)]
pub struct ZeroCopyReadRangeSlice {
    pub read_id: u64,
    pub read_offset: u64,
    pub range_end: bool,
    pub content_start: usize,
    pub content_end: usize,
}

#[derive(Clone, Debug, Default)]
pub struct DecodedBidiReadResponse {
    pub metadata: Option<ObjectMeta>,
    pub read_handle: Option<Vec<u8>>,
    pub ranges: Vec<ZeroCopyReadRangeSlice>,
}

/// Bucket, object, generation, read handle and routing token of a read request's first message.
pub type ReadRequestSpec<'a> = (&'a str, &'a str, Option<i64>, &'a [u8], Option<&'a str>);

/// Encodes a `BidiReadObjectRequest` message into `Bytes`.
pub fn encode_bidi_read_request(
    spec: Option<ReadRequestSpec<'_>>,
    ranges: &[ReadRangeSpec],
) -> Bytes {
    let mut out = Vec::with_capacity(128 + ranges.len() * 28);
    if let Some((bucket, object, generation, read_handle, routing_token)) = spec {
        let mut rspec = Vec::with_capacity(96);
        put_str_field(1, &canonical_bucket_name(bucket), &mut rspec);
        put_str_field(2, object, &mut rspec);
        if let Some(g) = generation {
            put_varint_field(3, g as u64, &mut rspec);
        }
        if !read_handle.is_empty() {
            let mut rh = Vec::with_capacity(read_handle.len() + 4);
            put_bytes_field(1, read_handle, &mut rh);
            put_bytes_field(13, &rh, &mut rspec);
        }
        if let Some(rt) = routing_token.filter(|s| !s.is_empty()) {
            put_str_field(14, rt, &mut rspec);
        }
        put_bytes_field(1, &rspec, &mut out);
    }
    for r in ranges {
        let mut rmsg = Vec::with_capacity(24);
        if r.offset != 0 {
            put_varint_field(1, r.offset, &mut rmsg);
        }
        if r.length != 0 {
            put_varint_field(2, r.length, &mut rmsg);
        }
        if r.read_id != 0 {
            put_varint_field(3, r.read_id, &mut rmsg);
        }
        put_bytes_field(8, &rmsg, &mut out);
    }
    Bytes::from(out)
}

/// Decodes `BidiReadObjectResponse` without copying `content` bytes, verifying CRC32C when present.
pub fn decode_bidi_read_response_zero_copy(buf: &[u8]) -> Result<DecodedBidiReadResponse, String> {
    let mut out = DecodedBidiReadResponse::default();
    let mut pos = 0usize;
    let base_addr = buf.as_ptr() as usize;
    while pos < buf.len() {
        let (field, wt) = read_tag(buf, &mut pos)?;
        match (field, wt) {
            (6, 2) => {
                let ord = read_length_delimited(buf, &mut pos)?;
                let mut opos = 0usize;
                let mut read_id = 0u64;
                let mut read_offset = 0u64;
                let mut range_end = false;
                let mut crc32c = None;
                let mut content_start = 0usize;
                let mut content_end = 0usize;

                while opos < ord.len() {
                    let (of, ow) = read_tag(ord, &mut opos)?;
                    match (of, ow) {
                        (1, 2) => {
                            let cdata = read_length_delimited(ord, &mut opos)?;
                            let mut cpos = 0usize;
                            while cpos < cdata.len() {
                                let (cf, cw) = read_tag(cdata, &mut cpos)?;
                                match (cf, cw) {
                                    (1, 2) => {
                                        let slice = read_length_delimited(cdata, &mut cpos)?;
                                        content_start = (slice.as_ptr() as usize) - base_addr;
                                        content_end = content_start + slice.len();
                                    }
                                    (2, 5) => {
                                        if cpos + 4 > cdata.len() {
                                            return Err("crc32c truncated".to_string());
                                        }
                                        crc32c = Some(u32::from_le_bytes([
                                            cdata[cpos],
                                            cdata[cpos + 1],
                                            cdata[cpos + 2],
                                            cdata[cpos + 3],
                                        ]));
                                        cpos += 4;
                                    }
                                    _ => skip_field(cdata, &mut cpos, cw)?,
                                }
                            }
                        }
                        (2, 2) => {
                            let rslice = read_length_delimited(ord, &mut opos)?;
                            let mut rpos = 0usize;
                            while rpos < rslice.len() {
                                let (rf, rw) = read_tag(rslice, &mut rpos)?;
                                match (rf, rw) {
                                    (1, 0) => read_offset = read_varint(rslice, &mut rpos)?,
                                    (3, 0) => read_id = read_varint(rslice, &mut rpos)?,
                                    _ => skip_field(rslice, &mut rpos, rw)?,
                                }
                            }
                        }
                        (3, 0) => range_end = read_varint(ord, &mut opos)? != 0,
                        _ => skip_field(ord, &mut opos, ow)?,
                    }
                }
                if let Some(expected_crc) = crc32c {
                    let actual_crc = crc32c::crc32c(&buf[content_start..content_end]);
                    if actual_crc != expected_crc {
                        return Err(format!(
                            "CRC32C mismatch in BidiReadObjectResponse (read_id={read_id}, offset={read_offset}): expected {expected_crc:#010x}, got {actual_crc:#010x}"
                        ));
                    }
                }
                out.ranges.push(ZeroCopyReadRangeSlice {
                    read_id,
                    read_offset,
                    range_end,
                    content_start,
                    content_end,
                });
            }
            (4, 2) => {
                let sub = read_length_delimited(buf, &mut pos)?;
                out.metadata = Some(decode_object_meta(sub)?);
            }
            (7, 2) => {
                let sub = read_length_delimited(buf, &mut pos)?;
                let mut sp = 0usize;
                while sp < sub.len() {
                    let (f, w) = read_tag(sub, &mut sp)?;
                    if f == 1 && w == 2 {
                        out.read_handle = Some(read_length_delimited(sub, &mut sp)?.to_vec());
                    } else {
                        skip_field(sub, &mut sp, w)?;
                    }
                }
            }
            _ => skip_field(buf, &mut pos, wt)?,
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub struct FirstWriteSpec<'a> {
    pub bucket: &'a str,
    pub object: &'a str,
    pub metadata: &'a BTreeMap<String, String>,
    pub appendable: bool,
    /// Fail instead of replacing an existing object (if_generation_match = 0).
    pub create_only: bool,
}

/// Encodes a single `BidiWriteObjectRequest` message into `Bytes` with single-pass payload placement.
/// Returns `(encoded_bytes, chunk_crc32c)`.
pub fn encode_bidi_write_request(
    first_spec: Option<FirstWriteSpec<'_>>,
    write_offset: i64,
    payload: &[u8],
    flush: bool,
    state_lookup: bool,
    finish_write: bool,
    full_object_crc32c: Option<u32>,
) -> (Bytes, u32) {
    let chunk_crc = crc32c::crc32c(payload);
    let mut prefix = Vec::with_capacity(192);

    if let Some(FirstWriteSpec {
        bucket,
        object,
        metadata,
        appendable,
        create_only,
    }) = first_spec
    {
        let mut obj_msg = Vec::with_capacity(64 + metadata.len() * 32);
        put_str_field(1, object, &mut obj_msg);
        put_str_field(2, &canonical_bucket_name(bucket), &mut obj_msg);
        for (k, v) in metadata {
            let mut entry = Vec::with_capacity(k.len() + v.len() + 4);
            put_str_field(1, k, &mut entry);
            put_str_field(2, v, &mut entry);
            put_bytes_field(22, &entry, &mut obj_msg);
        }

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
    if state_lookup {
        put_varint_field(7, 1, &mut prefix);
    }
    if flush {
        put_varint_field(8, 1, &mut prefix);
    }
    if finish_write {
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

        put_tag_buf(4, 2, &mut buf);
        put_varint_buf(checksummed_data_inner_len as u64, &mut buf);
        // field 2: fixed32 crc32c
        put_tag_buf(2, 5, &mut buf);
        buf.put_slice(&chunk_crc.to_le_bytes());
        // field 1: bytes content
        put_tag_buf(1, 2, &mut buf);
        put_varint_buf(payload_len as u64, &mut buf);
        buf.put_slice(payload);
    }

    (buf.freeze(), chunk_crc)
}

#[derive(Clone, Debug, Default)]
pub struct DecodedBidiWriteResponse {
    pub persisted_size: Option<u64>,
    pub resource: Option<ObjectMeta>,
}

pub fn decode_bidi_write_response(buf: &[u8]) -> Result<DecodedBidiWriteResponse, String> {
    let mut out = DecodedBidiWriteResponse::default();
    let mut pos = 0usize;
    while pos < buf.len() {
        let (field, wt) = read_tag(buf, &mut pos)?;
        match (field, wt) {
            (1, 0) => out.persisted_size = Some(read_varint(buf, &mut pos)?),
            (2, 2) => {
                let sub = read_length_delimited(buf, &mut pos)?;
                out.resource = Some(decode_object_meta(sub)?);
            }
            _ => skip_field(buf, &mut pos, wt)?,
        }
    }
    Ok(out)
}

pub fn decode_object_meta(buf: &[u8]) -> Result<ObjectMeta, String> {
    let mut name = String::new();
    let mut generation = 0i64;
    let mut size = 0u64;
    let mut metadata = BTreeMap::new();

    let mut pos = 0usize;
    while pos < buf.len() {
        let (field, wt) = read_tag(buf, &mut pos)?;
        match (field, wt) {
            (1, 2) => {
                name = String::from_utf8_lossy(read_length_delimited(buf, &mut pos)?).into_owned();
            }
            (3, 0) => generation = read_varint(buf, &mut pos)? as i64,
            (6, 0) => size = read_varint(buf, &mut pos)?,
            (22, 2) => {
                let entry = read_length_delimited(buf, &mut pos)?;
                let mut ep = 0usize;
                let mut k = String::new();
                let mut v = String::new();
                while ep < entry.len() {
                    let (ef, ew) = read_tag(entry, &mut ep)?;
                    match (ef, ew) {
                        (1, 2) => {
                            k = String::from_utf8_lossy(read_length_delimited(entry, &mut ep)?)
                                .into_owned();
                        }
                        (2, 2) => {
                            v = String::from_utf8_lossy(read_length_delimited(entry, &mut ep)?)
                                .into_owned();
                        }
                        _ => skip_field(entry, &mut ep, ew)?,
                    }
                }
                metadata.insert(k, v);
            }
            _ => skip_field(buf, &mut pos, wt)?,
        }
    }

    Ok(ObjectMeta {
        name,
        generation,
        size,
        metadata,
    })
}

pub fn encode_get_object_request(bucket: &str, object: &str) -> Bytes {
    let mut out = Vec::with_capacity(96);
    put_str_field(1, &canonical_bucket_name(bucket), &mut out);
    put_str_field(2, object, &mut out);
    Bytes::from(out)
}

pub fn encode_delete_object_request(bucket: &str, object: &str, generation: Option<i64>) -> Bytes {
    let mut out = Vec::with_capacity(96);
    put_str_field(1, &canonical_bucket_name(bucket), &mut out);
    put_str_field(2, object, &mut out);
    if let Some(g) = generation {
        put_varint_field(4, g as u64, &mut out);
    }
    Bytes::from(out)
}

pub fn encode_list_objects_request(
    bucket: &str,
    prefix: &str,
    page_size: usize,
    page_token: Option<&str>,
    delimiter: bool,
) -> Bytes {
    let mut out = Vec::with_capacity(128);
    put_str_field(1, &canonical_bucket_name(bucket), &mut out);
    put_varint_field(2, page_size.clamp(1, 1000) as u64, &mut out);
    if let Some(tok) = page_token.filter(|s| !s.is_empty()) {
        put_str_field(3, tok, &mut out);
    }
    if delimiter {
        put_str_field(4, "/", &mut out);
    }
    put_str_field(6, prefix, &mut out);
    Bytes::from(out)
}

#[derive(Clone, Debug, Default)]
pub struct ListObjectsPage {
    pub objects: Vec<ObjectMeta>,
    /// Directory prefixes, only when the request set a delimiter.
    pub prefixes: Vec<String>,
    pub next_page_token: Option<String>,
}

pub fn decode_list_objects_response(buf: &[u8]) -> Result<ListObjectsPage, String> {
    let mut objects = Vec::new();
    let mut prefixes = Vec::new();
    let mut next_page_token = None;
    let mut pos = 0usize;
    while pos < buf.len() {
        let (field, wt) = read_tag(buf, &mut pos)?;
        match (field, wt) {
            (1, 2) => {
                let sub = read_length_delimited(buf, &mut pos)?;
                objects.push(decode_object_meta(sub)?);
            }
            (2, 2) => {
                let sub = read_length_delimited(buf, &mut pos)?;
                prefixes.push(String::from_utf8_lossy(sub).into_owned());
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
        prefixes,
        next_page_token,
    })
}

#[derive(Clone, Debug, Default)]
pub struct DecodedRedirectError {
    pub routing_token: Option<String>,
    pub read_handle: Option<Vec<u8>>,
    pub write_handle: Option<Vec<u8>>,
    pub generation: Option<i64>,
}

/// Decodes `BidiReadObjectRedirectedError` or `BidiWriteObjectRedirectedError` from `grpc-status-details-bin`.
pub fn decode_grpc_status_redirect(status_bin: &[u8]) -> Option<DecodedRedirectError> {
    let mut pos = 0usize;
    let mut out = DecodedRedirectError::default();
    let mut found = false;
    while pos < status_bin.len() {
        let Ok((field, wt)) = read_tag(status_bin, &mut pos) else {
            break;
        };
        if field == 3 && wt == 2 {
            let Ok(any_bytes) = read_length_delimited(status_bin, &mut pos) else {
                break;
            };
            let mut apos = 0usize;
            let mut type_url = String::new();
            let mut value = &[][..];
            while apos < any_bytes.len() {
                let Ok((af, aw)) = read_tag(any_bytes, &mut apos) else {
                    break;
                };
                match (af, aw) {
                    (1, 2) => {
                        if let Ok(s) = read_length_delimited(any_bytes, &mut apos) {
                            type_url = String::from_utf8_lossy(s).into_owned();
                        }
                    }
                    (2, 2) => {
                        if let Ok(v) = read_length_delimited(any_bytes, &mut apos) {
                            value = v;
                        }
                    }
                    _ => {
                        let _ = skip_field(any_bytes, &mut apos, aw);
                    }
                }
            }
            if type_url.ends_with("BidiReadObjectRedirectedError") {
                let mut vpos = 0usize;
                while vpos < value.len() {
                    let Ok((vf, vw)) = read_tag(value, &mut vpos) else {
                        break;
                    };
                    match (vf, vw) {
                        (1, 2) => {
                            if let Ok(rh) = read_length_delimited(value, &mut vpos) {
                                let mut rp = 0usize;
                                while rp < rh.len() {
                                    if let Ok((rf, rw)) = read_tag(rh, &mut rp) {
                                        if rf == 1 && rw == 2 {
                                            if let Ok(h) = read_length_delimited(rh, &mut rp) {
                                                out.read_handle = Some(h.to_vec());
                                                found = true;
                                            }
                                        } else {
                                            let _ = skip_field(rh, &mut rp, rw);
                                        }
                                    }
                                }
                            }
                        }
                        (2, 2) => {
                            if let Ok(rt) = read_length_delimited(value, &mut vpos) {
                                out.routing_token = Some(String::from_utf8_lossy(rt).into_owned());
                                found = true;
                            }
                        }
                        _ => {
                            let _ = skip_field(value, &mut vpos, vw);
                        }
                    }
                }
            } else if type_url.ends_with("BidiWriteObjectRedirectedError") {
                let mut vpos = 0usize;
                while vpos < value.len() {
                    let Ok((vf, vw)) = read_tag(value, &mut vpos) else {
                        break;
                    };
                    match (vf, vw) {
                        (1, 2) => {
                            if let Ok(rt) = read_length_delimited(value, &mut vpos) {
                                out.routing_token = Some(String::from_utf8_lossy(rt).into_owned());
                                found = true;
                            }
                        }
                        (2, 2) => {
                            if let Ok(wh) = read_length_delimited(value, &mut vpos) {
                                let mut wp = 0usize;
                                while wp < wh.len() {
                                    if let Ok((wf, ww)) = read_tag(wh, &mut wp) {
                                        if wf == 1 && ww == 2 {
                                            if let Ok(h) = read_length_delimited(wh, &mut wp) {
                                                out.write_handle = Some(h.to_vec());
                                                found = true;
                                            }
                                        } else {
                                            let _ = skip_field(wh, &mut wp, ww);
                                        }
                                    }
                                }
                            }
                        }
                        (3, 0) => {
                            if let Ok(g) = read_varint(value, &mut vpos) {
                                out.generation = Some(g as i64);
                                found = true;
                            }
                        }
                        _ => {
                            let _ = skip_field(value, &mut vpos, vw);
                        }
                    }
                }
            }
        } else {
            let _ = skip_field(status_bin, &mut pos, wt);
        }
    }
    if found {
        Some(out)
    } else {
        None
    }
}
