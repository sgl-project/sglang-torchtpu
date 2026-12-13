//! BidiReadObject and ReadObject messages.

use bytes::Bytes;

use super::{decode_object_meta, ObjectMeta};
use crate::wire::*;

/// Encodes the `BidiReadObjectRequest` that opens a stream and asks for the first `length` bytes
/// of the object as read 1.
pub fn encode_bidi_read_request(
    bucket: &str,
    object: &str,
    generation: Option<i64>,
    read_handle: &[u8],
    routing_token: Option<&str>,
    length: u64,
) -> Bytes {
    let mut out = Vec::with_capacity(128 + 28);
    let mut rspec = read_spec(bucket, object, generation);
    if !read_handle.is_empty() {
        let mut rh = Vec::with_capacity(read_handle.len() + 4);
        put_bytes_field(1, read_handle, &mut rh);
        put_bytes_field(13, &rh, &mut rspec);
    }
    if let Some(rt) = routing_token.filter(|s| !s.is_empty()) {
        put_str_field(14, rt, &mut rspec);
    }
    put_bytes_field(1, &rspec, &mut out);
    let mut range = Vec::with_capacity(24);
    if length != 0 {
        put_varint_field(2, length, &mut range);
    }
    put_varint_field(3, 1, &mut range);
    put_bytes_field(8, &range, &mut out);
    Bytes::from(out)
}

/// Encodes a whole-object `ReadObjectRequest` (bucket 1, object 2, generation 3), the
/// server-streaming read a regional bucket serves.
pub fn encode_read_object_request(bucket: &str, object: &str, generation: Option<i64>) -> Bytes {
    Bytes::from(read_spec(bucket, object, generation))
}

// ReadObject and BidiReadObjectSpec use the same first three fields.
fn read_spec(bucket: &str, object: &str, generation: Option<i64>) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    put_str_field(1, bucket, &mut out);
    put_str_field(2, object, &mut out);
    if let Some(g) = generation {
        put_varint_field(3, g as u64, &mut out);
    }
    out
}

/// Both read protocols carry ChecksummedData. Borrow the payload from the
/// response until it is copied to the host page, including across nested ranges.
#[derive(Default)]
struct ChecksummedData<'a> {
    content: &'a [u8],
    crc32c: Option<u32>,
}

impl<'a> ChecksummedData<'a> {
    fn merge(&mut self, buf: &'a [u8]) -> Result<(), String> {
        let mut pos = 0;
        while pos < buf.len() {
            match read_tag(buf, &mut pos)? {
                (1, 2) => self.content = read_length_delimited(buf, &mut pos)?,
                (2, 5) => {
                    let bytes = buf.get(pos..pos + 4).ok_or("crc32c truncated")?;
                    self.crc32c = Some(u32::from_le_bytes(bytes.try_into().unwrap()));
                    pos += 4;
                }
                (_, wire) => skip_field(buf, &mut pos, wire)?,
            }
        }
        Ok(())
    }

    fn verify(self, response: &str) -> Result<&'a [u8], String> {
        if let Some(expected) = self.crc32c {
            let actual = crc32c::crc32c(self.content);
            if actual != expected {
                return Err(format!(
                    "CRC32C mismatch in {response}: expected {expected:#010x}, got {actual:#010x}"
                ));
            }
        } else if !self.content.is_empty() {
            return Err(format!("{response} chunk without CRC32C"));
        }
        Ok(self.content)
    }
}

#[derive(Default)]
pub struct ReadRange<'a> {
    pub read_id: u64,
    pub read_offset: u64,
    pub range_end: bool,
    pub content: &'a [u8],
}

impl<'a> ReadRange<'a> {
    fn decode(buf: &'a [u8]) -> Result<Self, String> {
        let mut range = Self::default();
        let mut data = ChecksummedData::default();
        let mut pos = 0;
        while pos < buf.len() {
            match read_tag(buf, &mut pos)? {
                (1, 2) => data.merge(read_length_delimited(buf, &mut pos)?)?,
                (2, 2) => range.decode_position(read_length_delimited(buf, &mut pos)?)?,
                (3, 0) => range.range_end = read_varint(buf, &mut pos)? != 0,
                (_, wire) => skip_field(buf, &mut pos, wire)?,
            }
        }
        range.content = data.verify("BidiReadObjectResponse").map_err(|error| {
            format!(
                "{error} (read_id={}, offset={})",
                range.read_id, range.read_offset
            )
        })?;
        Ok(range)
    }

    fn decode_position(&mut self, buf: &[u8]) -> Result<(), String> {
        let mut pos = 0;
        while pos < buf.len() {
            match read_tag(buf, &mut pos)? {
                (1, 0) => self.read_offset = read_varint(buf, &mut pos)?,
                (3, 0) => self.read_id = read_varint(buf, &mut pos)?,
                (_, wire) => skip_field(buf, &mut pos, wire)?,
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct DecodedBidiReadResponse<'a> {
    pub metadata: Option<ObjectMeta>,
    pub read_handle: Option<Vec<u8>>,
    pub ranges: Vec<ReadRange<'a>>,
}

pub fn decode_bidi_read_response(buf: &[u8]) -> Result<DecodedBidiReadResponse<'_>, String> {
    let mut out = DecodedBidiReadResponse::default();
    let mut pos = 0;
    while pos < buf.len() {
        match read_tag(buf, &mut pos)? {
            (6, 2) => out
                .ranges
                .push(ReadRange::decode(read_length_delimited(buf, &mut pos)?)?),
            (4, 2) => {
                out.metadata = Some(decode_object_meta(read_length_delimited(buf, &mut pos)?)?)
            }
            (7, 2) => {
                let handle = read_length_delimited(buf, &mut pos)?;
                let mut offset = 0;
                while offset < handle.len() {
                    match read_tag(handle, &mut offset)? {
                        (1, 2) => {
                            out.read_handle =
                                Some(read_length_delimited(handle, &mut offset)?.to_vec())
                        }
                        (_, wire) => skip_field(handle, &mut offset, wire)?,
                    }
                }
            }
            (_, wire) => skip_field(buf, &mut pos, wire)?,
        }
    }
    Ok(out)
}

#[derive(Default)]
pub struct DecodedReadObjectResponse<'a> {
    pub metadata: Option<ObjectMeta>,
    pub content: &'a [u8],
}

pub fn decode_read_object_response(buf: &[u8]) -> Result<DecodedReadObjectResponse<'_>, String> {
    let mut out = DecodedReadObjectResponse::default();
    let mut pos = 0;
    while pos < buf.len() {
        match read_tag(buf, &mut pos)? {
            (1, 2) => {
                let mut data = ChecksummedData {
                    content: out.content,
                    crc32c: None,
                };
                data.merge(read_length_delimited(buf, &mut pos)?)?;
                out.content = data.verify("ReadObjectResponse")?;
            }
            (4, 2) => {
                out.metadata = Some(decode_object_meta(read_length_delimited(buf, &mut pos)?)?)
            }
            (_, wire) => skip_field(buf, &mut pos, wire)?,
        }
    }
    Ok(out)
}
