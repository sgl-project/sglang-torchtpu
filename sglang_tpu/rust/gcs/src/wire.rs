//! Raw gRPC codec and protobuf primitives shared by Storage, ALTS and xDS.

use bytes::{Buf, BufMut, Bytes};
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::Status;

/// google.protobuf.Any for xDS resources and gRPC status details.
#[derive(Clone, PartialEq, prost::Message)]
pub struct Any {
    #[prost(string, tag = "1")]
    pub type_url: String,
    #[prost(bytes = "vec", tag = "2")]
    pub value: Vec<u8>,
}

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
        Ok(Some(buf.copy_to_bytes(len)))
    }
}

// Use prost's checked protobuf primitives while borrowing payloads from gRPC buffers.
pub(crate) use prost::encoding::{encode_varint as put_varint, encoded_len_varint as varint_len};

#[inline]
pub fn put_tag(field_number: u32, wire_type: u8, out: &mut impl BufMut) {
    put_varint(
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
    let mut rest = &buf[*pos..];
    let value = prost::encoding::decode_varint(&mut rest).map_err(|e| e.to_string())?;
    *pos = buf.len() - rest.len();
    Ok(value)
}

#[inline]
pub fn read_tag(buf: &[u8], pos: &mut usize) -> Result<(u32, u8), String> {
    let mut rest = &buf[*pos..];
    let (field, wire) = prost::encoding::decode_key(&mut rest).map_err(|e| e.to_string())?;
    *pos = buf.len() - rest.len();
    Ok((field, wire as u8))
}

#[inline]
pub fn read_length_delimited<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a [u8], String> {
    let len = usize::try_from(read_varint(buf, pos)?)
        .map_err(|_| "Protobuf length-delimited field too large".to_string())?;
    if len > buf.len() - *pos {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_overflow_in_the_final_varint_byte() {
        let mut encoded = [0xff; 10];
        encoded[9] = 2;
        assert!(read_varint(&encoded, &mut 0).is_err());
        encoded[9] = 1;
        assert_eq!(read_varint(&encoded, &mut 0).unwrap(), u64::MAX);
    }
}
