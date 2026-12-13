//! Redirect details from a gRPC status.

use crate::wire::Any;
use prost::Message;

#[derive(Clone, Debug, Default)]
pub struct DecodedRedirectError {
    pub routing_token: Option<String>,
    pub read_handle: Option<Vec<u8>>,
}

impl DecodedRedirectError {
    /// Adopts the routing token and read handle the redirect carries, keeping the others.
    pub fn apply(self, routing_token: &mut Option<String>, read_handle: &mut Vec<u8>) {
        if self.routing_token.is_some() {
            *routing_token = self.routing_token;
        }
        if let Some(handle) = self.read_handle {
            *read_handle = handle;
        }
    }
}

#[derive(Message)]
struct RpcStatus {
    #[prost(message, repeated, tag = "3")]
    details: Vec<Any>,
}

#[derive(Message)]
struct Handle {
    #[prost(bytes, tag = "1")]
    data: Vec<u8>,
}

#[derive(Message)]
struct ReadRedirect {
    #[prost(message, optional, tag = "1")]
    read_handle: Option<Handle>,
    #[prost(string, optional, tag = "2")]
    routing_token: Option<String>,
}

#[derive(Message)]
struct WriteRedirect {
    #[prost(string, optional, tag = "1")]
    routing_token: Option<String>,
    #[prost(message, optional, tag = "2")]
    write_handle: Option<Handle>,
    #[prost(int64, optional, tag = "3")]
    generation: Option<i64>,
}

/// Decode one complete redirect from grpc-status-details-bin. Unrelated details
/// and malformed messages must never supply a token or handle.
pub fn decode_grpc_status_redirect(status_bin: &[u8]) -> Option<DecodedRedirectError> {
    let status = RpcStatus::decode(status_bin).ok()?;
    for detail in status.details {
        match detail.type_url.rsplit('/').next()? {
            "google.storage.v2.BidiReadObjectRedirectedError" => {
                let r = ReadRedirect::decode(detail.value.as_slice()).ok()?;
                let read_handle = r.read_handle.map(|h| h.data).filter(|h| !h.is_empty());
                if read_handle.is_some() || r.routing_token.is_some() {
                    return Some(DecodedRedirectError {
                        routing_token: r.routing_token,
                        read_handle,
                    });
                }
            }
            "google.storage.v2.BidiWriteObjectRedirectedError" => {
                let r = WriteRedirect::decode(detail.value.as_slice()).ok()?;
                // Writes restart at zero, so only the token carries over.
                if r.routing_token.is_some()
                    || r.generation.is_some()
                    || r.write_handle.is_some_and(|h| !h.data.is_empty())
                {
                    return Some(DecodedRedirectError {
                        routing_token: r.routing_token,
                        read_handle: None,
                    });
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{put_tag, put_varint};
    use bytes::BytesMut;

    fn bytes_field(num: u32, body: &[u8]) -> Vec<u8> {
        let mut b = BytesMut::new();
        put_tag(num, 2, &mut b);
        put_varint(body.len() as u64, &mut b);
        b.extend_from_slice(body);
        b.to_vec()
    }

    fn status_with(type_url: &str, value: &[u8]) -> Vec<u8> {
        let mut any = bytes_field(1, type_url.as_bytes());
        any.extend(bytes_field(2, value));
        bytes_field(3, &any)
    }

    #[test]
    fn decodes_a_read_redirect() {
        let mut value = bytes_field(1, &bytes_field(1, b"rh"));
        value.extend(bytes_field(2, b"tok"));
        let r = decode_grpc_status_redirect(&status_with(
            "type.googleapis.com/google.storage.v2.BidiReadObjectRedirectedError",
            &value,
        ))
        .unwrap();
        assert_eq!(r.read_handle.as_deref(), Some(&b"rh"[..]));
        assert_eq!(r.routing_token.as_deref(), Some("tok"));
    }

    #[test]
    fn decodes_a_write_redirect() {
        let mut value = bytes_field(1, b"tok");
        value.extend(bytes_field(2, &bytes_field(1, b"wh")));
        let mut generation = BytesMut::new();
        put_tag(3, 0, &mut generation);
        put_varint(7, &mut generation);
        value.extend(generation);
        let r = decode_grpc_status_redirect(&status_with(
            "type.googleapis.com/google.storage.v2.BidiWriteObjectRedirectedError",
            &value,
        ))
        .unwrap();
        assert_eq!(r.routing_token.as_deref(), Some("tok"));
    }

    // Malformed input must end in "no redirect", never a panic or an endless scan.
    #[test]
    fn an_empty_handle_is_not_a_redirect() {
        let value = bytes_field(1, &[]);
        let st = status_with(
            "type.googleapis.com/google.storage.v2.BidiReadObjectRedirectedError",
            &value,
        );
        assert!(decode_grpc_status_redirect(&st).is_none());
    }

    #[test]
    fn corrupt_redirect_status_terminates_without_a_redirect() {
        // A handle message holding a truncated varint tag.
        let value = bytes_field(1, &[0x80]);
        let st = status_with(
            "type.googleapis.com/google.storage.v2.BidiReadObjectRedirectedError",
            &value,
        );
        assert!(decode_grpc_status_redirect(&st).is_none());
        // A length-delimited field whose length is near usize::MAX.
        let mut huge = vec![0x0A];
        huge.extend([0xFF; 9]);
        huge.push(0x01);
        assert!(decode_grpc_status_redirect(&huge).is_none());
        assert!(decode_grpc_status_redirect(&[0x80]).is_none());
    }
}
