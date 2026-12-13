//! GCE ALTS handshake messages and stream negotiation.

use std::io;
use std::net::SocketAddr;
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use http::uri::PathAndQuery;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::Channel;

use super::{AltsStream, ALTS_FRAME_OVERHEAD, ALTS_REKEY_KEY_DATA_LEN};
use crate::wire::{put_bytes_field, put_str_field, put_varint_field, RawBytesCodec};
use prost::Message;

const APPLICATION_PROTOCOL: &str = "grpc";
const RECORD_PROTOCOL: &str = "ALTSRP_GCM_AES128_REKEY";
const RPC_VERSION: Version = Version { major: 2, minor: 1 };

// The overall deadline includes the TCP connect and each peer read.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const PEER_IO_TIMEOUT: Duration = Duration::from_millis(2500);
const MAX_HANDSHAKE_ROUNDS: usize = 32;
const HANDSHAKE_QUEUE_CAPACITY: usize = 8;
const PEER_READ_BYTES: usize = 4096;

// Advertise the receive limit and use a default when the peer omits its own.
const OFFERED_FRAME_BYTES: u64 = 1024 * 1024;
const DEFAULT_FRAME_BYTES: usize = 128 * 1024;

// RPC path of grpc.gcp.HandshakerService.DoHandshake (grpc/gcp/handshaker.proto).
const DO_HANDSHAKE_PATH: &str = "/grpc.gcp.HandshakerService/DoHandshake";

fn encode_alts_client_start_req(target_name: &str) -> Bytes {
    let mut start = Vec::with_capacity(128);
    put_varint_field(1, 2, &mut start); // ALTS = 2
    put_str_field(2, APPLICATION_PROTOCOL, &mut start);
    put_str_field(3, RECORD_PROTOCOL, &mut start);
    if !target_name.is_empty() {
        put_str_field(8, target_name, &mut start);
    }
    let versions = Versions {
        min: Some(RPC_VERSION),
        max: Some(RPC_VERSION),
    };
    put_bytes_field(9, &versions.encode_to_vec(), &mut start);
    put_varint_field(10, OFFERED_FRAME_BYTES, &mut start);

    let mut out = Vec::with_capacity(start.len() + 8);
    put_bytes_field(1, &start, &mut out);
    Bytes::from(out)
}

fn encode_alts_next_req(in_bytes: &[u8]) -> Bytes {
    let mut next = Vec::with_capacity(in_bytes.len() + 8);
    put_bytes_field(1, in_bytes, &mut next);
    let mut out = Vec::with_capacity(next.len() + 8);
    put_bytes_field(3, &next, &mut out);
    Bytes::from(out)
}

// Fields used from grpc.gcp.HandshakerResp and RpcProtocolVersions.
#[derive(Message)]
struct HandshakerResponse {
    #[prost(bytes = "bytes", tag = "1")]
    out_frames: Bytes,
    #[prost(uint32, tag = "2")]
    bytes_consumed: u32,
    #[prost(message, optional, tag = "3")]
    result: Option<HandshakeResult>,
    #[prost(message, optional, tag = "4")]
    status: Option<HandshakeStatus>,
}

#[derive(Message)]
struct HandshakeStatus {
    #[prost(uint32, tag = "1")]
    code: u32,
    #[prost(string, tag = "2")]
    details: String,
}

#[derive(Message)]
struct HandshakeResult {
    #[prost(string, tag = "1")]
    application_protocol: String,
    #[prost(string, tag = "2")]
    record_protocol: String,
    #[prost(bytes = "bytes", tag = "3")]
    key_data: Bytes,
    #[prost(message, optional, tag = "4")]
    peer_identity: Option<Identity>,
    #[prost(message, optional, tag = "7")]
    peer_rpc_versions: Option<Versions>,
    #[prost(uint32, tag = "8")]
    max_frame_size: u32,
}

#[derive(Message)]
struct Identity {
    #[prost(string, tag = "1")]
    service_account: String,
}

#[derive(Message)]
struct Versions {
    #[prost(message, optional, tag = "1")]
    max: Option<Version>,
    #[prost(message, optional, tag = "2")]
    min: Option<Version>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Message)]
struct Version {
    #[prost(uint32, tag = "1")]
    major: u32,
    #[prost(uint32, tag = "2")]
    minor: u32,
}

impl HandshakeResult {
    /// The GCE handshaker authenticates the peer. Check that it returned a
    /// service identity and negotiated protocols this stream implements.
    fn validated_key(&self) -> io::Result<&[u8; ALTS_REKEY_KEY_DATA_LEN]> {
        let invalid = |reason| io::Error::new(io::ErrorKind::InvalidData, reason);
        if self.application_protocol != APPLICATION_PROTOCOL
            || self.record_protocol != RECORD_PROTOCOL
        {
            return Err(invalid("unexpected ALTS application or record protocol"));
        }
        if self
            .peer_identity
            .as_ref()
            .is_none_or(|id| id.service_account.is_empty())
        {
            return Err(invalid("missing ALTS peer service account"));
        }
        if !matches!(
            self.peer_rpc_versions,
            Some(Versions { min: Some(min), max: Some(max) })
                if min <= RPC_VERSION && RPC_VERSION <= max
        ) {
            return Err(invalid("incompatible ALTS peer RPC versions"));
        }
        self.key_data
            .first_chunk()
            .ok_or_else(|| invalid("short ALTS key data"))
    }
}

/// The negotiated size covers the header, ciphertext and authentication tag.
fn max_plaintext_bytes(frame_size: u32) -> io::Result<usize> {
    let frame_bytes = match frame_size {
        0 => DEFAULT_FRAME_BYTES,
        n if n < 16 * 1024 => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ALTS negotiated frame size is below 16 KiB",
            ))
        }
        n => (n as usize).min(super::MAX_OUTBOUND_FRAME_BYTES),
    };
    Ok(frame_bytes - ALTS_FRAME_OVERHEAD)
}

pub async fn connect_alts_stream(
    peer_addr: SocketAddr,
    handshaker_channel: Channel,
) -> io::Result<AltsStream> {
    connect_alts_stream_bounded(peer_addr, handshaker_channel, HANDSHAKE_TIMEOUT).await
}

pub(super) async fn connect_alts_stream_bounded(
    peer_addr: SocketAddr,
    handshaker_channel: Channel,
    timeout: Duration,
) -> io::Result<AltsStream> {
    tokio::time::timeout(
        timeout,
        connect_alts_stream_impl(peer_addr, handshaker_channel),
    )
    .await
    .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "ALTS handshake deadline exceeded"))?
}

async fn connect_alts_stream_impl(
    peer_addr: SocketAddr,
    handshaker_channel: Channel,
) -> io::Result<AltsStream> {
    let mut tcp = tokio::time::timeout(PEER_IO_TIMEOUT, TcpStream::connect(peer_addr))
        .await
        .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "DirectPath TCP connect timeout"))??;
    let _ = tcp.set_nodelay(true);

    let mut grpc = tonic::client::Grpc::new(handshaker_channel);
    grpc.ready().await.map_err(|e| {
        io::Error::new(
            io::ErrorKind::ConnectionRefused,
            format!("Handshaker not ready: {e}"),
        )
    })?;

    let (tx, rx) = mpsc::channel::<Bytes>(HANDSHAKE_QUEUE_CAPACITY);
    tx.send(encode_alts_client_start_req("storage.googleapis.com"))
        .await
        .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "Handshaker tx closed"))?;

    let path = PathAndQuery::from_static(DO_HANDSHAKE_PATH);
    let response = grpc
        .streaming(
            tonic::Request::new(ReceiverStream::new(rx)),
            path,
            RawBytesCodec,
        )
        .await
        .map_err(|e| io::Error::other(format!("DoHandshake RPC failed: {e}")))?;

    let mut resp_stream = response.into_inner();
    let mut peer_in_buf = Vec::with_capacity(PEER_READ_BYTES);
    let mut peer_scratch = [0u8; PEER_READ_BYTES];

    // Upper bound on handshake round trips, so a misbehaving peer cannot loop forever.
    for _round in 0..MAX_HANDSHAKE_ROUNDS {
        let Some(msg_res) = resp_stream.next().await else {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Handshaker stream ended early",
            ));
        };
        let msg_bytes = msg_res.map_err(|e| io::Error::other(format!("Handshaker recv: {e}")))?;
        let resp = HandshakerResponse::decode(msg_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if let Some(status) = resp.status.filter(|s| s.code != 0) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("ALTS handshaker error {}: {}", status.code, status.details),
            ));
        }
        let consumed = resp.bytes_consumed as usize;
        if consumed > peer_in_buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ALTS handshaker consumed more bytes than supplied",
            ));
        }
        peer_in_buf.drain(..consumed);
        if !resp.out_frames.is_empty() {
            tcp.write_all(&resp.out_frames).await?;
        }
        if let Some(result) = resp.result {
            let key = result.validated_key()?;
            let max_plain_chunk = max_plaintext_bytes(result.max_frame_size)?;
            let mut stream = AltsStream::new(tcp, key, max_plain_chunk);
            // TCP may coalesce the last handshake bytes and the first ALTS record.
            stream.rx_wire_buf.extend_from_slice(&peer_in_buf);
            return Ok(stream);
        }
        if peer_in_buf.is_empty() || (consumed == 0 && resp.out_frames.is_empty()) {
            let n = tokio::time::timeout(PEER_IO_TIMEOUT, tcp.read(&mut peer_scratch))
                .await
                .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "ALTS peer read timeout"))??;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Peer closed TCP during ALTS handshake",
                ));
            }
            peer_in_buf.extend_from_slice(&peer_scratch[..n]);
        }
        tx.send(encode_alts_next_req(&peer_in_buf))
            .await
            .map_err(|_| {
                io::Error::new(io::ErrorKind::BrokenPipe, "Handshaker next send failed")
            })?;
    }

    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        "ALTS handshake exceeded max rounds",
    ))
}

#[test]
fn negotiated_key_requires_identity_and_compatible_protocols() {
    let mut result = HandshakeResult {
        application_protocol: APPLICATION_PROTOCOL.into(),
        record_protocol: RECORD_PROTOCOL.into(),
        key_data: Bytes::from_static(&[0; ALTS_REKEY_KEY_DATA_LEN]),
        peer_identity: None,
        peer_rpc_versions: Some(Versions {
            min: Some(RPC_VERSION),
            max: Some(RPC_VERSION),
        }),
        max_frame_size: 0,
    };
    assert!(result.validated_key().is_err());
    result.peer_identity = Some(Identity {
        service_account: "peer".into(),
    });
    assert!(result.validated_key().is_ok());
    result.peer_rpc_versions.as_mut().unwrap().max = Some(Version { major: 2, minor: 0 });
    assert!(result.validated_key().is_err());
    result.peer_rpc_versions.as_mut().unwrap().max = Some(RPC_VERSION);
    result.record_protocol.clear();
    assert!(result.validated_key().is_err());
}
