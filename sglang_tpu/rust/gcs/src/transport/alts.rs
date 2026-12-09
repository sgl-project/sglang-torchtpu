//! ALTS (`ALTSRP_GCM_AES128_REKEY`) record crypter, stream and handshaker client.

use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::{Buf, Bytes, BytesMut};
use futures_util::StreamExt;
use hmac::{Hmac, Mac};
use http::uri::PathAndQuery;
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_128_GCM};
use sha2::Sha256;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::Channel;

use crate::wire::{
    put_bytes_field, put_str_field, put_varint_field, read_length_delimited, read_tag, read_varint,
    skip_field, RawBytesCodec,
};

const DO_HANDSHAKE_PATH: &str = "/grpc.gcp.HandshakerService/DoHandshake";

type HmacSha256 = Hmac<Sha256>;

pub const ALTS_FRAME_HEADER_LEN: usize = 8;
pub const ALTS_FRAME_TAG_LEN: usize = 16;
pub const ALTS_FRAME_OVERHEAD: usize = ALTS_FRAME_HEADER_LEN + ALTS_FRAME_TAG_LEN;
pub const ALTS_FRAME_MESSAGE_TYPE: u32 = 0x0000_0006;
pub const ALTS_REKEY_KEY_DATA_LEN: usize = 44;

// ============================================================================
// ALTS (`ALTSRP_GCM_AES128_REKEY`) Record Crypter & AsyncStream
// ============================================================================

pub struct AltsRekeyCrypter {
    kdf_key: [u8; 32],
    nonce_mask: [u8; 12],
    ctr: [u8; 12],
    cached_kdf_counter: [u8; 6],
    cipher: LessSafeKey,
    initialized_subkey: bool,
}

impl AltsRekeyCrypter {
    pub fn new(key_data: &[u8; ALTS_REKEY_KEY_DATA_LEN], is_client_tx: bool) -> Self {
        let mut kdf_key = [0u8; 32];
        let mut nonce_mask = [0u8; 12];
        kdf_key.copy_from_slice(&key_data[0..32]);
        nonce_mask.copy_from_slice(&key_data[32..44]);
        let mut ctr = [0u8; 12];
        if !is_client_tx {
            ctr[11] = 0x80;
        }
        let dummy_cipher = LessSafeKey::new(UnboundKey::new(&AES_128_GCM, &[0; 16]).unwrap());
        let mut s = Self {
            kdf_key,
            nonce_mask,
            ctr,
            cached_kdf_counter: [0u8; 6],
            cipher: dummy_cipher,
            initialized_subkey: false,
        };
        s.ensure_subkey();
        s
    }

    #[inline]
    fn ensure_subkey(&mut self) {
        if !self.initialized_subkey || self.cached_kdf_counter != self.ctr[2..8] {
            self.cached_kdf_counter.copy_from_slice(&self.ctr[2..8]);
            let mut input = [0u8; 7];
            input[0..6].copy_from_slice(&self.cached_kdf_counter);
            input[6] = 0x01;
            let mut mac = <HmacSha256 as Mac>::new_from_slice(&self.kdf_key).unwrap();
            mac.update(&input);
            let digest = mac.finalize().into_bytes();
            self.cipher = LessSafeKey::new(UnboundKey::new(&AES_128_GCM, &digest[..16]).unwrap());
            self.initialized_subkey = true;
        }
    }

    #[inline]
    fn masked_nonce(&self) -> [u8; 12] {
        std::array::from_fn(|i| self.ctr[i] ^ self.nonce_mask[i])
    }

    #[inline]
    fn increment_counter(&mut self) -> io::Result<()> {
        for i in 0..11 {
            let (next, wrapped) = self.ctr[i].overflowing_add(1);
            self.ctr[i] = next;
            if !wrapped {
                return Ok(());
            }
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "ALTS 88-bit record counter overflowed",
        ))
    }

    pub fn encrypt_record(&mut self, plain: &[u8], out: &mut BytesMut) -> io::Result<()> {
        self.ensure_subkey();
        let nonce = Nonce::assume_unique_for_key(self.masked_nonce());

        let body_len = (4 + plain.len() + ALTS_FRAME_TAG_LEN) as u32;
        let start = out.len();
        out.resize(
            start + ALTS_FRAME_HEADER_LEN + plain.len() + ALTS_FRAME_TAG_LEN,
            0,
        );
        out[start..start + 4].copy_from_slice(&body_len.to_le_bytes());
        out[start + 4..start + 8].copy_from_slice(&ALTS_FRAME_MESSAGE_TYPE.to_le_bytes());

        let payload_start = start + ALTS_FRAME_HEADER_LEN;
        let payload_end = payload_start + plain.len();
        out[payload_start..payload_end].copy_from_slice(plain);

        let tag = self
            .cipher
            .seal_in_place_separate_tag(nonce, Aad::empty(), &mut out[payload_start..payload_end])
            .map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "ALTS AES-GCM encrypt failed")
            })?;
        out[payload_end..payload_end + ALTS_FRAME_TAG_LEN].copy_from_slice(tag.as_ref());

        self.increment_counter()?;
        Ok(())
    }

    pub fn try_decrypt_next_frame(
        &mut self,
        rx_wire: &mut BytesMut,
        rx_plain: &mut BytesMut,
    ) -> io::Result<bool> {
        if rx_wire.len() < ALTS_FRAME_HEADER_LEN {
            return Ok(false);
        }
        let body_len =
            u32::from_le_bytes([rx_wire[0], rx_wire[1], rx_wire[2], rx_wire[3]]) as usize;
        let msg_type = u32::from_le_bytes([rx_wire[4], rx_wire[5], rx_wire[6], rx_wire[7]]);
        if msg_type != ALTS_FRAME_MESSAGE_TYPE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid ALTS frame message_type {msg_type:#x}"),
            ));
        }
        if !(4 + ALTS_FRAME_TAG_LEN..=16 * 1024 * 1024).contains(&body_len) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid ALTS frame body_len {body_len}"),
            ));
        }
        let total_len = 4 + body_len;
        if rx_wire.len() < total_len {
            return Ok(false);
        }

        let plain_len = total_len - ALTS_FRAME_OVERHEAD;
        let mut frame = rx_wire.split_to(total_len);

        self.ensure_subkey();
        let nonce = Nonce::assume_unique_for_key(self.masked_nonce());

        self.cipher
            .open_in_place(nonce, Aad::empty(), &mut frame[ALTS_FRAME_HEADER_LEN..])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ALTS AES-GCM tag mismatch"))?;

        self.increment_counter()?;
        if rx_plain.is_empty() {
            // split_to owns this disjoint frame; retain its authenticated payload.
            frame.advance(ALTS_FRAME_HEADER_LEN);
            frame.truncate(plain_len);
            *rx_plain = frame;
        } else {
            rx_plain.extend_from_slice(
                &frame[ALTS_FRAME_HEADER_LEN..ALTS_FRAME_HEADER_LEN + plain_len],
            );
        }
        Ok(true)
    }
}

pub struct AltsStream {
    inner: TcpStream,
    tx_crypter: AltsRekeyCrypter,
    rx_crypter: AltsRekeyCrypter,
    max_plain_chunk: usize,
    tx_wire_buf: BytesMut,
    rx_wire_buf: BytesMut,
    rx_plain_buf: BytesMut,
}

impl AltsStream {
    pub fn new(
        inner: TcpStream,
        key_data: &[u8; ALTS_REKEY_KEY_DATA_LEN],
        max_plain_chunk: usize,
    ) -> Self {
        Self {
            inner,
            tx_crypter: AltsRekeyCrypter::new(key_data, true),
            rx_crypter: AltsRekeyCrypter::new(key_data, false),
            max_plain_chunk: max_plain_chunk.clamp(1, 256 * 1024 - ALTS_FRAME_OVERHEAD),
            tx_wire_buf: BytesMut::with_capacity(256 * 1024),
            rx_wire_buf: BytesMut::with_capacity(256 * 1024),
            rx_plain_buf: BytesMut::with_capacity(256 * 1024),
        }
    }
}

impl AsyncRead for AltsStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = &mut *self;
        loop {
            if !this.rx_plain_buf.is_empty() {
                let to_copy = this.rx_plain_buf.len().min(buf.remaining());
                buf.put_slice(&this.rx_plain_buf.split_to(to_copy));
                if this.rx_plain_buf.is_empty() {
                    this.rx_plain_buf = BytesMut::new();
                }
                return Poll::Ready(Ok(()));
            }

            match this
                .rx_crypter
                .try_decrypt_next_frame(&mut this.rx_wire_buf, &mut this.rx_plain_buf)
            {
                Ok(true) => continue,
                Ok(false) => {}
                Err(e) => return Poll::Ready(Err(e)),
            }

            this.rx_wire_buf.reserve(128 * 1024);
            let filled_len = {
                let spare = this.rx_wire_buf.spare_capacity_mut();
                let mut rbuf = ReadBuf::uninit(spare);
                match Pin::new(&mut this.inner).poll_read(cx, &mut rbuf) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                    Poll::Ready(Ok(())) => rbuf.filled().len(),
                }
            };
            if filled_len == 0 {
                if this.rx_wire_buf.is_empty() {
                    return Poll::Ready(Ok(()));
                } else {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "EOF mid-ALTS frame",
                    )));
                }
            }
            // SAFETY: `filled_len` bytes of the spare capacity were initialized by the inner
            // `poll_read` through `rbuf`, and the capacity was reserved above.
            unsafe {
                let new_len = this.rx_wire_buf.len() + filled_len;
                this.rx_wire_buf.set_len(new_len);
            }
        }
    }
}

impl AsyncWrite for AltsStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = &mut *self;
        while !this.tx_wire_buf.is_empty() {
            match Pin::new(&mut this.inner).poll_write(cx, &this.tx_wire_buf) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Ready(Ok(0)) => {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "ALTS TCP write zero",
                    )));
                }
                Poll::Ready(Ok(n)) => {
                    this.tx_wire_buf.advance(n);
                }
            }
        }

        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }

        let take = buf.len().min(this.max_plain_chunk);
        this.tx_crypter
            .encrypt_record(&buf[..take], &mut this.tx_wire_buf)?;

        while !this.tx_wire_buf.is_empty() {
            match Pin::new(&mut this.inner).poll_write(cx, &this.tx_wire_buf) {
                Poll::Pending => break,
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Ready(Ok(0)) => {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "ALTS TCP write zero",
                    )));
                }
                Poll::Ready(Ok(n)) => {
                    this.tx_wire_buf.advance(n);
                }
            }
        }

        Poll::Ready(Ok(take))
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = &mut *self;
        while !this.tx_wire_buf.is_empty() {
            match Pin::new(&mut this.inner).poll_write(cx, &this.tx_wire_buf) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Ready(Ok(0)) => {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "ALTS TCP write zero",
                    )));
                }
                Poll::Ready(Ok(n)) => {
                    this.tx_wire_buf.advance(n);
                }
            }
        }
        Pin::new(&mut this.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.as_mut().poll_flush(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
            Poll::Ready(Ok(())) => {}
        }
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

// ============================================================================
// GCE ALTS Handshaker Client (`169.254.169.254:8080`)
// ============================================================================

fn encode_alts_client_start_req(target_name: &str) -> Bytes {
    let mut start = Vec::with_capacity(128);
    put_varint_field(1, 2, &mut start); // ALTS = 2
    put_str_field(2, "grpc", &mut start);
    put_str_field(3, "ALTSRP_GCM_AES128_REKEY", &mut start);
    if !target_name.is_empty() {
        put_str_field(8, target_name, &mut start);
    }
    let mut ver = Vec::with_capacity(8);
    put_varint_field(1, 2, &mut ver);
    put_varint_field(2, 1, &mut ver);
    let mut rpc_versions = Vec::with_capacity(20);
    put_bytes_field(1, &ver, &mut rpc_versions);
    put_bytes_field(2, &ver, &mut rpc_versions);
    put_bytes_field(9, &rpc_versions, &mut start);
    put_varint_field(10, 1024 * 1024, &mut start);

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

#[derive(Default)]
struct AltsHandshakerResp {
    out_frames: Vec<u8>,
    bytes_consumed: usize,
    key_data: Option<[u8; ALTS_REKEY_KEY_DATA_LEN]>,
    max_frame_size: u32,
    status_code: u32,
    status_details: String,
}

fn decode_alts_handshaker_resp(buf: &[u8]) -> Result<AltsHandshakerResp, String> {
    let mut out = AltsHandshakerResp::default();
    let mut pos = 0usize;
    while pos < buf.len() {
        let (field, wt) = read_tag(buf, &mut pos)?;
        match (field, wt) {
            (1, 2) => out.out_frames = read_length_delimited(buf, &mut pos)?.to_vec(),
            (2, 0) => out.bytes_consumed = read_varint(buf, &mut pos)? as usize,
            (3, 2) => {
                let res = read_length_delimited(buf, &mut pos)?;
                let mut rp = 0usize;
                while rp < res.len() {
                    let (rf, rw) = read_tag(res, &mut rp)?;
                    match (rf, rw) {
                        (3, 2) => {
                            let kd = read_length_delimited(res, &mut rp)?;
                            if kd.len() >= ALTS_REKEY_KEY_DATA_LEN {
                                let mut arr = [0u8; ALTS_REKEY_KEY_DATA_LEN];
                                arr.copy_from_slice(&kd[..ALTS_REKEY_KEY_DATA_LEN]);
                                out.key_data = Some(arr);
                            }
                        }
                        (8, 0) => {
                            out.max_frame_size = read_varint(res, &mut rp)? as u32;
                        }
                        _ => skip_field(res, &mut rp, rw)?,
                    }
                }
            }
            (4, 2) => {
                let st = read_length_delimited(buf, &mut pos)?;
                let mut sp = 0usize;
                while sp < st.len() {
                    let (sf, sw) = read_tag(st, &mut sp)?;
                    match (sf, sw) {
                        (1, 0) => out.status_code = read_varint(st, &mut sp)? as u32,
                        (2, 2) => {
                            out.status_details =
                                String::from_utf8_lossy(read_length_delimited(st, &mut sp)?)
                                    .into_owned();
                        }
                        _ => skip_field(st, &mut sp, sw)?,
                    }
                }
            }
            _ => skip_field(buf, &mut pos, wt)?,
        }
    }
    Ok(out)
}

pub async fn connect_alts_stream(
    peer_addr: SocketAddr,
    handshaker_channel: Channel,
) -> io::Result<AltsStream> {
    connect_alts_stream_bounded(peer_addr, handshaker_channel, Duration::from_secs(10)).await
}

async fn connect_alts_stream_bounded(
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
    let mut tcp = tokio::time::timeout(Duration::from_millis(2500), TcpStream::connect(peer_addr))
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

    let (tx, rx) = mpsc::channel::<Bytes>(8);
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
    let mut peer_in_buf = Vec::with_capacity(4096);
    let mut peer_scratch = [0u8; 4096];

    for _round in 0..32 {
        let Some(msg_res) = resp_stream.next().await else {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Handshaker stream ended early",
            ));
        };
        let msg_bytes = msg_res.map_err(|e| io::Error::other(format!("Handshaker recv: {e}")))?;
        let resp = decode_alts_handshaker_resp(&msg_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        if resp.status_code != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "ALTS handshaker error {}: {}",
                    resp.status_code, resp.status_details
                ),
            ));
        }

        if resp.bytes_consumed > peer_in_buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ALTS handshaker consumed more bytes than supplied",
            ));
        }
        peer_in_buf.drain(..resp.bytes_consumed);
        if !resp.out_frames.is_empty() {
            tcp.write_all(&resp.out_frames).await?;
        }
        if let Some(key_data) = resp.key_data {
            let max_plain_chunk = if resp.max_frame_size > 0 {
                if resp.max_frame_size < 16 * 1024 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "ALTS negotiated frame size is below 16 KiB",
                    ));
                }
                (resp.max_frame_size as usize).min(256 * 1024) - ALTS_FRAME_OVERHEAD
            } else {
                128 * 1024 - ALTS_FRAME_OVERHEAD
            };
            let mut stream = AltsStream::new(tcp, &key_data, max_plain_chunk);
            // TCP may coalesce the last handshake bytes and the first ALTS record.
            stream.rx_wire_buf.extend_from_slice(&peer_in_buf);
            return Ok(stream);
        }
        if peer_in_buf.is_empty() || (resp.bytes_consumed == 0 && resp.out_frames.is_empty()) {
            let n = tokio::time::timeout(Duration::from_millis(2500), tcp.read(&mut peer_scratch))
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

#[cfg(test)]
mod transport_tests {
    use super::*;
    use std::convert::Infallible;
    use std::future::Future;
    use tonic::server::NamedService;
    use tonic::transport::Endpoint;
    type RespStream =
        Pin<Box<dyn futures_util::Stream<Item = Result<Bytes, tonic::Status>> + Send>>;
    type BoxF<T> = Pin<Box<dyn Future<Output = T> + Send>>;
    #[derive(Clone)]
    struct FakeHandshaker(u64);
    impl NamedService for FakeHandshaker {
        const NAME: &'static str = "grpc.gcp.HandshakerService";
    }
    impl tower::Service<http::Request<tonic::body::BoxBody>> for FakeHandshaker {
        type Response = http::Response<tonic::body::BoxBody>;
        type Error = Infallible;
        type Future = BoxF<Result<Self::Response, Self::Error>>;
        fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }
        fn call(&mut self, req: http::Request<tonic::body::BoxBody>) -> Self::Future {
            let service = self.clone();
            Box::pin(async move {
                Ok(tonic::server::Grpc::new(RawBytesCodec)
                    .streaming(service, req)
                    .await)
            })
        }
    }
    impl tonic::server::StreamingService<Bytes> for FakeHandshaker {
        type Response = Bytes;
        type ResponseStream = RespStream;
        type Future = BoxF<Result<tonic::Response<RespStream>, tonic::Status>>;
        fn call(&mut self, req: tonic::Request<tonic::Streaming<Bytes>>) -> Self::Future {
            let consumed = self.0;
            Box::pin(async move {
                if consumed == 0 {
                    return futures_util::future::pending().await;
                }
                let mut input = req.into_inner();
                input.message().await?.unwrap();
                let (tx, rx) = mpsc::channel(2);
                tokio::spawn(async move {
                    let mut first = Vec::new();
                    put_bytes_field(1, b"client", &mut first);
                    tx.send(Ok(Bytes::from(first))).await.unwrap();
                    let next = input.message().await.unwrap().unwrap();
                    let mut p = 0;
                    assert_eq!(read_tag(&next, &mut p).unwrap(), (3, 2));
                    let next_inner = read_length_delimited(&next, &mut p).unwrap();
                    let mut q = 0;
                    assert_eq!(read_tag(next_inner, &mut q).unwrap(), (1, 2));
                    let bytes = read_length_delimited(next_inner, &mut q).unwrap();
                    assert!(bytes.len() > 1, "peer data was not coalesced in this test");
                    let mut result = Vec::new();
                    put_bytes_field(3, &[0; 44], &mut result);
                    put_varint_field(8, 16384, &mut result);
                    let mut final_resp = Vec::new();
                    put_varint_field(2, consumed, &mut final_resp);
                    put_bytes_field(3, &result, &mut final_resp);
                    tx.send(Ok(Bytes::from(final_resp))).await.unwrap();
                });
                Ok(tonic::Response::new(
                    Box::pin(ReceiverStream::new(rx)) as RespStream
                ))
            })
        }
    }
    #[test]
    fn handshake_preserves_coalesced_application_frame() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let hs_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let hs_addr = hs_listener.local_addr().unwrap();
            let incoming = futures_util::stream::unfold(hs_listener, |listener| async {
                Some((listener.accept().await.map(|(s, _)| s), listener))
            });
            tokio::spawn(async {
                tonic::transport::Server::builder()
                    .add_service(FakeHandshaker(1))
                    .serve_with_incoming(incoming)
                    .await
                    .unwrap();
            });
            let peer = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let peer_addr = peer.local_addr().unwrap();
            tokio::spawn(async move {
                let (mut socket, _) = peer.accept().await.unwrap();
                let mut buf = [0; 6];
                socket.read_exact(&mut buf).await.unwrap();
                let mut wire = BytesMut::new();
                wire.extend_from_slice(b"x");
                AltsRekeyCrypter::new(&[0; 44], false)
                    .encrypt_record(b"hello", &mut wire)
                    .unwrap();
                socket.write_all(&wire).await.unwrap();
                futures_util::future::pending::<()>().await;
            });
            let hs = Endpoint::from_shared(format!("http://{hs_addr}"))
                .unwrap()
                .connect()
                .await
                .unwrap();
            let mut stream = connect_alts_stream(peer_addr, hs).await.unwrap();
            let mut buf = [0; 5];
            let result =
                tokio::time::timeout(Duration::from_millis(100), stream.read_exact(&mut buf)).await;
            assert!(result.is_ok(), "application record lost: {result:?}");
            assert_eq!(&buf, b"hello");
        });
    }
    #[test]
    fn stalled_handshake_is_bounded() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let hs_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let hs_addr = hs_listener.local_addr().unwrap();
            let incoming = futures_util::stream::unfold(hs_listener, |listener| async {
                Some((listener.accept().await.map(|(s, _)| s), listener))
            });
            tokio::spawn(async {
                tonic::transport::Server::builder()
                    .add_service(FakeHandshaker(0))
                    .serve_with_incoming(incoming)
                    .await
                    .unwrap();
            });
            let peer = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let peer_addr = peer.local_addr().unwrap();
            tokio::spawn(async move {
                let (mut socket, _) = peer.accept().await.unwrap();
                let mut buf = [0; 6];
                socket.read_exact(&mut buf).await.unwrap();
                let mut wire = BytesMut::new();
                wire.extend_from_slice(b"x");
                AltsRekeyCrypter::new(&[0; 44], false)
                    .encrypt_record(b"hello", &mut wire)
                    .unwrap();
                socket.write_all(&wire).await.unwrap();
                futures_util::future::pending::<()>().await;
            });
            let hs = Endpoint::from_shared(format!("http://{hs_addr}"))
                .unwrap()
                .connect()
                .await
                .unwrap();
            let result =
                connect_alts_stream_bounded(peer_addr, hs, Duration::from_millis(40)).await;
            assert!(matches!(result, Err(ref error) if error.kind() == io::ErrorKind::TimedOut));
        });
    }
    #[test]
    fn frames_respect_negotiated_total_limit() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let (socket, accepted) = tokio::join!(TcpStream::connect(addr), listener.accept());
            let mut stream =
                AltsStream::new(socket.unwrap(), &[0; 44], 16384 - ALTS_FRAME_OVERHEAD);
            let (mut peer, _) = accepted.unwrap();
            stream.write_all(&[0; 16384]).await.unwrap();
            stream.flush().await.unwrap();
            let mut header = [0; 4];
            peer.read_exact(&mut header).await.unwrap();
            let wire_len = 4 + u32::from_le_bytes(header) as usize;
            assert_eq!(wire_len, 16384);
        });
    }

    #[test]
    fn decrypt_partial_and_multiple_frames_preserves_boundaries() {
        let key = [9; ALTS_REKEY_KEY_DATA_LEN];
        let mut tx = AltsRekeyCrypter::new(&key, false);
        let mut rx = AltsRekeyCrypter::new(&key, false);
        let mut encoded = BytesMut::new();
        tx.encrypt_record(b"alpha", &mut encoded).unwrap();
        let first_len = encoded.len();
        tx.encrypt_record(b"bravo-charlie", &mut encoded).unwrap();
        let mut wire = BytesMut::with_capacity(encoded.len());
        let mut plain = BytesMut::new();
        wire.extend_from_slice(&encoded[..ALTS_FRAME_HEADER_LEN - 1]);
        assert!(!rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
        wire.extend_from_slice(&encoded[ALTS_FRAME_HEADER_LEN - 1..first_len - 1]);
        assert!(!rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
        assert_eq!(wire.len(), first_len - 1);
        assert!(plain.is_empty());
        wire.extend_from_slice(&encoded[first_len - 1..]);
        assert!(rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
        assert_eq!(&plain.split_to(2)[..], b"al");
        assert_eq!(&plain[..], b"pha");
        assert_eq!(wire.len(), encoded.len() - first_len);
        plain.advance(3);
        assert!(plain.is_empty());
        let second_address = wire.as_ptr().wrapping_add(ALTS_FRAME_HEADER_LEN);
        assert!(rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
        assert_eq!(&plain[..], b"bravo-charlie");
        assert_eq!(plain.as_ptr(), second_address);
        assert!(wire.is_empty());
    }

    #[test]
    fn alts_wire_vectors_cross_rekey_boundary_in_both_directions() {
        // Independent AES-GCM vectors for key_data = 0..43 and plaintext "kv".
        let key = std::array::from_fn(|i| i as u8);
        for (client_tx, records) in [
            (
                true,
                [
                    [
                        0x89, 0xc7, 0xa3, 0x5c, 0xbd, 0x32, 0x08, 0x95, 0xac, 0x8f, 0x6c, 0xf8,
                        0x25, 0x3a, 0xda, 0x75, 0xfd, 0x51,
                    ],
                    [
                        0xd6, 0x98, 0x44, 0xa8, 0xff, 0xb0, 0xae, 0x4f, 0xdf, 0x4f, 0x81, 0xba,
                        0xe9, 0x39, 0x4c, 0x61, 0x20, 0x64,
                    ],
                ],
            ),
            (
                false,
                [
                    [
                        0x42, 0xe1, 0x31, 0x1b, 0x09, 0x17, 0x7c, 0x7a, 0xe6, 0x85, 0x5c, 0xe4,
                        0xa1, 0x2d, 0x37, 0xb8, 0x38, 0x61,
                    ],
                    [
                        0x04, 0x26, 0xb9, 0x2f, 0x0a, 0x61, 0x77, 0x9f, 0xfc, 0xa5, 0xcd, 0xb7,
                        0x8d, 0x3f, 0x10, 0x9a, 0x7b, 0x86,
                    ],
                ],
            ),
        ] {
            let mut tx = AltsRekeyCrypter::new(&key, client_tx);
            let mut rx = AltsRekeyCrypter::new(&key, client_tx);
            tx.ctr[..2].fill(0xff);
            rx.ctr[..2].fill(0xff);
            for expected in records {
                let mut wire = BytesMut::new();
                tx.encrypt_record(b"kv", &mut wire).unwrap();
                assert_eq!(&wire[..8], &[22, 0, 0, 0, 6, 0, 0, 0]);
                assert_eq!(&wire[8..], &expected);
                let mut plain = BytesMut::new();
                assert!(rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
                assert_eq!(&plain[..], b"kv");
            }
        }
    }

    #[test]
    fn decrypt_authentication_failure_publishes_no_plaintext() {
        let key = [13; ALTS_REKEY_KEY_DATA_LEN];
        for nonempty in [false, true] {
            for corrupt_payload in [false, true] {
                let mut tx = AltsRekeyCrypter::new(&key, false);
                let mut rx = AltsRekeyCrypter::new(&key, false);
                let mut valid = BytesMut::new();
                tx.encrypt_record(b"authenticated", &mut valid).unwrap();
                let mut wire = BytesMut::from(&valid[..]);
                let byte = if corrupt_payload {
                    ALTS_FRAME_HEADER_LEN
                } else {
                    wire.len() - 1
                };
                wire[byte] ^= 1;
                let initial: &[u8] = if nonempty { b"already-published" } else { b"" };
                let mut plain = BytesMut::from(initial);
                let error = rx
                    .try_decrypt_next_frame(&mut wire, &mut plain)
                    .unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::InvalidData);
                assert_eq!(&plain[..], initial);
                // A rejected frame must not advance the record nonce.
                assert!(rx.try_decrypt_next_frame(&mut valid, &mut plain).unwrap());
                if nonempty {
                    assert_eq!(&plain[..], b"already-publishedauthenticated");
                } else {
                    assert_eq!(&plain[..], b"authenticated");
                }
            }
        }
    }
}
