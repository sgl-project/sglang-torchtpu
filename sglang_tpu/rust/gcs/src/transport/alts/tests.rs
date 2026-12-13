use super::handshake::connect_alts_stream_bounded;
use super::*;
use crate::wire::{
    put_bytes_field, put_varint_field, read_length_delimited, read_tag, RawBytesCodec,
};
use bytes::Bytes;
use std::convert::Infallible;
use std::future::Future;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::server::NamedService;
use tonic::transport::Endpoint;
type RespStream = Pin<Box<dyn futures_util::Stream<Item = Result<Bytes, tonic::Status>> + Send>>;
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
                put_bytes_field(1, b"grpc", &mut result);
                put_bytes_field(2, b"ALTSRP_GCM_AES128_REKEY", &mut result);
                put_bytes_field(3, &[0; 44], &mut result);
                let mut identity = Vec::new();
                put_bytes_field(1, b"test@example.com", &mut identity);
                put_bytes_field(4, &identity, &mut result);
                let mut versions = Vec::new();
                for field in [1, 2] {
                    put_bytes_field(field, &[8, 2, 16, 1], &mut versions);
                }
                put_bytes_field(7, &versions, &mut result);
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

async fn handshake_peer(consumed: u64) -> (std::net::SocketAddr, tonic::transport::Channel) {
    let hs_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hs_addr = hs_listener.local_addr().unwrap();
    let incoming = futures_util::stream::unfold(hs_listener, |listener| async {
        Some((listener.accept().await.map(|(s, _)| s), listener))
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(FakeHandshaker(consumed))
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
        AltsRekeyCrypter::new(&[0; ALTS_REKEY_KEY_DATA_LEN], false)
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
    (peer_addr, hs)
}

#[tokio::test]
async fn handshake_preserves_coalesced_application_frame() {
    let (peer_addr, hs) = handshake_peer(1).await;
    let mut stream = connect_alts_stream(peer_addr, hs).await.unwrap();
    let mut buf = [0; 5];
    let result =
        tokio::time::timeout(Duration::from_millis(100), stream.read_exact(&mut buf)).await;
    assert!(result.is_ok(), "application record lost: {result:?}");
    assert_eq!(&buf, b"hello");
}

#[tokio::test]
async fn stalled_handshake_is_bounded() {
    let (peer_addr, hs) = handshake_peer(0).await;
    let result = connect_alts_stream_bounded(peer_addr, hs, Duration::from_millis(40)).await;
    assert!(matches!(result, Err(ref error) if error.kind() == io::ErrorKind::TimedOut));
}

/// Ciphertext left buffered after the socket fills must not be sent twice or lost.
#[tokio::test]
async fn writes_under_socket_backpressure_arrive_once_and_in_order() {
    let key = [7; ALTS_REKEY_KEY_DATA_LEN];
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (socket, accepted) = tokio::join!(TcpStream::connect(addr), listener.accept());
    let mut stream = AltsStream::new(socket.unwrap(), &key, 16384 - ALTS_FRAME_OVERHEAD);
    let (mut peer, _) = accepted.unwrap();
    let plain: Vec<u8> = (0..32u32 * 1024 * 1024)
        .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
        .collect();

    let writer = tokio::spawn(async move {
        stream.write_all(&plain).await.unwrap();
        stream.flush().await.unwrap();
        stream.shutdown().await.unwrap();
        plain
    });
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let mut rx = AltsRekeyCrypter::new(&key, true);
    let mut wire = BytesMut::new();
    let mut frame = BytesMut::new();
    let mut got: Vec<u8> = Vec::new();
    loop {
        let n = peer.read_buf(&mut wire).await.unwrap();
        while rx.try_decrypt_next_frame(&mut wire, &mut frame).unwrap() {
            got.extend_from_slice(&frame);
            frame = BytesMut::new();
        }
        if n == 0 {
            break;
        }
    }
    let expected = writer.await.unwrap();
    assert_eq!(got.len(), expected.len());
    assert!(got == expected);
}

#[tokio::test]
async fn frames_respect_negotiated_total_limit() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (socket, accepted) = tokio::join!(TcpStream::connect(addr), listener.accept());
    let mut stream = AltsStream::new(socket.unwrap(), &[0; 44], 16384 - ALTS_FRAME_OVERHEAD);
    let (mut peer, _) = accepted.unwrap();
    stream.write_all(&[0; 16384]).await.unwrap();
    stream.flush().await.unwrap();
    let mut header = [0; 4];
    peer.read_exact(&mut header).await.unwrap();
    let wire_len = 4 + u32::from_le_bytes(header) as usize;
    assert_eq!(wire_len, 16384);
}
