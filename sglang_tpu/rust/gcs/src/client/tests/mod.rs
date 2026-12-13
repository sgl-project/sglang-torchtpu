use super::read_target::ReadTarget;
use super::*;
use crate::messages::{
    encode_bidi_write_request, FirstWriteSpec, ObjectMeta, BIDI_WRITE_OBJECT_PATH, GET_OBJECT_PATH,
    MAX_WRITE_CHUNK_BYTES, READ_OBJECT_PATH,
};
use crate::wire::{
    put_bytes_field, put_varint_field, read_length_delimited, read_tag, read_varint, skip_field,
    RawBytesCodec,
};
use bytes::Bytes;
use futures_util::StreamExt;
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::task::{Context, Poll};
use tonic::server::NamedService;
use tonic::transport::Endpoint;

use fake_server::{Pacing, ReadMode, ReadServer, DENIED_CALLS};
use fake_storage::{
    fake_object_meta, fake_storage_read, optional_proto_int, proto_bytes, proto_fixed32,
    FakeStorage, FakeStorageUnary,
};

// SAFETY (every `unsafe` batch call below): the pointers are live local buffers or layer
// pools that the test keeps alive and does not touch while the call runs.
type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;
type ResponseStream =
    Pin<Box<dyn futures_util::Stream<Item = Result<Bytes, tonic::Status>> + Send>>;

fn test_client(mode: ReadMode) -> GcsClient {
    test_client_with_options(mode, 1, true)
}

fn test_client_with_channels(mode: ReadMode, channels: usize) -> GcsClient {
    test_client_with_options(mode, channels, true)
}

fn test_client_with_options(mode: ReadMode, channels: usize, appendable: bool) -> GcsClient {
    let runtime = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap(),
    );
    let channel = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let incoming = futures_util::stream::unfold(listener, |listener| async {
            Some((listener.accept().await.map(|(stream, _)| stream), listener))
        });
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(ReadServer(mode))
                .serve_with_incoming(incoming)
                .await
                .unwrap();
        });
        Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect()
            .await
            .unwrap()
    });
    let mut state = GcsClientState::new(
        canonical_bucket_name("test"),
        appendable,
        GcsTransport::fixed(vec![channel; channels]),
    );
    state.read_timeout = Duration::from_millis(500);
    state.operation_timeout = Duration::from_millis(500);
    GcsClient {
        state: Arc::new(state),
        runtime,
    }
}

fn fake_storage_client(state: &Arc<FakeStorage>) -> GcsClient {
    test_client(ReadMode::Storage(state.clone()))
}

// Two layers of 2 bytes, three pages: page p of layer l sits at layers[l][2p..2p+2].
fn layer_pool(fill: u8) -> [[u8; 6]; 2] {
    [[fill; 6]; 2]
}

fn layer_bases(layers: &mut [[u8; 6]; 2]) -> Vec<usize> {
    layers.iter_mut().map(|l| l.as_mut_ptr() as usize).collect()
}

fn write_one(client: &GcsClient) -> bool {
    let data = *b"abcd";
    let flags = unsafe {
        client.batch_write_from_ptrs(vec!["page".into()], vec![data.as_ptr() as usize], vec![4])
    };
    flags[0]
}

fn read_one(client: &GcsClient) -> bool {
    let mut dst = [0u8; 4];
    let flags = unsafe {
        client.batch_read_into_ptrs(
            vec!["page".into()],
            vec![dst.as_mut_ptr() as usize],
            vec![4],
        )
    };
    flags[0]
}

fn regional(fail_times: usize, appendable: bool) -> (GcsClient, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let server = ReadMode::Regional {
        code: tonic::Code::ResourceExhausted,
        fail_times,
        calls: calls.clone(),
    };
    (test_client_with_options(server, 1, appendable), calls)
}

fn read_pages(client: &GcsClient, bufs: &mut [[u8; 4]]) -> Vec<bool> {
    let keys = (0..bufs.len()).map(|i| format!("k{i}")).collect();
    let ptrs = bufs.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
    unsafe { client.batch_read_into_ptrs(keys, ptrs, vec![4; bufs.len()]) }
}

mod concurrency;
mod delete;
mod exists;
mod fake_server;
mod fake_storage;
mod list;
mod read;
mod read_target;
mod retry;
mod write;
