use super::dest::{Dst, PageLayout};
use super::*;
use crate::wire::{
    put_bytes_field, put_varint_field, read_length_delimited, read_tag, read_varint, skip_field,
};
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use tonic::server::NamedService;

// SAFETY (every `unsafe` batch call below): the pointers are live local buffers or layer
// pools that the test keeps alive and does not touch while the call runs.
type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;
type ResponseStream =
    Pin<Box<dyn futures_util::Stream<Item = Result<Bytes, tonic::Status>> + Send>>;

/// Payload, its CRC32C, and the whole-object CRC32C of the final chunk.
type WrittenChunk = (Vec<u8>, u32, Option<u32>);

#[derive(Clone)]
enum ReadMode {
    /// Chunks of an object whose metadata is missing.
    Ranges(Vec<(u64, Vec<u8>)>),
    /// Chunks of a valid 4-byte page.
    PageChunks(Vec<(u64, Vec<u8>)>),
    Page {
        size: u64,
        corrupt_crc: bool,
    },
    Metadata(Arc<RwLock<BTreeMap<String, Result<u64, tonic::Code>>>>),
    Storage(Arc<FakeStorage>),
    WriteSuccess,
    /// Collects the chunks of one write and checks each CRC32C, then acknowledges it.
    WriteCapture(Arc<Mutex<Vec<WrittenChunk>>>),
    Stall,
    Delayed,
    Paced(Arc<Pacing>),
}

/// A 4-byte page object served slowly, to observe how many reads are open at once and to
/// make one request a straggler: it sends "zz" at the start of the page and then hangs.
struct Pacing {
    open: AtomicUsize,
    peak_open: AtomicUsize,
    requests: AtomicUsize,
    /// Index (in arrival order) of the request that straggles.
    straggler: Option<usize>,
    delay: Duration,
}

impl Pacing {
    fn new(straggler: Option<usize>, delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            open: AtomicUsize::new(0),
            peak_open: AtomicUsize::new(0),
            requests: AtomicUsize::new(0),
            straggler,
            delay,
        })
    }

    /// Returns true when this request is the straggler.
    async fn serve(&self) -> bool {
        let request = self.requests.fetch_add(1, Ordering::SeqCst);
        let open = self.open.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_open.fetch_max(open, Ordering::SeqCst);
        if self.straggler == Some(request) {
            return true;
        }
        tokio::time::sleep(self.delay).await;
        self.open.fetch_sub(1, Ordering::SeqCst);
        false
    }
}

#[derive(Clone)]
struct ReadServer(ReadMode);

impl NamedService for ReadServer {
    const NAME: &'static str = "google.storage.v2.Storage";
}

impl tower::Service<http::Request<tonic::body::BoxBody>> for ReadServer {
    type Response = http::Response<tonic::body::BoxBody>;
    type Error = Infallible;
    type Future = BoxFuture<Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<tonic::body::BoxBody>) -> Self::Future {
        let service = self.clone();
        Box::pin(async move {
            let mut grpc = tonic::server::Grpc::new(RawBytesCodec);
            if let ReadMode::Storage(state) = &service.0 {
                if !req.uri().path().ends_with("/BidiReadObject") {
                    let method = req.uri().path().rsplit('/').next().unwrap().to_owned();
                    return Ok(grpc
                        .unary(FakeStorageUnary(state.clone(), method), req)
                        .await);
                }
            }
            if req.uri().path().ends_with("/GetObject") {
                return Ok(grpc.unary(service, req).await);
            }
            Ok(grpc.streaming(service, req).await)
        })
    }
}

impl tonic::server::StreamingService<Bytes> for ReadServer {
    type Response = Bytes;
    type ResponseStream = ResponseStream;
    type Future = BoxFuture<Result<tonic::Response<ResponseStream>, tonic::Status>>;

    fn call(&mut self, req: tonic::Request<tonic::Streaming<Bytes>>) -> Self::Future {
        let mode = self.0.clone();
        Box::pin(async move {
            let mut stream = req.into_inner();
            let bytes = stream.message().await?.unwrap();
            if let ReadMode::WriteCapture(chunks) = &mode {
                let mut message = Some(bytes);
                let mut written = 0u64;
                while let Some(msg) = message {
                    let data = proto_bytes(&msg, 4);
                    written += proto_bytes(&data, 1).len() as u64;
                    chunks.lock().unwrap().push((
                        proto_bytes(&data, 1),
                        proto_fixed32(&data, 2).unwrap(),
                        proto_fixed32(&proto_bytes(&msg, 6), 1),
                    ));
                    message = stream.message().await?;
                }
                let mut response = Vec::new();
                put_varint_field(1, written, &mut response);
                return Ok(tonic::Response::new(
                    Box::pin(futures_util::stream::iter(vec![Ok(Bytes::from(response))]))
                        as ResponseStream,
                ));
            }
            if matches!(mode, ReadMode::WriteSuccess) {
                let mut response = Vec::new();
                put_varint_field(1, 4, &mut response);
                return Ok(tonic::Response::new(
                    Box::pin(futures_util::stream::iter(vec![Ok(Bytes::from(response))]))
                        as ResponseStream,
                ));
            }

            if let ReadMode::Storage(state) = &mode {
                return fake_storage_read(state.clone(), bytes).await;
            }
            let page = match &mode {
                ReadMode::Page { size, corrupt_crc } => Some((*size, *corrupt_crc)),
                ReadMode::Paced(_) | ReadMode::PageChunks(_) => Some((4, false)),
                _ => None,
            };
            let mut straggler = false;
            match &mode {
                ReadMode::Paced(pacing) => straggler = pacing.serve().await,
                ReadMode::Stall => return futures_util::future::pending().await,
                ReadMode::Delayed => tokio::time::sleep(Duration::from_millis(150)).await,
                _ => (),
            }
            let ranges = match mode {
                ReadMode::Ranges(ranges) | ReadMode::PageChunks(ranges) => ranges,
                ReadMode::Paced(_) if straggler => {
                    vec![(0, b"zz".to_vec()), (2, b"zz".to_vec())]
                }
                ReadMode::Page { .. } | ReadMode::Paced(_) | ReadMode::Delayed => {
                    vec![(0, b"abcd".to_vec())]
                }
                ReadMode::Stall
                | ReadMode::Metadata(_)
                | ReadMode::Storage(_)
                | ReadMode::WriteSuccess
                | ReadMode::WriteCapture(_) => unreachable!(),
            };
            let mut messages = Vec::new();
            let count = ranges.len();
            for (idx, (offset, content)) in ranges.into_iter().enumerate() {
                let mut msg = Vec::new();
                if let Some((size, _)) = page {
                    let mut meta = Vec::new();
                    put_varint_field(6, size, &mut meta);
                    put_varint_field(3, 1, &mut meta);
                    put_bytes_field(4, &meta, &mut msg);
                }
                let mut data = Vec::new();
                put_bytes_field(1, &content, &mut data);
                if let Some((_, corrupt)) = page {
                    crate::wire::put_fixed32_field(
                        2,
                        crc32c::crc32c(&content) ^ u32::from(corrupt),
                        &mut data,
                    );
                }
                let mut range = Vec::new();
                put_varint_field(1, offset, &mut range);
                put_varint_field(3, 1, &mut range);
                let mut object_data = Vec::new();
                put_bytes_field(1, &data, &mut object_data);
                put_bytes_field(2, &range, &mut object_data);
                put_varint_field(3, u64::from(idx + 1 == count), &mut object_data);
                put_bytes_field(6, &object_data, &mut msg);
                messages.push(Ok(Bytes::from(msg)));
            }
            if straggler {
                // The first half of the page arrives, then the stream hangs.
                messages.truncate(1);
                let stream =
                    futures_util::stream::iter(messages).chain(futures_util::stream::pending());
                return Ok(tonic::Response::new(Box::pin(stream) as ResponseStream));
            }
            let stream = futures_util::stream::iter(messages);
            Ok(tonic::Response::new(Box::pin(stream) as ResponseStream))
        })
    }
}

fn test_client(mode: ReadMode) -> GcsClient {
    test_client_with_channels(mode, 1)
}

fn test_client_with_channels(mode: ReadMode, channels: usize) -> GcsClient {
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
    let config = ClientConfig {
        meta_cache_ttl_ms: 0,
        operation_timeout: Duration::from_millis(500),
        ..ClientConfig::default()
    };
    let inner = GcsClientInner::new(
        "test".into(),
        &config,
        ChannelPools {
            bidi: vec![channel.clone(); channels],
            ctrl: vec![channel; channels],
            using_directpath: false,
        },
        // A fixed fake credential keeps these localhost tests independent of GCE/gcloud.
        TokenProvider::fixed("local-test-token"),
    );
    inner.use_appendable.store(false, Ordering::Relaxed);
    GcsClient {
        inner: Arc::new(inner),
        runtime,
    }
}

impl tonic::server::UnaryService<Bytes> for ReadServer {
    type Response = Bytes;
    type Future = BoxFuture<Result<tonic::Response<Bytes>, tonic::Status>>;
    fn call(&mut self, req: tonic::Request<Bytes>) -> Self::Future {
        let mode = self.0.clone();
        Box::pin(async move {
            let ReadMode::Metadata(state) = mode else {
                unreachable!()
            };
            let bytes = req.into_inner();
            let mut pos = 0;
            let mut key = String::new();
            while pos < bytes.len() {
                let (field, wt) = read_tag(&bytes, &mut pos).unwrap();
                if field == 2 && wt == 2 {
                    key = String::from_utf8(
                        read_length_delimited(&bytes, &mut pos).unwrap().to_vec(),
                    )
                    .unwrap();
                } else {
                    skip_field(&bytes, &mut pos, wt).unwrap();
                }
            }
            if key == "stall" {
                return futures_util::future::pending().await;
            }
            if key == "slow" {
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
            static FLAKY_CALLS: AtomicUsize = AtomicUsize::new(0);
            if key == "flaky" && FLAKY_CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(tonic::Status::unavailable("transient metadata failure"));
            }
            let value = state.read().unwrap().get(&key).cloned();
            match value {
                Some(Ok(size)) => {
                    let mut meta = Vec::new();
                    put_varint_field(6, size, &mut meta);
                    put_varint_field(3, 1, &mut meta);
                    Ok(tonic::Response::new(Bytes::from(meta)))
                }
                Some(Err(code)) => Err(tonic::Status::new(code, "injected metadata failure")),
                None => Err(tonic::Status::not_found("not published")),
            }
        })
    }
}

// Storage-shaped localhost fixture: failures are injected at the RPC boundary.
#[derive(Default)]
struct FakeStorage {
    objects: RwLock<BTreeMap<String, ObjectMeta>>,
    delete_started: tokio::sync::Notify,
    delete_release: tokio::sync::Notify,
    pause_delete: AtomicBool,
    reads: AtomicUsize,
    redirect_mode: AtomicUsize,
}

fn proto_bytes(buf: &[u8], wanted: u32) -> Vec<u8> {
    let mut pos = 0;
    while pos < buf.len() {
        let (f, w) = read_tag(buf, &mut pos).unwrap();
        if f == wanted && w == 2 {
            return read_length_delimited(buf, &mut pos).unwrap().to_vec();
        }
        skip_field(buf, &mut pos, w).unwrap();
    }
    Vec::new()
}
fn proto_int(buf: &[u8], wanted: u32) -> u64 {
    optional_proto_int(buf, wanted).unwrap_or(0)
}

fn proto_fixed32(buf: &[u8], wanted: u32) -> Option<u32> {
    let mut pos = 0;
    while pos < buf.len() {
        let (f, w) = read_tag(buf, &mut pos).unwrap();
        if f == wanted && w == 5 {
            return Some(u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()));
        }
        skip_field(buf, &mut pos, w).unwrap();
    }
    None
}

fn optional_proto_int(buf: &[u8], wanted: u32) -> Option<u64> {
    let mut pos = 0;
    while pos < buf.len() {
        let (f, w) = read_tag(buf, &mut pos).unwrap();
        if f == wanted && w == 0 {
            return Some(read_varint(buf, &mut pos).unwrap());
        }
        skip_field(buf, &mut pos, w).unwrap();
    }
    None
}
fn fake_object_meta(name: &str, size: u64, generation: i64) -> ObjectMeta {
    ObjectMeta {
        name: name.into(),
        size,
        generation,
        ..Default::default()
    }
}
fn encode_test_meta(meta: &ObjectMeta) -> Vec<u8> {
    let mut out = Vec::new();
    put_bytes_field(1, meta.name.as_bytes(), &mut out);
    put_varint_field(3, meta.generation as u64, &mut out);
    put_varint_field(6, meta.size, &mut out);
    for (k, v) in &meta.metadata {
        let mut entry = Vec::new();
        put_bytes_field(1, k.as_bytes(), &mut entry);
        put_bytes_field(2, v.as_bytes(), &mut entry);
        put_bytes_field(22, &entry, &mut out);
    }
    out
}
#[derive(Clone)]
struct FakeStorageUnary(Arc<FakeStorage>, String);
impl tonic::server::UnaryService<Bytes> for FakeStorageUnary {
    type Response = Bytes;
    type Future = BoxFuture<Result<tonic::Response<Bytes>, tonic::Status>>;
    fn call(&mut self, req: tonic::Request<Bytes>) -> Self::Future {
        let state = self.0.clone();
        let method = self.1.clone();
        Box::pin(async move {
            let req = req.into_inner();
            let mut out = Vec::new();
            match method.as_str() {
                "ListObjects" => {
                    let prefix = String::from_utf8(proto_bytes(&req, 6)).unwrap();
                    let delimited = !proto_bytes(&req, 4).is_empty();
                    let mut dirs = std::collections::BTreeSet::new();
                    for meta in state.objects.read().unwrap().values() {
                        let Some(rest) = meta.name.strip_prefix(&prefix) else {
                            continue;
                        };
                        match rest.split_once('/') {
                            Some((dir, _)) if delimited => {
                                dirs.insert(format!("{prefix}{dir}/"));
                            }
                            _ => put_bytes_field(1, &encode_test_meta(meta), &mut out),
                        }
                    }
                    for dir in dirs {
                        put_bytes_field(2, dir.as_bytes(), &mut out);
                    }
                }
                "GetObject" => {
                    let key = String::from_utf8(proto_bytes(&req, 2)).unwrap();
                    let objects = state.objects.read().unwrap();
                    let meta = objects
                        .get(&key)
                        .ok_or_else(|| tonic::Status::not_found("missing"))?;
                    out = encode_test_meta(meta);
                }
                "DeleteObject" => {
                    let key = String::from_utf8(proto_bytes(&req, 2)).unwrap();
                    let generation = proto_int(&req, 4) as i64;
                    if state.pause_delete.load(Ordering::SeqCst) {
                        state.delete_started.notify_one();
                        state.delete_release.notified().await;
                    }
                    let mut objects = state.objects.write().unwrap();
                    if objects
                        .get(&key)
                        .is_some_and(|m| generation == 0 || m.generation == generation)
                    {
                        objects.remove(&key);
                    } else {
                        return Err(tonic::Status::not_found("generation absent"));
                    }
                }
                _ => panic!("unexpected method: {method}"),
            }
            Ok(tonic::Response::new(Bytes::from(out)))
        })
    }
}
fn redirect_status() -> tonic::Status {
    let mut handle = Vec::new();
    put_bytes_field(1, b"generation-1-handle", &mut handle);
    let mut redirect = Vec::new();
    put_bytes_field(1, &handle, &mut redirect);
    put_bytes_field(2, b"route", &mut redirect);
    let mut any = Vec::new();
    put_bytes_field(
        1,
        b"type.googleapis.com/google.storage.v2.BidiReadObjectRedirectedError",
        &mut any,
    );
    put_bytes_field(2, &redirect, &mut any);
    let mut status = Vec::new();
    put_bytes_field(3, &any, &mut status);
    tonic::Status::with_details(tonic::Code::Aborted, "redirect", Bytes::from(status))
}
fn response_data(
    offset: u64,
    data: &[u8],
    done: bool,
    meta: Option<&ObjectMeta>,
    handle: bool,
) -> Bytes {
    let mut msg = Vec::new();
    if let Some(meta) = meta {
        put_bytes_field(4, &encode_test_meta(meta), &mut msg);
    }
    if handle {
        let mut rh = Vec::new();
        put_bytes_field(1, b"generation-1-handle", &mut rh);
        put_bytes_field(7, &rh, &mut msg);
    }
    let mut content = Vec::new();
    put_bytes_field(1, data, &mut content);
    crate::wire::put_fixed32_field(2, crc32c::crc32c(data), &mut content);
    let mut range = Vec::new();
    put_varint_field(1, offset, &mut range);
    put_varint_field(3, 1, &mut range);
    let mut object_data = Vec::new();
    put_bytes_field(1, &content, &mut object_data);
    put_bytes_field(2, &range, &mut object_data);
    put_varint_field(3, u64::from(done), &mut object_data);
    put_bytes_field(6, &object_data, &mut msg);
    Bytes::from(msg)
}
async fn fake_storage_read(
    state: Arc<FakeStorage>,
    request: Bytes,
) -> Result<tonic::Response<ResponseStream>, tonic::Status> {
    let attempt = state.reads.fetch_add(1, Ordering::SeqCst);
    let spec = proto_bytes(&request, 1);
    let range = proto_bytes(&request, 8);
    let offset = proto_int(&range, 1);
    let length = proto_int(&range, 2) as usize;
    let mode = state.redirect_mode.load(Ordering::SeqCst);
    let meta = fake_object_meta("page", 4, 1);
    if mode > 0 {
        if mode == 1 && attempt == 0 {
            return Err(redirect_status());
        }
        if mode >= 2 && attempt == 0 {
            let first = response_data(0, b"zz", false, Some(&meta), true);
            // Delay the status so tonic delivers the metadata/partial data first.
            let stream = futures_util::stream::once(async { Ok(first) }).chain(
                futures_util::stream::once(async move {
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    Err(if mode == 6 {
                        tonic::Status::unavailable("partial stream failure")
                    } else {
                        redirect_status()
                    })
                }),
            );
            return Ok(tonic::Response::new(Box::pin(stream)));
        }
        let has_handle = !proto_bytes(&spec, 13).is_empty();
        if mode >= 2 {
            assert_eq!(
                proto_int(&spec, 3),
                1,
                "retry must pin the observed generation"
            );
            assert!(
                has_handle,
                "validated handle should survive a compatible retry"
            );
        }
        let meta2 = fake_object_meta(
            "page",
            if mode == 4 { 8 } else { 4 },
            if mode == 3 {
                2
            } else if mode == 5 {
                0
            } else {
                1
            },
        );
        let response_meta = if (3..=5).contains(&mode) || !has_handle {
            Some(&meta2)
        } else {
            None
        };
        let msg = response_data(0, b"abcd", true, response_meta, false);
        return Ok(tonic::Response::new(Box::pin(futures_util::stream::iter(
            vec![Ok(msg)],
        ))));
    }
    let mut messages = Vec::new();
    for start in (0..length).step_by(1024 * 1024) {
        let end = (start + 1024 * 1024).min(length);
        messages.push(Ok(response_data(
            offset + start as u64,
            &vec![7; end - start],
            end == length,
            None,
            false,
        )));
    }
    Ok(tonic::Response::new(Box::pin(futures_util::stream::iter(
        messages,
    ))))
}
fn fake_storage_client(state: &Arc<FakeStorage>) -> GcsClient {
    test_client(ReadMode::Storage(state.clone()))
}

impl GcsClient {
    /// Remote metadata for every key, bypassing the metadata cache.
    fn batch_exists_fresh(&self, keys: Vec<String>) -> Vec<bool> {
        self.runtime.block_on(async {
            let mut found = Vec::with_capacity(keys.len());
            for key in keys {
                found.push(matches!(
                    self.get_object_meta_retrying(&key).await,
                    Ok(Some(_))
                ));
            }
            found
        })
    }
}

mod budget_hedge;
mod dirs;
mod meta_cache;
mod read;
