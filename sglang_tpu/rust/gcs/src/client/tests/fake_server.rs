//! Scripted responses and pacing for a localhost storage server.

use super::*;

/// Payload, its CRC32C, and the whole-object CRC32C of the final chunk.
type WrittenChunk = (Vec<u8>, u32, Option<u32>);

#[derive(Clone)]
pub(super) enum ReadMode {
    /// Chunks of an object whose metadata is missing.
    Ranges(Vec<(u64, Vec<u8>)>),
    /// Chunks of a valid 4-byte page.
    PageChunks(Vec<(u64, Vec<u8>)>),
    /// The 4-byte page "abcd" with a valid CRC32C but no object metadata.
    ChecksummedNoMetadata,
    Page {
        size: u64,
        corrupt_crc: bool,
    },
    Metadata(Arc<RwLock<BTreeMap<String, Result<u64, tonic::Code>>>>),
    Storage(Arc<FakeStorage>),
    WriteSuccess,
    /// A full-sized resource, still open for append.
    WriteOpenOnly,
    WriteProgressOnly,
    WriteNoResponse,
    /// Refuses every write with InvalidArgument, as a bad key or metadata would.
    WriteInvalid,
    /// Collects the chunks of one write and checks each CRC32C, then acknowledges it.
    WriteCapture(Arc<Mutex<Vec<WrittenChunk>>>),
    Stall,
    /// Fails the first `fail_times` requests with `code`, then serves a valid 4-byte page;
    /// `calls` counts every request.
    FailThenPage {
        code: tonic::Code,
        fail_times: usize,
        /// Acknowledges a 4-byte write instead of serving a page.
        write: bool,
        calls: Arc<AtomicUsize>,
    },
    Paced(Arc<Pacing>),
    /// Serve a two-chunk bidi read after any injected failures. Reject duplicate writes.
    Regional {
        code: tonic::Code,
        fail_times: usize,
        calls: Arc<AtomicUsize>,
    },
}

/// Delay responses to observe concurrent reads and deadlines.
pub(super) struct Pacing {
    open: AtomicUsize,
    pub(super) peak_open: AtomicUsize,
    delay: Duration,
}

impl Pacing {
    pub(super) fn new(delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            open: AtomicUsize::new(0),
            peak_open: AtomicUsize::new(0),
            delay,
        })
    }

    async fn serve(&self) {
        let open = self.open.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_open.fetch_max(open, Ordering::SeqCst);
        tokio::time::sleep(self.delay).await;
        self.open.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone)]
pub(super) struct ReadServer(pub(super) ReadMode);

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
            if matches!(service.0, ReadMode::Regional { .. }) {
                match req.uri().path() {
                    BIDI_WRITE_OBJECT_PATH => {
                        return Ok(tonic::Status::failed_precondition("object exists").into_http());
                    }
                    READ_OBJECT_PATH | GET_OBJECT_PATH => {}
                    _ => return Ok(tonic::Status::unimplemented("unexpected RPC").into_http()),
                }
            }
            if req.uri().path() == READ_OBJECT_PATH {
                return Ok(grpc.server_streaming(service, req).await);
            }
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
            if matches!(mode, ReadMode::WriteInvalid) {
                return Err(tonic::Status::invalid_argument("rejected"));
            }
            if let Some(status) = injected_failure(&mode) {
                return Err(status);
            }
            let mut stream = req.into_inner();
            let bytes = stream.message().await?.unwrap();
            if matches!(mode, ReadMode::WriteNoResponse) {
                return Ok(tonic::Response::new(
                    Box::pin(futures_util::stream::empty()) as ResponseStream,
                ));
            }
            let written = match &mode {
                ReadMode::WriteCapture(chunks) => {
                    let mut message = Some(bytes.clone());
                    let mut written = 0u64;
                    while let Some(msg) = message {
                        let data = proto_bytes(&msg, 4);
                        let payload = proto_bytes(&data, 1);
                        written += payload.len() as u64;
                        chunks.lock().unwrap().push((
                            payload,
                            proto_fixed32(&data, 2).unwrap(),
                            proto_fixed32(&proto_bytes(&msg, 6), 1),
                        ));
                        message = stream.message().await?;
                    }
                    Some(written)
                }
                ReadMode::WriteSuccess
                | ReadMode::WriteOpenOnly
                | ReadMode::WriteProgressOnly
                | ReadMode::FailThenPage { write: true, .. } => {
                    Some(proto_bytes(&proto_bytes(&bytes, 4), 1).len() as u64)
                }
                _ => None,
            };
            if let Some(size) = written {
                let mut response = Vec::new();
                if matches!(mode, ReadMode::WriteProgressOnly) {
                    put_varint_field(1, size, &mut response);
                } else {
                    let mut meta = fake_object_meta("page", size, 7);
                    meta.has_finalize_time = !matches!(mode, ReadMode::WriteOpenOnly);
                    put_bytes_field(2, &fake_storage::encode_test_meta(&meta), &mut response);
                }
                return Ok(tonic::Response::new(
                    Box::pin(tokio_stream::once(Ok(Bytes::from(response)))) as ResponseStream,
                ));
            }

            if let ReadMode::Storage(state) = &mode {
                return fake_storage_read(state.clone(), bytes).await;
            }
            serve_read(mode, false).await
        })
    }
}

impl tonic::server::ServerStreamingService<Bytes> for ReadServer {
    type Response = Bytes;
    type ResponseStream = ResponseStream;
    type Future = BoxFuture<Result<tonic::Response<ResponseStream>, tonic::Status>>;

    fn call(&mut self, _req: tonic::Request<Bytes>) -> Self::Future {
        let mode = self.0.clone();
        Box::pin(async move {
            if let Some(status) = injected_failure(&mode) {
                return Err(status);
            }
            serve_read(mode, true).await
        })
    }
}

fn injected_failure(mode: &ReadMode) -> Option<tonic::Status> {
    if let ReadMode::FailThenPage {
        code,
        fail_times,
        calls,
        ..
    }
    | ReadMode::Regional {
        code,
        fail_times,
        calls,
    } = mode
    {
        if calls.fetch_add(1, Ordering::SeqCst) < *fail_times {
            return Some(tonic::Status::new(*code, "injected"));
        }
    }
    None
}

/// Serves the scripted object as a BidiReadObject stream, or as a ReadObject stream when
/// `plain` (chunks without range framing).
async fn serve_read(
    mode: ReadMode,
    plain: bool,
) -> Result<tonic::Response<ResponseStream>, tonic::Status> {
    let page = match &mode {
        ReadMode::Page { size, corrupt_crc } => Some((*size, *corrupt_crc)),
        ReadMode::Paced(_)
        | ReadMode::PageChunks(_)
        | ReadMode::Regional { .. }
        | ReadMode::FailThenPage { .. }
        | ReadMode::ChecksummedNoMetadata => Some((4, false)),
        _ => None,
    };
    match &mode {
        ReadMode::Paced(pacing) => pacing.serve().await,
        ReadMode::Stall => return futures_util::future::pending().await,
        _ => (),
    }
    let with_metadata = !matches!(mode, ReadMode::ChecksummedNoMetadata);
    let ranges = match mode {
        ReadMode::Ranges(ranges) | ReadMode::PageChunks(ranges) => ranges,
        ReadMode::Regional { .. } => vec![(0, b"ab".to_vec()), (2, b"cd".to_vec())],
        ReadMode::Page { .. }
        | ReadMode::Paced(_)
        | ReadMode::FailThenPage { .. }
        | ReadMode::ChecksummedNoMetadata => vec![(0, b"abcd".to_vec())],
        ReadMode::Stall
        | ReadMode::Metadata(_)
        | ReadMode::Storage(_)
        | ReadMode::WriteSuccess
        | ReadMode::WriteOpenOnly
        | ReadMode::WriteProgressOnly
        | ReadMode::WriteNoResponse
        | ReadMode::WriteInvalid
        | ReadMode::WriteCapture(_) => unreachable!(),
    };
    let mut messages = Vec::new();
    let count = ranges.len();
    for (idx, (offset, content)) in ranges.into_iter().enumerate() {
        let mut msg = Vec::new();
        if let Some((size, _)) = page.filter(|_| with_metadata) {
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
        if plain {
            put_bytes_field(1, &data, &mut msg);
        } else {
            let mut range = Vec::new();
            put_varint_field(1, offset, &mut range);
            put_varint_field(3, 1, &mut range);
            let mut object_data = Vec::new();
            put_bytes_field(1, &data, &mut object_data);
            put_bytes_field(2, &range, &mut object_data);
            put_varint_field(3, u64::from(idx + 1 == count), &mut object_data);
            put_bytes_field(6, &object_data, &mut msg);
        }
        messages.push(Ok(Bytes::from(msg)));
    }
    let stream = futures_util::stream::iter(messages);
    Ok(tonic::Response::new(Box::pin(stream) as ResponseStream))
}

impl tonic::server::UnaryService<Bytes> for ReadServer {
    type Response = Bytes;
    type Future = BoxFuture<Result<tonic::Response<Bytes>, tonic::Status>>;
    fn call(&mut self, req: tonic::Request<Bytes>) -> Self::Future {
        let mode = self.0.clone();
        Box::pin(async move {
            let bytes = req.into_inner();
            if let ReadMode::Regional {
                code,
                fail_times,
                calls,
            } = mode
            {
                // GetObject on a regional bucket: "missing" is absent, every other key is a
                // 4-byte object, after `fail_times` failures with `code`.
                if calls.fetch_add(1, Ordering::SeqCst) < fail_times {
                    return Err(tonic::Status::new(code, "injected"));
                }
                if bytes.windows(7).any(|w| w == b"missing") {
                    return Err(tonic::Status::not_found("not published"));
                }
                let mut meta = Vec::new();
                put_varint_field(6, 4, &mut meta);
                put_varint_field(3, 7, &mut meta);
                return Ok(tonic::Response::new(Bytes::from(meta)));
            }
            let ReadMode::Metadata(state) = mode else {
                unreachable!()
            };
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
            if key == "denied" {
                DENIED_CALLS.fetch_add(1, Ordering::SeqCst);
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
                    put_bytes_field(36, &[], &mut meta);
                    Ok(tonic::Response::new(Bytes::from(meta)))
                }
                Some(Err(code)) => Err(tonic::Status::new(code, "injected metadata failure")),
                None => Err(tonic::Status::not_found("not published")),
            }
        })
    }
}

/// Existence checks for the key "denied" that reached the `Metadata` server.
pub(super) static DENIED_CALLS: AtomicUsize = AtomicUsize::new(0);
