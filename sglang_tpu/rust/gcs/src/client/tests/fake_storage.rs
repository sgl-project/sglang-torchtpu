//! Stateful storage fixture with failures injected at the RPC boundary.

use super::*;

#[derive(Default)]
pub(super) struct FakeStorage {
    pub(super) objects: RwLock<BTreeMap<String, ObjectMeta>>,
    /// Deletes still to refuse with ResourceExhausted, as a bucket over its write rate does.
    pub(super) throttled_deletes: AtomicUsize,
    pub(super) reads: AtomicUsize,
    pub(super) redirect_mode: AtomicUsize,
}

pub(super) fn proto_bytes(buf: &[u8], wanted: u32) -> Vec<u8> {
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

pub(super) fn proto_fixed32(buf: &[u8], wanted: u32) -> Option<u32> {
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

pub(super) fn optional_proto_int(buf: &[u8], wanted: u32) -> Option<u64> {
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
pub(super) fn fake_object_meta(name: &str, size: u64, generation: i64) -> ObjectMeta {
    ObjectMeta {
        name: name.into(),
        size,
        generation,
        create_time_us: 0,
        has_finalize_time: true,
    }
}
pub(super) fn encode_test_meta(meta: &ObjectMeta) -> Vec<u8> {
    let mut out = Vec::new();
    put_bytes_field(1, meta.name.as_bytes(), &mut out);
    put_varint_field(3, meta.generation as u64, &mut out);
    put_varint_field(6, meta.size, &mut out);
    if meta.has_finalize_time {
        put_bytes_field(36, &[], &mut out);
    }
    out
}
#[derive(Clone)]
pub(super) struct FakeStorageUnary(pub(super) Arc<FakeStorage>, pub(super) String);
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
                    // Return one object per page and use the next name as the token.
                    let start = String::from_utf8(proto_bytes(&req, 3)).unwrap();
                    let mut sent = false;
                    let delimited = !proto_bytes(&req, 4).is_empty();
                    let mut dirs = std::collections::BTreeSet::new();
                    for (_, meta) in state.objects.read().unwrap().range(start..) {
                        let Some(rest) = meta.name.strip_prefix(&prefix) else {
                            continue;
                        };
                        match rest.split_once('/') {
                            Some((dir, _)) if delimited => {
                                dirs.insert(format!("{prefix}{dir}/"));
                            }
                            _ if sent => {
                                put_bytes_field(3, meta.name.as_bytes(), &mut out);
                                break;
                            }
                            _ => {
                                put_bytes_field(1, &encode_test_meta(meta), &mut out);
                                sent = true;
                            }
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
                    assert_eq!(optional_proto_int(&req, 4), None);
                    let throttled = &state.throttled_deletes;
                    if throttled
                        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                        .is_ok()
                    {
                        return Err(tonic::Status::resource_exhausted("write rate"));
                    }
                    if state.objects.write().unwrap().remove(&key).is_none() {
                        return Err(tonic::Status::not_found("object absent"));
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
pub(super) async fn fake_storage_read(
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
        if mode == 1 {
            // Only the retry of the redirected request carries its token.
            let token = proto_bytes(&spec, 14);
            if attempt == 1 {
                assert_eq!(token, b"route");
            } else {
                assert!(token.is_empty());
            }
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
