// Multi-channel GCS v2 (`google.storage.v2.Storage`) client for the HiCache L3 KV
// backend: DirectPath ALTS + TLS channel pool, pointer page I/O.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use dashmap::DashMap;
use futures_util::StreamExt;
use http::uri::PathAndQuery;
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::{Channel, Endpoint};

use crate::transport::{
    build_alts_channel, build_tls_channel, discover_directpath_fastpushers, TokenProvider,
};
use crate::wire::{
    canonical_bucket_name, decode_bidi_read_response_zero_copy, decode_bidi_write_response,
    decode_grpc_status_redirect, decode_list_objects_response, decode_object_meta,
    encode_bidi_read_request, encode_bidi_write_request, encode_delete_object_request,
    encode_get_object_request, encode_list_objects_request, FirstWriteSpec, ListObjectsPage,
    ObjectMeta, RawBytesCodec, ReadRangeSpec, MAX_WRITE_CHUNK_BYTES,
};

mod config;
mod dest;
mod meta;
mod objects;
mod read;
mod sched;
#[cfg(test)]
mod tests;
mod write;

use config::ClientConfig;
use meta::{CachedObjEntry, MAX_META_CACHE_ENTRIES};

// Integer checks cannot establish allocation ownership; callers must keep valid host
// buffers alive and prevent concurrent access for the duration of pointer I/O.
fn validate_ptr_range(ptr: usize, size: usize) -> Result<(), String> {
    if size > 0 && (ptr == 0 || size > isize::MAX as usize || ptr.checked_add(size).is_none()) {
        return Err("Invalid pointer range".to_string());
    }
    Ok(())
}

#[inline]
pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

const BIDI_READ_OBJECT_PATH: &str = "/google.storage.v2.Storage/BidiReadObject";
const BIDI_WRITE_OBJECT_PATH: &str = "/google.storage.v2.Storage/BidiWriteObject";
const GET_OBJECT_PATH: &str = "/google.storage.v2.Storage/GetObject";
const DELETE_OBJECT_PATH: &str = "/google.storage.v2.Storage/DeleteObject";
const LIST_OBJECTS_PATH: &str = "/google.storage.v2.Storage/ListObjects";

#[derive(Default)]
pub struct ClientTelemetry {
    pub directpath_channels: AtomicU64,
    pub control_channels: AtomicU64,
    /// Tail reads duplicated on a second channel, and how many of those duplicates won.
    pub hedges_fired: AtomicU64,
    pub hedges_won: AtomicU64,
}

pub struct GcsClientInner {
    pub bucket: String,
    pub bucket_canonical: String,
    pub token_provider: TokenProvider,
    pub bidi_channels: Vec<Channel>,
    pub ctrl_channels: Vec<Channel>,
    pub using_directpath: bool,
    pub next_bidi_idx: AtomicUsize,
    pub next_ctrl_idx: AtomicUsize,
    bidi_load: sched::ChannelLoad,
    ctrl_load: sched::ChannelLoad,
    pub routing_token: RwLock<Option<String>>,
    pub use_appendable: AtomicBool,
    pub operation_timeout: Duration,
    page_batch_timeout: Duration,
    probe_batch_timeout: Duration,
    page_read_concurrency: usize,
    /// In-flight read budget shared by every concurrent read call of this client.
    read_budget: Arc<Semaphore>,
    tail_hedge: bool,
    pub meta_cache: DashMap<String, CachedObjEntry>,
    pub meta_cache_ttl_ms: u64,
    meta_cache_epoch_ms: Mutex<u64>,
    pub telemetry: ClientTelemetry,
}

/// The connected channel pools of a client: DirectPath (or TLS) for object streams and TLS
/// for unary control calls.
struct ChannelPools {
    bidi: Vec<Channel>,
    ctrl: Vec<Channel>,
    using_directpath: bool,
}

impl GcsClientInner {
    /// The one place a client's state is assembled; production and tests both call it.
    fn new(
        bucket: String,
        config: &ClientConfig,
        pools: ChannelPools,
        token_provider: TokenProvider,
    ) -> Self {
        let telemetry = ClientTelemetry::default();
        if pools.using_directpath {
            telemetry
                .directpath_channels
                .store(pools.bidi.len() as u64, Ordering::Relaxed);
        }
        telemetry
            .control_channels
            .store(pools.ctrl.len() as u64, Ordering::Relaxed);
        Self {
            bidi_load: sched::new_channel_load(pools.bidi.len()),
            ctrl_load: sched::new_channel_load(pools.ctrl.len()),
            bucket_canonical: canonical_bucket_name(&bucket),
            bucket,
            token_provider,
            bidi_channels: pools.bidi,
            ctrl_channels: pools.ctrl,
            using_directpath: pools.using_directpath,
            next_bidi_idx: AtomicUsize::new(0),
            next_ctrl_idx: AtomicUsize::new(0),
            routing_token: RwLock::new(None),
            use_appendable: AtomicBool::new(true),
            operation_timeout: config.operation_timeout,
            page_batch_timeout: config.page_batch_timeout,
            probe_batch_timeout: config.probe_batch_timeout,
            page_read_concurrency: config.page_read_concurrency,
            read_budget: Arc::new(Semaphore::new(config.page_read_concurrency)),
            tail_hedge: config.tail_hedge,
            meta_cache: DashMap::with_capacity(MAX_META_CACHE_ENTRIES),
            meta_cache_ttl_ms: config.meta_cache_ttl_ms,
            meta_cache_epoch_ms: Mutex::new(now_epoch_ms()),
            telemetry,
        }
    }
}

#[derive(Clone)]
pub struct GcsClient {
    pub inner: Arc<GcsClientInner>,
    pub runtime: Arc<tokio::runtime::Runtime>,
}

impl GcsClient {
    pub fn new(bucket: &str, num_channels: usize) -> Result<Self, String> {
        let clean_bucket = bucket
            .trim()
            .strip_prefix("gs://")
            .unwrap_or(bucket.trim())
            .trim_end_matches('/')
            .to_string();
        if clean_bucket.is_empty() {
            return Err("Bucket name cannot be empty".to_string());
        }
        let config = ClientConfig::default();

        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(config.tokio_threads)
                .enable_all()
                .thread_name("sglang-gcs-client")
                .build()
                .map_err(|e| format!("Failed to build Tokio runtime: {e}"))?,
        );

        let num_chans = num_channels.clamp(1, 128);
        let token_provider = TokenProvider::new();

        let channel_setup = async {
            let mut dp_chans = Vec::new();

            // DirectPath is tried only when a credential is available.
            if token_provider.get_token().await.is_ok() {
                let fp_addrs = discover_directpath_fastpushers().await;
                if !fp_addrs.is_empty() {
                    if let Ok(Ok(hs_chan)) = tokio::time::timeout(
                        Duration::from_millis(1500),
                        Endpoint::from_static("http://169.254.169.254:8080")
                            .connect_timeout(Duration::from_millis(1200))
                            .tcp_nodelay(true)
                            .connect(),
                    )
                    .await
                    {
                        let mut join_set = tokio::task::JoinSet::new();
                        for idx in 0..num_chans {
                            let addr = fp_addrs[idx % fp_addrs.len()];
                            let hs = hs_chan.clone();
                            join_set.spawn(async move { build_alts_channel(addr, hs).await });
                        }
                        while let Some(res) = join_set.join_next().await {
                            if let Ok(Ok(ch)) = res {
                                dp_chans.push(ch);
                            }
                        }
                    }
                }
            }

            let ctrl_count = if dp_chans.is_empty() {
                num_chans
            } else {
                (num_chans / 2).clamp(8, 32)
            };
            let mut tls_chans = Vec::with_capacity(ctrl_count);
            let mut tls_set = tokio::task::JoinSet::new();
            for _ in 0..ctrl_count {
                tls_set.spawn(async move { build_tls_channel().await });
            }
            while let Some(res) = tls_set.join_next().await {
                if let Ok(Ok(ch)) = res {
                    tls_chans.push(ch);
                }
            }

            if tls_chans.is_empty() && dp_chans.is_empty() {
                return Err("Failed to establish any DirectPath or TLS channels to GCS".to_string());
            }

            let is_dp = !dp_chans.is_empty();
            let bidi = if is_dp { dp_chans } else { tls_chans.clone() };
            let ctrl = if !tls_chans.is_empty() {
                tls_chans
            } else {
                bidi.clone()
            };
            Ok::<_, String>((bidi, ctrl, is_dp))
        };
        // Startup has no caller pointers; bound discovery, channel setup and credentials.
        let (bidi_channels, ctrl_channels, using_directpath) = runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(60), channel_setup)
                .await
                .map_err(|_| "GCS client startup deadline exceeded".to_string())?
        })?;

        let inner = Arc::new(GcsClientInner::new(
            clean_bucket,
            &config,
            ChannelPools {
                bidi: bidi_channels,
                ctrl: ctrl_channels,
                using_directpath,
            },
            token_provider,
        ));

        Ok(Self { inner, runtime })
    }

    #[inline]
    pub fn normalize_key(key: &str) -> &str {
        key.trim().trim_start_matches('/')
    }

    /// Starts a read or write stream on the least-active channel of the DirectPath or the TLS
    /// pool; round robin stacks streams on one channel by chance and a stacked open stalls.
    /// Returns the channel, whether it is DirectPath, and a guard that counts the stream as
    /// active until dropped. Unary control calls (`pick_ctrl_channel`) are not counted.
    fn pick_channel(&self, prefer_tls: bool) -> (Channel, bool, sched::ChannelGuard) {
        let inner = &self.inner;
        let use_directpath = !prefer_tls && inner.using_directpath;
        // Each pool has its own rotor; it only spreads ties.
        let (channels, load, rotor) = if use_directpath {
            (
                &inner.bidi_channels,
                &inner.bidi_load,
                inner.next_bidi_idx.fetch_add(1, Ordering::Relaxed),
            )
        } else {
            (
                &inner.ctrl_channels,
                &inner.ctrl_load,
                inner.next_ctrl_idx.fetch_add(1, Ordering::Relaxed),
            )
        };
        let guard = sched::pick_least_active(load, rotor);
        (channels[guard.index()].clone(), use_directpath, guard)
    }

    #[inline]
    fn pick_ctrl_channel(&self) -> Channel {
        self.inner.pick_ctrl_channel()
    }

    fn attach_headers<T>(
        &self,
        req: &mut tonic::Request<T>,
        token: &str,
        appendable: bool,
        routing_token: Option<&str>,
    ) {
        self.inner
            .attach_headers(req, token, appendable, routing_token)
    }

    fn extract_redirect_from_status(
        &self,
        status: &tonic::Status,
    ) -> Option<crate::wire::DecodedRedirectError> {
        if !status.details().is_empty() {
            if let Some(redir) = decode_grpc_status_redirect(status.details()) {
                if let Some(ref rt) = redir.routing_token {
                    *self.inner.routing_token.write().unwrap() = Some(rt.clone());
                }
                return Some(redir);
            }
        }
        None
    }

    pub fn stats(&self) -> BTreeMap<String, u64> {
        let t = &self.inner.telemetry;
        let mut m = BTreeMap::new();
        m.insert(
            "page_read_concurrency".to_string(),
            self.inner.page_read_concurrency as u64,
        );
        m.insert(
            "directpath_channels".to_string(),
            t.directpath_channels.load(Ordering::Relaxed),
        );
        m.insert(
            "control_channels".to_string(),
            t.control_channels.load(Ordering::Relaxed),
        );
        m.insert(
            "hedges_fired".to_string(),
            t.hedges_fired.load(Ordering::Relaxed),
        );
        m.insert(
            "hedges_won".to_string(),
            t.hedges_won.load(Ordering::Relaxed),
        );
        m.insert(
            "using_directpath".to_string(),
            if self.inner.using_directpath { 1 } else { 0 },
        );
        m
    }
}

impl GcsClientInner {
    fn pick_ctrl_channel(&self) -> Channel {
        let idx = self.next_ctrl_idx.fetch_add(1, Ordering::Relaxed);
        self.ctrl_channels[idx % self.ctrl_channels.len()].clone()
    }

    fn build_request_params_header(&self, appendable: bool, routing_token: Option<&str>) -> String {
        let mut s = format!("bucket={}", self.bucket_canonical);
        if appendable {
            s.push_str("&appendable=true");
        }
        if let Some(rt) = routing_token.filter(|t| !t.is_empty()) {
            s.push_str("&routing_token=");
            s.push_str(rt);
        }
        s
    }

    fn attach_headers<T>(
        &self,
        req: &mut tonic::Request<T>,
        token: &str,
        appendable: bool,
        routing_token: Option<&str>,
    ) {
        if !token.is_empty() {
            if let Ok(val) = format!("Bearer {token}").parse() {
                req.metadata_mut().insert("authorization", val);
            }
        }
        let params = self.build_request_params_header(appendable, routing_token);
        if let Ok(val) = params.parse() {
            req.metadata_mut().insert("x-goog-request-params", val);
        }
    }
}
