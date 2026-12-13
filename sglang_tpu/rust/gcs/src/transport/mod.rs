//! Connect to GCS over DirectPath with ALTS or over TLS. This module also
//! handles credentials and endpoint discovery.

use std::sync::Arc;
use std::time::Duration;

use tonic::metadata::AsciiMetadataValue;
use tonic::transport::{Channel, Endpoint};

mod alts;
mod channel_pool;
mod directpath;
mod gce_metadata;
mod tls;

use channel_pool::{ChannelBalancer, ChannelGuard};
use directpath::DirectPathPool;
use gce_metadata::GceMetadataProvider;

const MAX_CHANNELS_PER_POOL: usize = 16;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(60);
const STREAM_OPEN_TIMEOUT: Duration = Duration::from_secs(5);

// Size receive windows for the measured 2 MiB FULL and 5.75 MiB SWA pages.
const STREAM_WINDOW_BYTES: u32 = 8 * 1024 * 1024;
const CONNECTION_WINDOW_BYTES: u32 = 16 * 1024 * 1024;

// Storage and discovery use the same ping timing but different idle policies.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);

/// Both RouteLookup and ADS authenticate the stream when it opens.
pub(crate) fn authorize<T>(request: &mut tonic::Request<T>, token: &str) -> Result<(), String> {
    if !token.is_empty() {
        request.metadata_mut().insert(
            "authorization",
            format!("Bearer {token}").parse().map_err(|_| "bad token")?,
        );
    }
    Ok(())
}

/// A uniform value in [0, 1], so processes that start together do not stay in step.
pub(crate) fn random_fraction() -> f64 {
    use ring::rand::SecureRandom;
    // 16 random bits give a step of 1/65535, fine enough for jitter.
    let mut b = [0u8; 2];
    let _ = ring::rand::SystemRandom::new().fill(&mut b);
    u16::from_le_bytes(b) as f64 / 65535.0
}

/// Use fixed HTTP/2 receive windows for both TLS and DirectPath storage streams.
fn storage_endpoint(uri: &'static str) -> Endpoint {
    Endpoint::from_static(uri)
        .tcp_nodelay(true)
        .initial_stream_window_size(STREAM_WINDOW_BYTES)
        .initial_connection_window_size(CONNECTION_WINDOW_BYTES)
        // Ping active connections to detect a silent disconnect.
        // No idle pings: the server's ping policy for idle channels is unknown (GOAWAY risk).
        .http2_keep_alive_interval(KEEPALIVE_INTERVAL)
        .keep_alive_timeout(KEEPALIVE_TIMEOUT)
        .keep_alive_while_idle(false)
}

#[derive(Clone, Copy)]
pub(crate) enum Operation {
    Read,
    Write,
}

pub(crate) struct GcsTransport {
    tokens: GceMetadataProvider,
    tls: Vec<Channel>,
    balancer: ChannelBalancer,
    directpath: Arc<DirectPathPool>,
    // Dropping the last client cancels discovery, even if the runtime lives on.
    _refresh: tokio::task::JoinSet<()>,
}

impl GcsTransport {
    pub(crate) async fn connect(
        bucket: &str,
        appendable: bool,
        num_channels: usize,
    ) -> Result<Self, String> {
        let count = num_channels.clamp(1, MAX_CHANNELS_PER_POOL);
        let setup = async {
            let tokens = GceMetadataProvider::new();
            let (tls, token, (directpath, refresh)) = tokio::join!(
                tls::connect(count),
                tokens.get_token(),
                directpath::connect(&tokens, bucket, appendable, count)
            );
            let tls = tls?;
            eprintln!(
                "GCS client: appendable={appendable}, token={}, directpath channels={}, tls channels={}",
                if token.is_ok() { "ok" } else { "FAILED" },
                directpath.live(),
                tls.len()
            );
            Ok(Self {
                tokens,
                balancer: ChannelBalancer::new(tls.len()),
                tls,
                directpath,
                _refresh: refresh,
            })
        };
        tokio::time::timeout(STARTUP_TIMEOUT, setup)
            .await
            .map_err(|_| "GCS client startup deadline exceeded".to_string())?
    }

    pub(crate) async fn get_token(&self) -> Result<String, String> {
        self.tokens.get_token().await
    }

    pub(crate) fn control_channel(&self) -> Channel {
        self.tls[self.balancer.pick_round_robin()].clone()
    }

    pub(crate) fn data_channel(&self, op: Operation, prefer_tls: bool) -> DataChannel<'_> {
        if !prefer_tls {
            if let Some(channel) = self.directpath.pick(op) {
                return channel;
            }
        }
        let guard = self.balancer.pick();
        DataChannel {
            channel: self.tls[guard.index()].clone(),
            guard,
            pool: None,
            header: None,
        }
    }

    pub(crate) fn stats(&self) -> [(&'static str, u64); 6] {
        use std::sync::atomic::Ordering::Relaxed;
        let counters = &self.directpath.counters;
        [
            ("token_failures", self.tokens.token_failures()),
            ("control_channels", self.tls.len() as u64),
            ("directpath_channels", self.directpath.live() as u64),
            (
                "directpath_dials_failed",
                counters.dials_failed.load(Relaxed),
            ),
            (
                "directpath_discovery_errors",
                counters.discovery_errors.load(Relaxed),
            ),
            (
                "directpath_tls_fallback_picks",
                counters.tls_fallback_picks.load(Relaxed),
            ),
        ]
    }
}

/// A stream holds its load guard and the routing header selected with its backend.
pub(crate) struct DataChannel<'a> {
    channel: Channel,
    guard: ChannelGuard,
    pool: Option<&'a DirectPathPool>,
    header: Option<AsciiMetadataValue>,
}

impl DataChannel<'_> {
    pub(crate) fn is_directpath(&self) -> bool {
        self.pool.is_some()
    }

    pub(crate) async fn ready(&self) -> Result<tonic::client::Grpc<Channel>, String> {
        let mut grpc = tonic::client::Grpc::new(self.channel.clone());
        grpc.ready().await.map_err(|e| {
            self.mark_failed();
            format!("Channel not ready: {e}")
        })?;
        Ok(grpc)
    }

    pub(crate) fn apply_metadata<T>(&self, req: &mut tonic::Request<T>) {
        if let Some(header) = &self.header {
            req.metadata_mut()
                .insert("x-google-rls-data", header.clone());
        }
    }

    /// A slow open retries over TLS without retiring the channel.
    pub(crate) async fn open_read<T>(
        &self,
        open: impl std::future::Future<Output = T>,
    ) -> Option<T> {
        if self.pool.is_some() {
            tokio::time::timeout(STREAM_OPEN_TIMEOUT, open).await.ok()
        } else {
            Some(open.await)
        }
    }

    fn mark_failed(&self) {
        if let Some(pool) = self.pool {
            pool.mark_failed(self.guard.index(), self.guard.generation());
        }
    }

    pub(crate) fn report_failure(&self, status: &tonic::Status) {
        use std::error::Error;
        // tonic attaches the underlying error to local transport failures.
        // A plain Unknown from the server says nothing about channel health.
        if status.code() == tonic::Code::Unavailable
            || (status.code() == tonic::Code::Unknown && status.source().is_some())
        {
            self.mark_failed();
        }
    }
}

#[cfg(test)]
impl GcsTransport {
    pub(crate) fn fixed(tls: Vec<Channel>) -> Self {
        Self {
            tokens: GceMetadataProvider::fixed("local-test-token"),
            balancer: ChannelBalancer::new(tls.len()),
            tls,
            directpath: Arc::new(DirectPathPool::new(0)),
            _refresh: tokio::task::JoinSet::new(),
        }
    }
    pub(crate) fn set_directpath(&mut self, source: Option<&Self>) {
        self.directpath = Arc::new(DirectPathPool::fixed(source.unwrap_or(self).tls.clone()));
    }
    pub(crate) fn active_streams(&self) -> usize {
        self.balancer.active_streams()
    }
}
