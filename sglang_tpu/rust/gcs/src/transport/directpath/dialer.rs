//! Open DirectPath channels and limit how quickly each pool starts or replaces them.

use std::io;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use tonic::transport::{Channel, Endpoint, Uri};
use tower::service_fn;

use crate::transport::{alts::connect_alts_stream, storage_endpoint};

/// Paces ALTS handshakes against the local handshaker.
pub(super) struct Dialer {
    handshaker: Channel,
    gate: tokio::sync::Semaphore,
    next_start: tokio::sync::Mutex<Instant>,
}

impl Dialer {
    // Use the absolute GCE metadata hostname for the local ALTS service.
    const HANDSHAKER_URI: &'static str = "http://metadata.google.internal.:8080";
    const CONNECT_TIMEOUT: Duration = Duration::from_millis(1200);
    const MAX_CONCURRENT_DIALS: usize = 4;
    const DIAL_INTERVAL: Duration = Duration::from_millis(25);

    pub(super) fn new() -> Self {
        Self {
            // Connect on demand so TLS can start even if the handshaker is unavailable.
            handshaker: Endpoint::from_static(Self::HANDSHAKER_URI)
                .connect_timeout(Self::CONNECT_TIMEOUT)
                .tcp_nodelay(true)
                .connect_lazy(),
            gate: tokio::sync::Semaphore::new(Self::MAX_CONCURRENT_DIALS),
            next_start: tokio::sync::Mutex::new(Instant::now()),
        }
    }

    pub(super) async fn dial(&self, addr: SocketAddr) -> Result<Channel, String> {
        let _permit = self.gate.acquire().await.map_err(|e| e.to_string())?;
        let start_at = {
            let mut next = self.next_start.lock().await;
            let at = (*next).max(Instant::now());
            *next = at + Self::DIAL_INTERVAL;
            at
        };
        tokio::time::sleep_until(start_at.into()).await;
        // The handshake itself is bounded (`connect_alts_stream`).
        build_alts_channel(addr, self.handshaker.clone()).await
    }
}

/// Builds a `tonic::transport::Channel` backed by DirectPath ALTS to `peer_addr`.
async fn build_alts_channel(
    peer_addr: SocketAddr,
    handshaker_channel: Channel,
) -> Result<Channel, String> {
    let endpoint = storage_endpoint("http://storage.googleapis.com");

    endpoint
        .connect_with_connector(service_fn(move |_: Uri| {
            let handshaker = handshaker_channel.clone();
            async move {
                let stream = connect_alts_stream(peer_addr, handshaker).await?;
                Ok::<_, io::Error>(hyper_util::rt::TokioIo::new(stream))
            }
        }))
        .await
        .map_err(|e| format!("ALTS channel connect to {peer_addr} failed: {e}"))
}
