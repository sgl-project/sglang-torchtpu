//! Channels to GCS: DirectPath over ALTS and TLS, plus the credentials and
//! endpoint discovery they need.

use std::io;
use std::net::SocketAddr;
use std::time::Duration;

use tonic::transport::{Channel, ClientTlsConfig, Endpoint, Uri};
use tower::service_fn;

mod alts;
mod auth;
mod discovery;

use alts::connect_alts_stream;
pub(crate) use auth::TokenProvider;
pub(crate) use discovery::discover_directpath_fastpushers;

/// Fixed HTTP/2 receive windows: a full or SWA page fits one stream, and eight 2 MiB pages
/// share a connection. Measured against the adaptive window, which starts at 65,535 bytes.
fn configure_storage_endpoint(endpoint: Endpoint) -> Endpoint {
    endpoint
        .tcp_nodelay(true)
        .initial_stream_window_size(8 * 1024 * 1024)
        .initial_connection_window_size(16 * 1024 * 1024)
}

fn storage_endpoint(uri: &'static str) -> Endpoint {
    configure_storage_endpoint(Endpoint::from_static(uri))
}

/// Builds a `tonic::transport::Channel` backed by DirectPath ALTS to `peer_addr`.
pub async fn build_alts_channel(
    peer_addr: SocketAddr,
    handshaker_channel: Channel,
) -> Result<Channel, String> {
    let endpoint = storage_endpoint("http://storage.googleapis.com");

    let hs = handshaker_channel.clone();
    let chan = endpoint
        .connect_with_connector(service_fn(move |_: Uri| {
            let hs_clone = hs.clone();
            async move {
                let stream = connect_alts_stream(peer_addr, hs_clone).await?;
                Ok::<_, io::Error>(hyper_util::rt::TokioIo::new(stream))
            }
        }))
        .await
        .map_err(|e| format!("ALTS channel connect to {peer_addr} failed: {e}"))?;
    Ok(chan)
}

/// Builds a standard TLS 1.3 `tonic::transport::Channel` to `https://storage.googleapis.com:443`.
pub async fn build_tls_channel() -> Result<Channel, String> {
    let tls = ClientTlsConfig::new().with_native_roots();
    let endpoint = storage_endpoint("https://storage.googleapis.com:443")
        .tls_config(tls)
        .map_err(|e| format!("TLS config error: {e}"))?
        .connect_timeout(Duration::from_secs(5));

    endpoint
        .connect()
        .await
        .map_err(|e| format!("TLS channel connect failed: {e}"))
}
