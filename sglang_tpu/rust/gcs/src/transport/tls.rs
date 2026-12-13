//! TLS connections for unary calls and data streams without a DirectPath route.
use super::storage_endpoint;
use std::time::Duration;
use tonic::transport::{Channel, ClientTlsConfig};

const TLS_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Control calls always need TLS, even when all data streams use DirectPath.
pub(super) async fn connect(count: usize) -> Result<Vec<Channel>, String> {
    let mut dials = tokio::task::JoinSet::new();
    for _ in 0..count {
        dials.spawn(build_channel());
    }
    let mut channels = Vec::with_capacity(count);
    while let Some(result) = dials.join_next().await {
        if let Ok(Ok(channel)) = result {
            channels.push(channel);
        }
    }
    if channels.is_empty() {
        return Err("Failed to establish any TLS channels to GCS".to_string());
    }
    Ok(channels)
}

/// Builds a standard TLS `tonic::transport::Channel` to `https://storage.googleapis.com:443`.
pub(super) async fn build_channel() -> Result<Channel, String> {
    let tls = ClientTlsConfig::new().with_native_roots();
    let endpoint = storage_endpoint("https://storage.googleapis.com:443")
        .tls_config(tls)
        .map_err(|e| format!("TLS config error: {e}"))?
        .connect_timeout(TLS_CONNECT_TIMEOUT);

    endpoint
        .connect()
        .await
        .map_err(|e| format!("TLS channel connect failed: {e}"))
}
