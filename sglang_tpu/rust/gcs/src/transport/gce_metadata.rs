//! GCE metadata OAuth2 token and zone provider.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

// Bound each metadata request and the full credential refresh separately.
const METADATA_CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);
const METADATA_RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);
const TOKEN_FETCH_TIMEOUT: Duration = Duration::from_secs(15);

// Refresh before expiry while avoiding a tight loop for short-lived tokens.
const TOKEN_REFRESH_MARGIN_SECS: u64 = 60;
const MIN_TOKEN_TTL_SECS: u64 = 10;
const DEFAULT_TOKEN_TTL_SECS: u64 = 3600;
const GCLOUD_TOKEN_TTL: Duration = Duration::from_secs(1800);

#[derive(Default)]
struct MetadataCache {
    failures: AtomicU64,
    token: RwLock<Option<(String, Instant)>>,
    zone: tokio::sync::OnceCell<String>,
    /// Concurrent callers that miss the cache share a single refresh.
    refresh: tokio::sync::Mutex<()>,
}

#[derive(Clone)]
pub struct GceMetadataProvider {
    cache: Arc<MetadataCache>,
    metadata_addr: SocketAddr,
}

fn token_cache_ttl(expires_in: u64) -> Duration {
    let seconds = expires_in
        .saturating_sub(TOKEN_REFRESH_MARGIN_SECS)
        .max(MIN_TOKEN_TTL_SECS)
        .min(expires_in);
    Duration::from_secs(seconds)
}

impl Default for GceMetadataProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl GceMetadataProvider {
    pub fn new() -> Self {
        Self {
            cache: Arc::default(),
            // GCE metadata server: link-local address, port 80.
            metadata_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)), 80),
        }
    }

    /// Points the metadata client at a local listener.
    #[cfg(test)]
    pub fn with_metadata_addr(mut self, addr: SocketAddr) -> Self {
        self.metadata_addr = addr;
        self
    }

    fn cached_token(&self) -> Option<String> {
        let guard = self.cache.token.read().unwrap();
        guard
            .as_ref()
            .filter(|(_, exp)| Instant::now() < *exp)
            .map(|(tok, _)| tok.clone())
    }

    /// A provider that always returns `token`, so localhost tests need no credentials.
    #[cfg(test)]
    pub fn fixed(token: &str) -> Self {
        let provider = Self::new();
        let expiry = Instant::now() + Duration::from_secs(365 * 24 * 3600);
        *provider.cache.token.write().unwrap() = Some((token.to_string(), expiry));
        provider
    }

    /// The token deadline includes waiting for another refresh and the gcloud fallback.
    pub async fn get_token(&self) -> Result<String, String> {
        tokio::time::timeout(TOKEN_FETCH_TIMEOUT, self.get_or_refresh_token())
            .await
            .unwrap_or_else(|_| Err("Credential acquisition deadline exceeded".to_string()))
            .inspect_err(|_| {
                self.cache.failures.fetch_add(1, Ordering::Relaxed);
            })
    }

    pub(crate) fn token_failures(&self) -> u64 {
        self.cache.failures.load(Ordering::Relaxed)
    }

    async fn get_or_refresh_token(&self) -> Result<String, String> {
        if let Some(tok) = self.cached_token() {
            return Ok(tok);
        }
        let _refreshing = self.cache.refresh.lock().await;
        if let Some(tok) = self.cached_token() {
            return Ok(tok);
        }

        let (token, ttl) = match fetch_gce_metadata_token(self.metadata_addr).await {
            Ok((token, ttl_secs)) => (token, token_cache_ttl(ttl_secs)),
            Err(_) => (Self::gcloud_token().await?, GCLOUD_TOKEN_TTL),
        };
        let expiry = Instant::now()
            .checked_add(ttl)
            .ok_or("Invalid metadata token lifetime")?;
        *self.cache.token.write().unwrap() = Some((token.clone(), expiry));
        Ok(token)
    }

    async fn gcloud_token() -> Result<String, String> {
        // Fallback to gcloud auth print-access-token for non-GCE workstations. It reports no
        // lifetime, so use a fixed cache lifetime.
        let output = tokio::process::Command::new("gcloud")
            .args(["auth", "print-access-token"])
            // Stop the subprocess when the token deadline expires.
            .kill_on_drop(true)
            .output()
            .await
            .map_err(|e| format!("Failed to fetch GCE metadata token or run gcloud: {e}"))?;
        if !output.status.success() {
            return Err("gcloud auth print-access-token failed".to_string());
        }
        let tok = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if tok.is_empty() {
            return Err("Empty bearer token from gcloud".to_string());
        }
        Ok(tok)
    }

    /// Whether the VM has an external-facing IPv6 address, from the metadata server (the
    /// same source google-c2p uses); any failure counts as no IPv6, which only costs the
    /// IPv6 backend addresses.
    pub async fn vm_has_ipv6(&self) -> bool {
        fetch_gce_metadata_http(
            self.metadata_addr,
            "/computeMetadata/v1/instance/network-interfaces/0/ipv6s",
        )
        .await
        .is_ok_and(|body| !body.is_empty())
    }

    /// The VM's zone from the metadata server. A failure is returned, never guessed, and
    /// only a real answer is cached.
    pub async fn get_vm_zone(&self) -> Result<String, String> {
        self.cache
            .zone
            .get_or_try_init(|| fetch_gce_metadata_zone(self.metadata_addr))
            .await
            .cloned()
    }
}

async fn fetch_gce_metadata_http(addr: SocketAddr, path: &str) -> Result<String, String> {
    let mut stream = tokio::time::timeout(METADATA_CONNECT_TIMEOUT, TcpStream::connect(addr))
        .await
        .map_err(|_| "Timeout connecting to GCE metadata server".to_string())?
        .map_err(|e| format!("Failed connecting to GCE metadata server: {e}"))?;

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: metadata.google.internal\r\nMetadata-Flavor: Google\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| format!("Metadata write error: {e}"))?;

    let mut resp = Vec::with_capacity(2048);
    tokio::time::timeout(METADATA_RESPONSE_TIMEOUT, stream.read_to_end(&mut resp))
        .await
        .map_err(|_| "Metadata response deadline exceeded".to_string())?
        .map_err(|e| format!("Metadata read error: {e}"))?;
    let text = String::from_utf8_lossy(&resp);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| "Invalid HTTP response from metadata server".to_string())?;
    if !head.starts_with("HTTP/1.1 200") {
        return Err(format!(
            "Metadata server answered: {}",
            head.lines().next().unwrap_or("")
        ));
    }
    Ok(body.trim().to_string())
}

async fn fetch_gce_metadata_token(addr: SocketAddr) -> Result<(String, u64), String> {
    let body = fetch_gce_metadata_http(
        addr,
        "/computeMetadata/v1/instance/service-accounts/default/token",
    )
    .await?;
    let val: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("Invalid token JSON: {e}"))?;
    let tok = val
        .get("access_token")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing access_token in metadata response".to_string())?
        .trim()
        .to_string();
    if tok.is_empty() {
        return Err("Empty access token in metadata response".into());
    }
    let expires_in = val
        .get("expires_in")
        .and_then(|v| v.as_u64())
        .unwrap_or(DEFAULT_TOKEN_TTL_SECS);
    if expires_in == 0 {
        return Err("Expired access token in metadata response".into());
    }
    Ok((tok, expires_in))
}

async fn fetch_gce_metadata_zone(addr: SocketAddr) -> Result<String, String> {
    let body = fetch_gce_metadata_http(addr, "/computeMetadata/v1/instance/zone").await?;
    // Format: "projects/12345/zones/us-central1-c"
    let zone = body.rsplit('/').next().unwrap_or(&body).trim().to_string();
    if zone.is_empty() {
        Err("Empty zone".to_string())
    } else {
        Ok(zone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn cache_lifetime_never_exceeds_the_issued_lifetime() {
        assert_eq!(token_cache_ttl(3), Duration::from_secs(3));
        assert_eq!(token_cache_ttl(3600), Duration::from_secs(3540));
    }

    /// Answers every connection with `status_line` and `body`; counts the connections.
    async fn metadata_server(
        status_line: &'static str,
        body: &'static str,
    ) -> (SocketAddr, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepts = Arc::new(AtomicUsize::new(0));
        let count = accepts.clone();
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                count.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = stream.read(&mut buf).await;
                    // Slow enough that concurrent callers overlap the refresh.
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    let reply = format!("{status_line}\r\nConnection: close\r\n\r\n{body}");
                    let _ = stream.write_all(reply.as_bytes()).await;
                });
            }
        });
        (addr, accepts)
    }

    #[tokio::test]
    async fn an_error_status_from_the_metadata_server_is_not_an_answer() {
        // The body of a 404 used to be taken as the zone and cached for the process.
        let (addr, _) = metadata_server("HTTP/1.1 404 Not Found", "<html>Not Found</html>").await;
        assert!(fetch_gce_metadata_zone(addr).await.is_err());
        let provider = GceMetadataProvider::new().with_metadata_addr(addr);
        assert!(provider.get_vm_zone().await.is_err());
    }

    #[tokio::test]
    async fn the_zone_is_the_last_path_segment_and_is_cached() {
        let (addr, accepts) =
            metadata_server("HTTP/1.1 200 OK", "projects/1/zones/europe-west4-b").await;
        let provider = GceMetadataProvider::new().with_metadata_addr(addr);
        for _ in 0..2 {
            assert_eq!(provider.get_vm_zone().await.unwrap(), "europe-west4-b");
        }
        assert_eq!(accepts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn discovery_needs_a_zone_and_otherwise_the_client_stays_on_tls() {
        use crate::transport::directpath::discovery_source;
        let (ok, _) = metadata_server("HTTP/1.1 200 OK", "projects/1/zones/us-central1-b").await;
        let with_zone = GceMetadataProvider::new().with_metadata_addr(ok);
        assert!(discovery_source(&with_zone, "projects/_/buckets/b", true)
            .await
            .is_some());
        let (bad, _) = metadata_server("HTTP/1.1 404 Not Found", "x").await;
        let without_zone = GceMetadataProvider::new().with_metadata_addr(bad);
        assert!(
            discovery_source(&without_zone, "projects/_/buckets/b", true)
                .await
                .is_none()
        );
    }
}
