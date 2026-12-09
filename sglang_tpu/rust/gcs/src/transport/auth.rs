//! GCE metadata OAuth2 token and zone provider.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

// ============================================================================
// GCE Metadata OAuth2 Token & Zone Provider
// ============================================================================

#[derive(Clone)]
pub struct TokenProvider {
    cached: Arc<RwLock<Option<(String, Instant)>>>,
    vm_zone: Arc<RwLock<Option<String>>>,
}

impl Default for TokenProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl TokenProvider {
    pub fn new() -> Self {
        Self {
            cached: Arc::new(RwLock::new(None)),
            vm_zone: Arc::new(RwLock::new(None)),
        }
    }

    /// A provider that always returns `token`, so localhost tests need no credentials.
    #[cfg(test)]
    pub fn fixed(token: &str) -> Self {
        let provider = Self::new();
        let expiry = Instant::now() + Duration::from_secs(365 * 24 * 3600);
        *provider.cached.write().unwrap() = Some((token.to_string(), expiry));
        provider
    }

    pub async fn get_token(&self) -> Result<String, String> {
        tokio::time::timeout(Duration::from_secs(15), self.get_token_impl())
            .await
            .map_err(|_| "Credential acquisition deadline exceeded".to_string())?
    }

    async fn get_token_impl(&self) -> Result<String, String> {
        {
            let guard = self.cached.read().unwrap();
            if let Some((ref tok, exp)) = *guard {
                if Instant::now() < exp {
                    return Ok(tok.clone());
                }
            }
        }

        if let Ok((tok, ttl_secs)) = fetch_gce_metadata_token().await {
            let safe_ttl = ttl_secs.saturating_sub(60).max(10);
            let exp = Instant::now() + Duration::from_secs(safe_ttl);
            let mut guard = self.cached.write().unwrap();
            *guard = Some((tok.clone(), exp));
            return Ok(tok);
        }

        // Fallback to gcloud auth print-access-token for non-GCE workstations
        let output = tokio::process::Command::new("gcloud")
            .args(["auth", "print-access-token"])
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
        let mut guard = self.cached.write().unwrap();
        *guard = Some((tok.clone(), Instant::now() + Duration::from_secs(1800)));
        Ok(tok)
    }

    pub async fn get_vm_zone(&self) -> String {
        {
            let guard = self.vm_zone.read().unwrap();
            if let Some(ref z) = *guard {
                return z.clone();
            }
        }
        let zone = fetch_gce_metadata_zone()
            .await
            .unwrap_or_else(|_| "us-central1-c".to_string());
        let mut guard = self.vm_zone.write().unwrap();
        *guard = Some(zone.clone());
        zone
    }
}

async fn fetch_gce_metadata_http(path: &str) -> Result<String, String> {
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)), 80);
    let mut stream = tokio::time::timeout(Duration::from_millis(1500), TcpStream::connect(addr))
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
    tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut resp))
        .await
        .map_err(|_| "Metadata response deadline exceeded".to_string())?
        .map_err(|e| format!("Metadata read error: {e}"))?;
    let text = String::from_utf8_lossy(&resp);
    let (_, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| "Invalid HTTP response from metadata server".to_string())?;
    Ok(body.trim().to_string())
}

async fn fetch_gce_metadata_token() -> Result<(String, u64), String> {
    let body =
        fetch_gce_metadata_http("/computeMetadata/v1/instance/service-accounts/default/token")
            .await?;
    let val: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("Invalid token JSON: {e}"))?;
    let tok = val
        .get("access_token")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing access_token in metadata response".to_string())?
        .trim()
        .to_string();
    let expires_in = val
        .get("expires_in")
        .and_then(|v| v.as_u64())
        .unwrap_or(3600);
    Ok((tok, expires_in))
}

async fn fetch_gce_metadata_zone() -> Result<String, String> {
    let body = fetch_gce_metadata_http("/computeMetadata/v1/instance/zone").await?;
    // Format: "projects/12345/zones/us-central1-c"
    let zone = body.rsplit('/').next().unwrap_or(&body).trim().to_string();
    if zone.is_empty() {
        Err("Empty zone".to_string())
    } else {
        Ok(zone)
    }
}
