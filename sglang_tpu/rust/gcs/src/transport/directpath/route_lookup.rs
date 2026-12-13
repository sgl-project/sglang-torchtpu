//! Look up the xDS cluster that serves a bucket. Rapid buckets use a zonal
//! FastPusher cluster.
//!
//! The listener's RLS key builders turn `(method, x-goog-request-params)`
//! into a lookup key. The Route Lookup Service returns the cluster and an
//! opaque `x-google-rls-data` value that data RPCs to that cluster must carry.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use prost::Message;
use tonic::codec::ProstCodec;
use tonic::transport::{Channel, Endpoint};

use super::xds::{GrpcKeyBuilder, RlsConfig};
use crate::transport::gce_metadata::GceMetadataProvider;

// RPC path of grpc.lookup.v1.RouteLookupService (grpc/lookup/v1/rls.proto).
const ROUTE_LOOKUP_PATH: &str = "/grpc.lookup.v1.RouteLookupService/RouteLookup";

// `RouteLookupRequest.Reason` value (rls.proto): REASON_MISS = 1.
const REASON_MISS: i32 = 1;
// Deadline of one RouteLookup call, 5 s, the same as one discovery step.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, PartialEq, Message)]
pub struct RouteLookupRequest {
    #[prost(string, tag = "3")]
    pub target_type: String,
    #[prost(map = "string, string", tag = "4")]
    pub key_map: HashMap<String, String>,
    #[prost(int32, tag = "5")]
    pub reason: i32,
}

#[derive(Clone, PartialEq, Message)]
pub struct RouteLookupResponse {
    #[prost(string, tag = "2")]
    pub header_data: String,
    #[prost(string, repeated, tag = "3")]
    pub targets: Vec<String>,
}

pub struct RouteLookupClient {
    config: Arc<RlsConfig>,
    channel: Channel,
    tokens: GceMetadataProvider,
    cache: tokio::sync::Mutex<HashMap<String, (Instant, RouteLookupResponse)>>,
}

/// Builds the request key map from the first key builder that names `service`.
pub fn build_key_map(
    builders: &[GrpcKeyBuilder],
    host: &str,
    service: &str,
    method: &str,
    request_params: &str,
) -> Option<HashMap<String, String>> {
    let kb = builders.iter().find(|kb| {
        kb.names
            .iter()
            .any(|n| n.service == service && (n.method.is_empty() || n.method == method))
    })?;
    let mut keys = kb.constant_keys.clone();
    for h in &kb.headers {
        if h.names
            .iter()
            .any(|n| n.eq_ignore_ascii_case("x-goog-request-params"))
        {
            keys.insert(h.key.clone(), request_params.to_string());
        }
    }
    if let Some(x) = &kb.extra_keys {
        for (key, value) in [(&x.host, host), (&x.service, service), (&x.method, method)] {
            if !key.is_empty() {
                keys.insert(key.clone(), value.to_string());
            }
        }
    }
    Some(keys)
}

impl RouteLookupClient {
    /// `rls_uri` overrides the config's `lookup_service` (localhost fakes).
    pub async fn connect(
        config: Arc<RlsConfig>,
        rls_uri: Option<&str>,
        tokens: GceMetadataProvider,
    ) -> Result<Self, String> {
        let channel = match rls_uri {
            Some(uri) => Endpoint::from_shared(uri.to_string())
                .map_err(|e| e.to_string())?
                .connect()
                .await
                .map_err(|e| format!("RLS connect: {e}"))?,
            None => {
                // `dns:///storage.googleapis.com` is the TLS frontend the data RPCs fall back to.
                if !config.lookup_service.ends_with("storage.googleapis.com") {
                    return Err(format!(
                        "unsupported RLS lookup service {}",
                        config.lookup_service
                    ));
                }
                crate::transport::tls::build_channel().await?
            }
        };
        Ok(Self {
            config,
            channel,
            tokens,
            cache: Default::default(),
        })
    }

    pub fn default_target(&self) -> &str {
        &self.config.default_target
    }

    pub fn config(&self) -> &Arc<RlsConfig> {
        &self.config
    }

    /// Looks up the bucket for the selected storage RPC. An answer is
    /// reused for the config's `max_age`. When a lookup fails, the caller keeps the channels it
    /// has.
    pub async fn lookup(
        &self,
        rpc_path: &str,
        request_params: &str,
    ) -> Result<RouteLookupResponse, String> {
        let (service, method) = rpc_path
            .trim_start_matches('/')
            .split_once('/')
            .ok_or("invalid storage RPC path")?;
        let cache_key = format!("{rpc_path}|{request_params}");
        // Held across the call: concurrent callers for one key share a single lookup.
        let mut cache = self.cache.lock().await;
        if let Some((at, result)) = cache.get(&cache_key) {
            if at.elapsed() < self.config.max_age {
                return Ok(result.clone());
            }
        }
        let key_map = build_key_map(
            &self.config.keybuilders,
            "storage.googleapis.com",
            service,
            method,
            request_params,
        )
        .ok_or("no RLS key builder for the storage service")?;
        let result = self
            .call(RouteLookupRequest {
                target_type: "grpc".into(),
                key_map,
                reason: REASON_MISS,
            })
            .await?;
        cache.insert(cache_key, (Instant::now(), result.clone()));
        Ok(result)
    }

    async fn call(&self, req: RouteLookupRequest) -> Result<RouteLookupResponse, String> {
        let token = self.tokens.get_token().await?;
        let mut grpc = tonic::client::Grpc::new(self.channel.clone());
        grpc.ready()
            .await
            .map_err(|e| format!("RLS channel: {e}"))?;
        let mut request = tonic::Request::new(req);
        request.set_timeout(LOOKUP_TIMEOUT);
        crate::transport::authorize(&mut request, &token)?;
        let resp: RouteLookupResponse = grpc
            .unary(
                request,
                ROUTE_LOOKUP_PATH.parse().unwrap(),
                ProstCodec::<RouteLookupRequest, RouteLookupResponse>::default(),
            )
            .await
            .map_err(|s| format!("RouteLookup failed: {s}"))?
            .into_inner();
        if resp.targets.is_empty() {
            return Err("RouteLookup returned no targets".into());
        }
        Ok(resp)
    }
}
