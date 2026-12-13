//! Find DirectPath FastPusher endpoints through google-c2p using Traffic
//! Director xDS and GCS RouteLookup.

use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tonic::metadata::AsciiMetadataValue;

use super::route_lookup::RouteLookupClient;
use super::xds::{AdsClient, DiscoveryEnv, RlsConfig};
use crate::messages::{read_rpc_path, BIDI_WRITE_OBJECT_PATH};
use crate::transport::gce_metadata::GceMetadataProvider;

/// Each wait on the control plane (RLS config, cluster endpoints) within one discovery round.
/// Long enough for a cold TLS and ADS handshake, short enough that a blocked control plane
/// does not hold up the TLS fallback.
const DISCOVERY_STEP_TIMEOUT: Duration = Duration::from_secs(5);
const ZONE_LOOKUP_RETRIES: usize = 2;
const ZONE_RETRY_DELAY: Duration = Duration::from_millis(300);

/// Only send the lookup header to a backend from the same answer.
#[derive(Debug, Default)]
pub(super) struct Route {
    pub endpoints: HashSet<SocketAddr>,
    pub header: Option<AsciiMetadataValue>,
}

#[derive(Debug, Default)]
pub(super) struct Routes {
    pub read: Route,
    pub write: Route,
}

impl Routes {
    pub fn contains(&self, addr: &SocketAddr) -> bool {
        self.read.endpoints.contains(addr) || self.write.endpoints.contains(addr)
    }

    /// Spread dials across both operations. A shared backend can serve either.
    pub fn dial_targets(&self, slot: usize) -> &HashSet<SocketAddr> {
        if self.write.endpoints.is_empty() || (slot & 1 == 0 && !self.read.endpoints.is_empty()) {
            &self.read.endpoints
        } else {
            &self.write.endpoints
        }
    }
}

/// google-c2p discovery: Traffic Director xDS for the RLS config, RouteLookup for the
/// bucket's cluster, CDS/EDS for that cluster's endpoints.
pub struct XdsSource {
    ads: Arc<AdsClient>,
    tokens: GceMetadataProvider,
    rls_uri: Option<String>,
    bucket_params: String,
    /// Selects the read method and the write request parameters.
    appendable: bool,
    /// Rebuilt when a later LDS push changes the RLS config.
    rls: tokio::sync::Mutex<Option<Arc<RouteLookupClient>>>,
}

impl XdsSource {
    pub fn new(
        env: DiscoveryEnv,
        tokens: GceMetadataProvider,
        bucket_canonical: &str,
        appendable: bool,
    ) -> Self {
        let rls_uri = env.rls_uri.clone();
        Self {
            ads: AdsClient::start(env, tokens.clone()),
            tokens,
            rls_uri,
            bucket_params: format!("bucket={bucket_canonical}"),
            appendable,
            rls: Default::default(),
        }
    }

    /// Reuse the connection until a listener update changes the routing config.
    async fn route_lookup_client(
        &self,
        config: Arc<RlsConfig>,
    ) -> Result<Arc<RouteLookupClient>, String> {
        let mut slot = self.rls.lock().await;
        if let Some(client) = slot.as_ref().filter(|client| client.config() == &config) {
            return Ok(client.clone());
        }
        let client = Arc::new(
            RouteLookupClient::connect(config, self.rls_uri.as_deref(), self.tokens.clone())
                .await?,
        );
        *slot = Some(client.clone());
        Ok(client)
    }

    async fn lookup_route(
        &self,
        rls: &RouteLookupClient,
        rpc_path: &str,
        params: &str,
    ) -> Result<Route, String> {
        let response = rls.lookup(rpc_path, params).await?;
        let target = &response.targets[0];
        if target == rls.default_target() {
            // The default target is the TLS frontend, even if the other RPC uses ALTS.
            return Ok(Route::default());
        }
        let mut watcher = self.ads.watch_cluster(target);
        let snapshot = tokio::time::timeout(DISCOVERY_STEP_TIMEOUT, watcher.wait_for(|s| s.ready))
            .await
            .map_err(|_| "timed out waiting for the cluster's endpoints".to_string())?
            .map_err(|_| "xDS task stopped".to_string())?;
        if snapshot.endpoints.is_empty() {
            return Err("empty EDS update".into());
        }
        let header = if response.header_data.is_empty() {
            None
        } else {
            Some(
                response
                    .header_data
                    .parse()
                    .map_err(|_| "invalid x-google-rls-data")?,
            )
        };
        Ok(Route {
            endpoints: snapshot.endpoints.iter().copied().collect(),
            header,
        })
    }

    pub(super) async fn discover(&self) -> Result<Routes, String> {
        let cfg = self.ads.rls_config(DISCOVERY_STEP_TIMEOUT).await?;
        let rls = self.route_lookup_client(cfg).await?;
        let write_params = if self.appendable {
            format!("{}&appendable=true", self.bucket_params)
        } else {
            self.bucket_params.clone()
        };
        let (read, write) = tokio::try_join!(
            self.lookup_route(&rls, read_rpc_path(self.appendable), &self.bucket_params),
            self.lookup_route(&rls, BIDI_WRITE_OBJECT_PATH, &write_params),
        )?;
        Ok(Routes { read, write })
    }
}

/// The discovery source for this VM, or None when there is none and the client stays on
/// TLS: no zone from the metadata server. When later steps fail the client also uses TLS
/// and says so; it never guesses backends.
pub async fn discovery_source(
    tokens: &GceMetadataProvider,
    bucket_canonical: &str,
    appendable: bool,
) -> Option<XdsSource> {
    // Traffic Director routes by the zone this node reports, so a wrong zone is worse than
    // none: without one the client stays on TLS.
    // Allow the metadata server time to become ready.
    let mut zone = tokens.get_vm_zone().await;
    for _ in 0..ZONE_LOOKUP_RETRIES {
        if zone.is_ok() {
            break;
        }
        tokio::time::sleep(ZONE_RETRY_DELAY).await;
        zone = tokens.get_vm_zone().await;
    }
    let zone = match zone {
        Ok(zone) => zone,
        Err(e) => {
            eprintln!("GCS DirectPath: no VM zone ({e}); using TLS");
            return None;
        }
    };
    let env = DiscoveryEnv::c2p(zone, tokens.vm_has_ipv6().await);
    Some(XdsSource::new(
        env,
        tokens.clone(),
        bucket_canonical,
        appendable,
    ))
}
