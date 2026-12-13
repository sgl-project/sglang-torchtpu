//! Discover DirectPath routes over one bidirectional ADS stream per client.
//!
//! In the google-c2p flow, the client first requests the storage listener
//! through LDS. Its inline route config supplies the RLS cluster-specifier
//! plugin. The client then requests cluster and endpoint data through CDS
//! and EDS for each cluster that RLS returns.
//!
//! Readers keep the last good snapshot on their `watch` channels if the stream
//! drops. The client reconnects with jittered backoff and resets the delay
//! only after a valid response.
//!
//! The handwritten prost types cover only the Envoy fields the client reads.
//! Prost skips unknown fields, so the build needs no protoc step. Field
//! numbers were checked against live Traffic Director responses.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use prost::Message;
use tokio::sync::{mpsc, watch};
use tonic::codec::ProstCodec;
use tonic::transport::{ClientTlsConfig, Endpoint};

use crate::transport::gce_metadata::GceMetadataProvider;
pub use messages::GrpcKeyBuilder;
use messages::*;
use resources::{parse_cluster, parse_endpoints, parse_listener};
pub use resources::{ClusterSnapshot, RlsConfig};

mod messages;
mod resources;

// Bound discovery connection setup and queued subscription updates.
const ADS_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const REQUEST_QUEUE_CAPACITY: usize = 64;
const INITIAL_RECONNECT_DELAY: Duration = Duration::from_secs(1);
const MAX_RECONNECT_DELAY: Duration = Duration::from_secs(120);

// Envoy type URLs of the xDS resources (envoy.config.*.v3 protos), used as ADS type_url values.
pub const LISTENER_TYPE: &str = "type.googleapis.com/envoy.config.listener.v3.Listener";
pub const CLUSTER_TYPE: &str = "type.googleapis.com/envoy.config.cluster.v3.Cluster";
pub const ENDPOINT_TYPE: &str =
    "type.googleapis.com/envoy.config.endpoint.v3.ClusterLoadAssignment";
const HCM_TYPE: &str = "type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager";
const RLS_PLUGIN_TYPE: &str = "type.googleapis.com/grpc.lookup.v1.RouteLookupClusterSpecifier";
// RPC path of envoy.service.discovery.v3.AggregatedDiscoveryService.
const ADS_PATH: &str =
    "/envoy.service.discovery.v3.AggregatedDiscoveryService/StreamAggregatedResources";
// Name of the google-c2p storage listener (xdstp naming), which the client subscribes to.
pub const C2P_LISTENER: &str = "xdstp://traffic-director-c2p.xds.googleapis.com/envoy.config.listener.v3.Listener/storage.googleapis.com";
/// gRPC's upper bound for an RLS cache entry's age.
const RLS_MAX_AGE_CAP: Duration = Duration::from_secs(300);
/// The stream is reopened every 20 to 60 minutes (jittered so a fleet does not reopen together)
/// to carry a fresh bearer token; the token is checked when the stream opens, and the server
/// may end a stream whose token has expired.
const STREAM_MAX_AGE: Duration = Duration::from_secs(40 * 60);

// ---------------------------------------------------------------------------
// ADS client
// ---------------------------------------------------------------------------

/// Where the control plane lives. Production uses `DiscoveryEnv::c2p`; tests point both
/// endpoints at local fakes.
#[derive(Clone, Debug)]
pub struct DiscoveryEnv {
    pub ads_uri: String,
    /// Replaces the RLS `lookup_service` (tests).
    pub rls_uri: Option<String>,
    pub listener_name: String,
    pub zone: String,
    /// The VM has IPv6: it is announced to Traffic Director and picks the IPv6 backend address.
    pub ipv6: bool,
}

impl DiscoveryEnv {
    pub fn c2p(zone: String, ipv6: bool) -> Self {
        Self {
            // google-c2p Traffic Director endpoint.
            ads_uri: "https://directpath-pa.googleapis.com:443".into(),
            rls_uri: None,
            listener_name: C2P_LISTENER.into(),
            zone,
            ipv6,
        }
    }
}

#[derive(Default)]
struct TypeState {
    version: String,
    nonce: String,
    names: Vec<String>,
}

/// One ADS stream owns its subscriptions, accepted versions and response nonces.
struct Subscriptions {
    tx: mpsc::Sender<DiscoveryRequest>,
    node: Option<Node>,
    states: HashMap<&'static str, TypeState>,
}

impl Subscriptions {
    fn sync_clusters(&mut self, shared: &Mutex<Shared>) -> Result<(), String> {
        let shared = shared.lock().unwrap();
        self.subscribe(CLUSTER_TYPE, shared.clusters.keys().cloned().collect())?;
        self.subscribe(
            ENDPOINT_TYPE,
            shared.cluster_to_eds.values().cloned().collect(),
        )
    }

    fn subscribe(&mut self, ty: &'static str, mut names: Vec<String>) -> Result<(), String> {
        names.sort_unstable();
        names.dedup();
        let state = self.states.entry(ty).or_default();
        if names == state.names {
            return Ok(());
        }
        state.names = names;
        self.send(ty, None)
    }

    fn send(&mut self, ty: &'static str, error: Option<String>) -> Result<(), String> {
        let state = &self.states[ty];
        let request = DiscoveryRequest {
            version_info: state.version.clone(),
            // gRPC sends node identity only on the first request per stream.
            node: self.node.take(),
            resource_names: state.names.clone(),
            type_url: ty.to_string(),
            response_nonce: state.nonce.clone(),
            error_detail: error.map(|message| RpcStatus {
                code: tonic::Code::InvalidArgument as i32,
                message,
            }),
        };
        self.tx.try_send(request).map_err(|e| match e {
            mpsc::error::TrySendError::Full(_) => "ADS request queue full".to_string(),
            mpsc::error::TrySendError::Closed(_) => "ADS request queue closed".to_string(),
        })
    }
}

#[derive(Default)]
struct Shared {
    // Accepted bindings live as long as their snapshots, across ADS reconnects.
    cluster_to_eds: HashMap<String, String>,
    clusters: HashMap<String, watch::Sender<ClusterSnapshot>>,
}

pub struct AdsClient {
    // Stop the ADS stream promptly when the last discovery source goes away.
    _task: tokio::task::JoinSet<()>,
    shared: Arc<Mutex<Shared>>,
    wake: mpsc::Sender<()>,
    listener: watch::Receiver<Option<Arc<RlsConfig>>>,
}

impl AdsClient {
    /// Starts the background stream task on the current runtime.
    pub fn start(env: DiscoveryEnv, tokens: GceMetadataProvider) -> Arc<Self> {
        let shared = Arc::new(Mutex::new(Shared::default()));
        // One pending wake suffices because each sync reads the complete subscription set.
        let (wake, wake_rx) = mpsc::channel(1);
        let (listener_tx, listener) = watch::channel(None);
        let mut tasks = tokio::task::JoinSet::new();
        tasks.spawn(run(env, tokens, shared.clone(), wake_rx, listener_tx));
        Arc::new(Self {
            _task: tasks,
            shared,
            wake,
            listener,
        })
    }

    /// The listener's RLS config, once the first LDS response arrived.
    pub async fn rls_config(&self, timeout: Duration) -> Result<Arc<RlsConfig>, String> {
        let mut rx = self.listener.clone();
        let wait = async {
            loop {
                if let Some(c) = rx.borrow_and_update().clone() {
                    return Ok(c);
                }
                rx.changed()
                    .await
                    .map_err(|_| "xDS task stopped".to_string())?;
            }
        };
        tokio::time::timeout(timeout, wait)
            .await
            .map_err(|_| "timed out waiting for the xDS listener".to_string())?
    }

    /// Subscribes to a cluster (CDS then EDS) and returns its live snapshot.
    pub fn watch_cluster(&self, name: &str) -> watch::Receiver<ClusterSnapshot> {
        let mut sh = self.shared.lock().unwrap();
        if let Some(tx) = sh.clusters.get(name) {
            return tx.subscribe();
        }
        let (tx, rx) = watch::channel(ClusterSnapshot::default());
        sh.clusters.insert(name.to_string(), tx);
        let _ = self.wake.try_send(());
        rx
    }
}

fn node(env: &DiscoveryEnv, id: u64) -> Node {
    let mut fields = HashMap::new();
    fields.insert(
        "TRAFFICDIRECTOR_DIRECTPATH_C2P_IPV6_CAPABLE".to_string(),
        Value {
            kind: Some(value::Kind::Bool(env.ipv6)),
        },
    );
    Node {
        id: format!("C2P-{id}"),
        metadata: Some(Struct { fields }),
        locality: (!env.zone.is_empty()).then(|| Locality {
            zone: env.zone.clone(),
        }),
        user_agent_name: "sglang-gcs-client".into(),
        user_agent_version: env!("CARGO_PKG_VERSION").into(),
        client_features: vec!["envoy.lb.does_not_support_overprovisioning".into()],
    }
}

/// Scales `base` by a random factor in 0.5..1.5.
fn jitter(base: Duration) -> Duration {
    base.mul_f64(0.5 + crate::transport::random_fraction())
}

async fn run(
    env: DiscoveryEnv,
    tokens: GceMetadataProvider,
    shared: Arc<Mutex<Shared>>,
    mut wake: mpsc::Receiver<()>,
    listener_tx: watch::Sender<Option<Arc<RlsConfig>>>,
) {
    // Double the delay after each failed session and jitter reconnects across hosts.
    let mut backoff = INITIAL_RECONNECT_DELAY;
    let node_id = {
        use ring::rand::SecureRandom;
        let mut b = [0u8; 8];
        let _ = ring::rand::SystemRandom::new().fill(&mut b);
        (u64::from_le_bytes(b) >> 1).max(1)
    };
    loop {
        let ended = session(
            &env,
            &tokens,
            &shared,
            &mut wake,
            &listener_tx,
            &mut backoff,
            node_id,
        )
        .await;
        // The client was dropped: nobody is left to read the answers.
        if wake.is_closed() {
            return;
        }
        if let Err(e) = ended {
            eprintln!("GCS xDS stream ended: {e}");
        }
        tokio::time::sleep(jitter(backoff)).await;
        if wake.is_closed() {
            return;
        }
        backoff = (backoff * 2).min(MAX_RECONNECT_DELAY);
    }
}

/// Each accepted response resets the reconnect delay for this stream.
async fn session(
    env: &DiscoveryEnv,
    tokens: &GceMetadataProvider,
    shared: &Arc<Mutex<Shared>>,
    wake: &mut mpsc::Receiver<()>,
    listener_tx: &watch::Sender<Option<Arc<RlsConfig>>>,
    backoff: &mut Duration,
    node_id: u64,
) -> Result<(), String> {
    let mut endpoint = Endpoint::from_shared(env.ads_uri.clone())
        .map_err(|e| e.to_string())?
        // Discovery streams can be idle for long periods and still need liveness checks.
        .connect_timeout(ADS_CONNECT_TIMEOUT)
        .tcp_nodelay(true)
        .http2_keep_alive_interval(crate::transport::KEEPALIVE_INTERVAL)
        .keep_alive_timeout(crate::transport::KEEPALIVE_TIMEOUT)
        .keep_alive_while_idle(true);
    if env.ads_uri.starts_with("https") {
        endpoint = endpoint
            .tls_config(ClientTlsConfig::new().with_native_roots())
            .map_err(|e| e.to_string())?;
    }
    let chan = endpoint
        .connect()
        .await
        .map_err(|e| format!("connect: {e}"))?;
    let token = tokens.get_token().await?;
    // Queue depth of outgoing xDS requests (subscriptions and ACKs).
    let (tx, rx) = mpsc::channel::<DiscoveryRequest>(REQUEST_QUEUE_CAPACITY);
    let mut req = tonic::Request::new(tokio_stream::wrappers::ReceiverStream::new(rx));
    crate::transport::authorize(&mut req, &token)?;
    let mut grpc = tonic::client::Grpc::new(chan);
    grpc.ready().await.map_err(|e| e.to_string())?;
    let mut subscriptions = Subscriptions {
        tx,
        node: Some(node(env, node_id)),
        states: HashMap::new(),
    };
    let deadline = tokio::time::sleep(jitter(STREAM_MAX_AGE));
    tokio::pin!(deadline);
    subscriptions.subscribe(LISTENER_TYPE, vec![env.listener_name.clone()])?;
    subscriptions.sync_clusters(shared)?;

    // The server answers headers only after the first request, so it is queued before opening.
    let open = grpc.streaming(
        req,
        ADS_PATH.parse().unwrap(),
        ProstCodec::<DiscoveryRequest, DiscoveryResponse>::default(),
    );
    let mut stream = tokio::time::timeout(ADS_CONNECT_TIMEOUT, open)
        .await
        .map_err(|_| "timed out opening ADS stream")?
        .map_err(|e| format!("open stream: {e}"))?
        .into_inner();

    loop {
        tokio::select! {
            _ = &mut deadline => return Ok(()),
            w = wake.recv() => {
                if w.is_none() { return Ok(()); }
                subscriptions.sync_clusters(shared)?;
            }
            msg = stream.message() => {
                let Some(resp) = msg.map_err(|e| format!("stream: {e}"))? else { return Ok(()) };
                let ty: &'static str = match resp.type_url.as_str() {
                    LISTENER_TYPE => LISTENER_TYPE,
                    CLUSTER_TYPE => CLUSTER_TYPE,
                    ENDPOINT_TYPE => ENDPOINT_TYPE,
                    other => { eprintln!("GCS xDS: ignoring response of type {other}"); continue; }
                };
                let result = apply_response(ty, &resp, env, shared, listener_tx);
                let state = subscriptions.states.entry(ty).or_default();
                state.nonce = resp.nonce;
                match result {
                    Ok(()) => {
                        state.version = resp.version_info;
                        *backoff = INITIAL_RECONNECT_DELAY;
                        subscriptions.send(ty, None)?;
                    }
                    Err(e) => {
                        eprintln!("GCS xDS: NACK of {ty}: {e}");
                        subscriptions.send(ty, Some(e))?;
                    }
                }
                subscriptions.sync_clusters(shared)?;
            }
        }
    }
}

fn apply_response(
    ty: &'static str,
    resp: &DiscoveryResponse,
    env: &DiscoveryEnv,
    shared: &Arc<Mutex<Shared>>,
    listener_tx: &watch::Sender<Option<Arc<RlsConfig>>>,
) -> Result<(), String> {
    if let Some(any) = resp.resources.iter().find(|any| any.type_url != ty) {
        return Err(format!(
            "Unexpected resource type {} for {ty}",
            any.type_url
        ));
    }
    match ty {
        LISTENER_TYPE => {
            // A rejected response must leave the last accepted listener intact.
            let mut listener = None;
            for any in &resp.resources {
                if let Some(cfg) = parse_listener(any, &env.listener_name)? {
                    listener = Some(cfg);
                }
            }
            if let Some(cfg) = listener {
                listener_tx.send_replace(Some(Arc::new(cfg)));
            }
        }
        CLUSTER_TYPE => {
            // CDS is a complete snapshot. Validate it before replacing the old
            // bindings so a rejected update leaves every watcher unchanged.
            let mut services = resp
                .resources
                .iter()
                .map(parse_cluster)
                .collect::<Result<HashMap<_, _>, _>>()?;
            let mut shared = shared.lock().unwrap();
            let Shared {
                clusters,
                cluster_to_eds,
            } = &mut *shared;
            // Joining an already subscribed service does not trigger another
            // EDS push. Copy its last snapshot before changing any bindings.
            let previous: HashMap<_, _> = clusters
                .iter()
                .filter_map(|(name, tx)| {
                    let service = cluster_to_eds.get(name)?;
                    Some((service.clone(), tx.borrow().clone()))
                })
                .collect();
            cluster_to_eds.clear();
            for (name, tx) in clusters.iter() {
                let snapshot = match services.remove(name) {
                    Some(Some(service)) => {
                        let snapshot = previous.get(&service).cloned().unwrap_or_default();
                        cluster_to_eds.insert(name.clone(), service);
                        snapshot
                    }
                    Some(None) => ClusterSnapshot {
                        ready: true,
                        endpoints: vec![],
                    },
                    None => ClusterSnapshot::default(),
                };
                tx.send_replace(snapshot);
            }
        }
        _ => {
            let assignments = resp
                .resources
                .iter()
                .map(|any| {
                    ClusterLoadAssignment::decode(any.value.as_slice())
                        .map_err(|e| format!("ClusterLoadAssignment: {e}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let sh = shared.lock().unwrap();
            for cla in assignments {
                let snapshot = ClusterSnapshot {
                    ready: true,
                    endpoints: parse_endpoints(&cla, env.ipv6),
                };
                for (name, service) in &sh.cluster_to_eds {
                    if service != &cla.cluster_name {
                        continue;
                    }
                    if let Some(tx) = sh.clusters.get(name) {
                        tx.send_replace(snapshot.clone());
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod fake;
