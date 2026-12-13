//! In-process control plane: a scripted ADS server and an RLS server on localhost.

use super::*;
use crate::transport::directpath::discovery::XdsSource;
use crate::transport::directpath::route_lookup::{RouteLookupRequest, RouteLookupResponse};
use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::task::{Context, Poll};
use tonic::server::NamedService;

type BoxF<T> = Pin<Box<dyn Future<Output = T> + Send>>;
type RespStream =
    Pin<Box<dyn futures_util::Stream<Item = Result<DiscoveryResponse, tonic::Status>> + Send>>;

const FASTPUSHER: &str = "xdstp://test/Cluster/fastpusher/eds_cluster";
const DEFAULT_TARGET: &str = "xdstp://test/Cluster/default";
const LISTENER: &str = "xdstp://test/Listener/storage";

#[derive(Clone)]
struct ControlPlane {
    /// "ip:port" of the IPv4 entry of each EDS endpoint; changing it pushes an EDS update.
    endpoints: Arc<watch::Sender<Vec<String>>>,
    ads_requests: Arc<Mutex<Vec<DiscoveryRequest>>>,
    rls_requests: Arc<Mutex<Vec<RouteLookupRequest>>>,
    bad_cluster_resource: bool,
}

fn any<M: Message>(type_url: &str, m: &M) -> Any {
    Any {
        type_url: type_url.into(),
        value: m.encode_to_vec(),
    }
}

fn sock(addr: &str) -> Address {
    let sa: SocketAddr = addr.parse().unwrap();
    Address {
        socket_address: Some(SocketAddressMsg {
            address: sa.ip().to_string(),
            port_value: sa.port() as u32,
        }),
    }
}

fn listener() -> Any {
    let keybuilder = GrpcKeyBuilder {
        names: vec![KeyBuilderName {
            service: "google.storage.v2.Storage".into(),
            method: String::new(),
        }],
        headers: vec![NameMatcher {
            key: "x-goog-request-params".into(),
            names: vec!["x-goog-request-params".into()],
        }],
        extra_keys: Some(ExtraKeys {
            host: "server".into(),
            service: "service".into(),
            method: "method".into(),
        }),
        constant_keys: Default::default(),
    };
    let spec = RouteLookupClusterSpecifier {
        route_lookup_config: Some(RouteLookupConfig {
            grpc_keybuilders: vec![keybuilder],
            lookup_service: "dns:///storage.googleapis.com".into(),
            max_age: Some(ProtoDuration {
                seconds: 300,
                nanos: 0,
            }),
            default_target: DEFAULT_TARGET.into(),
        }),
    };
    let hcm = HttpConnectionManager {
        route_config: Some(RouteConfiguration {
            cluster_specifier_plugins: vec![ClusterSpecifierPlugin {
                extension: Some(TypedExtensionConfig {
                    name: "rls_config".into(),
                    typed_config: Some(any(RLS_PLUGIN_TYPE, &spec)),
                }),
            }],
        }),
    };
    let l = Listener {
        name: LISTENER.into(),
        api_listener: Some(ApiListener {
            api_listener: Some(any(HCM_TYPE, &hcm)),
        }),
    };
    any(LISTENER_TYPE, &l)
}

fn cluster(name: &str) -> Any {
    let c = if name == DEFAULT_TARGET {
        Cluster {
            name: name.into(),
            cluster_type: 2,
            eds_cluster_config: None,
        }
    } else {
        Cluster {
            name: name.into(),
            cluster_type: 3,
            eds_cluster_config: Some(EdsClusterConfig {
                service_name: format!("{name}/eds"),
            }),
        }
    };
    any(CLUSTER_TYPE, &c)
}

fn assignment(service: &str, v4: &[String]) -> Any {
    let lb_endpoints = v4
        .iter()
        .enumerate()
        .map(|(i, a)| LbEndpoint {
            endpoint: Some(EndpointMsg {
                address: Some(sock(&format!("[2001:db8::{}]:4000", i + 1))),
                additional_addresses: vec![AdditionalAddress {
                    address: Some(sock(a)),
                }],
            }),
            health_status: 1,
        })
        .collect();
    let cla = ClusterLoadAssignment {
        cluster_name: service.into(),
        endpoints: vec![LocalityLbEndpoints {
            lb_endpoints,
            priority: 0,
        }],
    };
    any(ENDPOINT_TYPE, &cla)
}

impl NamedService for ControlPlane {
    const NAME: &'static str = "envoy.service.discovery.v3.AggregatedDiscoveryService";
}
impl tower::Service<http::Request<tonic::body::BoxBody>> for ControlPlane {
    type Response = http::Response<tonic::body::BoxBody>;
    type Error = Infallible;
    type Future = BoxF<Result<Self::Response, Self::Error>>;
    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }
    fn call(&mut self, req: http::Request<tonic::body::BoxBody>) -> Self::Future {
        let cp = self.clone();
        Box::pin(async move {
            if req.uri().path().ends_with("RouteLookup") {
                Ok(tonic::server::Grpc::new(
                    ProstCodec::<RouteLookupResponse, RouteLookupRequest>::default(),
                )
                .unary(Rls(cp), req)
                .await)
            } else {
                Ok(tonic::server::Grpc::new(
                    ProstCodec::<DiscoveryResponse, DiscoveryRequest>::default(),
                )
                .streaming(Ads(cp), req)
                .await)
            }
        })
    }
}

/// The same fake served under the RLS service name (tonic routes by service name).
#[derive(Clone)]
struct RlsRoute(ControlPlane);
impl NamedService for RlsRoute {
    const NAME: &'static str = "grpc.lookup.v1.RouteLookupService";
}
impl tower::Service<http::Request<tonic::body::BoxBody>> for RlsRoute {
    type Response = http::Response<tonic::body::BoxBody>;
    type Error = Infallible;
    type Future = BoxF<Result<Self::Response, Self::Error>>;
    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }
    fn call(&mut self, req: http::Request<tonic::body::BoxBody>) -> Self::Future {
        self.0.call(req)
    }
}

struct Rls(ControlPlane);
impl tonic::server::UnaryService<RouteLookupRequest> for Rls {
    type Response = RouteLookupResponse;
    type Future = BoxF<Result<tonic::Response<RouteLookupResponse>, tonic::Status>>;
    fn call(&mut self, req: tonic::Request<RouteLookupRequest>) -> Self::Future {
        let cp = self.0.clone();
        Box::pin(async move {
            let req = req.into_inner();
            let method = req.key_map.get("method").cloned().unwrap_or_default();
            cp.rls_requests.lock().unwrap().push(req);
            Ok(tonic::Response::new(RouteLookupResponse {
                header_data: format!("data-{method}"),
                targets: vec![FASTPUSHER.into(), DEFAULT_TARGET.into()],
            }))
        })
    }
}

struct Ads(ControlPlane);
impl tonic::server::StreamingService<DiscoveryRequest> for Ads {
    type Response = DiscoveryResponse;
    type ResponseStream = RespStream;
    type Future = BoxF<Result<tonic::Response<RespStream>, tonic::Status>>;
    fn call(&mut self, req: tonic::Request<tonic::Streaming<DiscoveryRequest>>) -> Self::Future {
        let cp = self.0.clone();
        Box::pin(async move {
            let mut input = req.into_inner();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                let mut answered: HashMap<String, Vec<String>> = HashMap::new();
                let mut eds_names: Vec<String> = Vec::new();
                let mut changes = cp.endpoints.subscribe();
                let mut version = 0u32;
                loop {
                    let out;
                    tokio::select! {
                        m = input.message() => {
                            let Ok(Some(r)) = m else { break };
                            cp.ads_requests.lock().unwrap().push(r.clone());
                            if answered.get(&r.type_url) == Some(&r.resource_names) { continue; }
                            answered.insert(r.type_url.clone(), r.resource_names.clone());
                            let eps = cp.endpoints.borrow().clone();
                            let resources = match r.type_url.as_str() {
                                LISTENER_TYPE => vec![listener()],
                                CLUSTER_TYPE if cp.bad_cluster_resource => vec![Any { type_url: CLUSTER_TYPE.into(), value: vec![0xff, 0xff] }],
                                CLUSTER_TYPE => r.resource_names.iter().map(|n| cluster(n)).collect(),
                                _ => { eds_names = r.resource_names.clone(); eds_names.iter().map(|n| assignment(n, &eps)).collect() }
                            };
                            version += 1;
                            out = Some(DiscoveryResponse { version_info: version.to_string(), resources, type_url: r.type_url, nonce: version.to_string() });
                        }
                        _ = changes.changed() => {
                            if eds_names.is_empty() { continue; }
                            let eps = cp.endpoints.borrow().clone();
                            version += 1;
                            out = Some(DiscoveryResponse {
                                version_info: version.to_string(),
                                resources: eds_names.iter().map(|n| assignment(n, &eps)).collect(),
                                type_url: ENDPOINT_TYPE.into(),
                                nonce: version.to_string(),
                            });
                        }
                    }
                    if let Some(o) = out {
                        if tx.send(Ok(o)).await.is_err() {
                            break;
                        }
                    }
                }
            });
            Ok(tonic::Response::new(
                Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)) as RespStream,
            ))
        })
    }
}

async fn start(endpoints: Vec<String>, bad_cluster_resource: bool) -> (ControlPlane, XdsSource) {
    start_for_bucket(endpoints, bad_cluster_resource, true).await
}

async fn start_for_bucket(
    endpoints: Vec<String>,
    bad_cluster_resource: bool,
    appendable: bool,
) -> (ControlPlane, XdsSource) {
    let cp = ControlPlane {
        endpoints: Arc::new(watch::channel(endpoints).0),
        ads_requests: Default::default(),
        rls_requests: Default::default(),
        bad_cluster_resource,
    };
    let listener_sock = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener_sock.local_addr().unwrap();
    let incoming = futures_util::stream::unfold(listener_sock, |l| async {
        Some((l.accept().await.map(|(s, _)| s), l))
    });
    let svc = cp.clone();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc.clone())
            .add_service(RlsRoute(svc))
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let url = format!("http://{addr}");
    let env = DiscoveryEnv {
        ads_uri: url.clone(),
        rls_uri: Some(url),
        listener_name: LISTENER.into(),
        zone: "zone-a".into(),
        ipv6: true,
    };
    let source = XdsSource::new(
        env,
        GceMetadataProvider::fixed("t"),
        "projects/_/buckets/b",
        appendable,
    );
    (cp, source)
}

fn expect(eps: &[String]) -> std::collections::HashSet<SocketAddr> {
    (1..=eps.len())
        .map(|i| format!("[2001:db8::{i}]:4000").parse().unwrap())
        .collect()
}

#[tokio::test]
async fn discovery_resolves_bucket_through_rls_and_eds() {
    let eps: Vec<String> = vec!["34.126.14.1:5001".into(), "34.126.14.1:5002".into()];
    let (cp, source) = start(eps.clone(), false).await;
    let found = source.discover().await.unwrap();
    assert_eq!(found.read.endpoints, expect(&eps));
    assert_eq!(
        found.read.header.as_ref().map(|h| h.to_str().unwrap()),
        Some("data-BidiReadObject")
    );
    assert_eq!(
        found.write.header.as_ref().map(|h| h.to_str().unwrap()),
        Some("data-BidiWriteObject")
    );

    // RLS keys come from the key builder; writes carry `appendable=true`.
    let rls = cp.rls_requests.lock().unwrap().clone();
    let write = rls
        .iter()
        .find(|r| r.key_map["method"] == "BidiWriteObject")
        .unwrap();
    assert_eq!(write.key_map["server"], "storage.googleapis.com");
    assert_eq!(write.key_map["service"], "google.storage.v2.Storage");
    assert_eq!(
        write.key_map["x-goog-request-params"],
        "bucket=projects/_/buckets/b&appendable=true"
    );
    assert_eq!(write.target_type, "grpc");

    // One stream; the node is on the first request only; every response was ACKed
    // with its version and nonce.
    let acked = |log: &[DiscoveryRequest]| {
        log.iter().any(|r| {
            r.type_url == ENDPOINT_TYPE
                && !r.version_info.is_empty()
                && r.version_info == r.response_nonce
        })
    };
    tokio::time::timeout(Duration::from_secs(2), async {
        while !acked(&cp.ads_requests.lock().unwrap()) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("EDS response was not ACKed with its version and nonce");
    let log = cp.ads_requests.lock().unwrap().clone();
    let node = log[0].node.as_ref().unwrap();
    assert!(node.id.starts_with("C2P-"));
    assert_eq!(node.locality.as_ref().unwrap().zone, "zone-a");
    assert!(node
        .metadata
        .as_ref()
        .unwrap()
        .fields
        .contains_key("TRAFFICDIRECTOR_DIRECTPATH_C2P_IPV6_CAPABLE"));
    assert!(log[1..].iter().all(|r| r.node.is_none()));
    assert!(log.iter().all(|r| r.error_detail.is_none()));
    assert!(!node
        .client_features
        .iter()
        .any(|feature| feature == "xds.config.resource-in-sotw"));
}

#[tokio::test]
async fn regional_discovery_uses_the_actual_read_method() {
    let (cp, source) = start_for_bucket(vec!["34.126.14.1:5001".into()], false, false).await;
    let found = source.discover().await.unwrap();
    assert_eq!(
        found.read.header.as_ref().map(|h| h.to_str().unwrap()),
        Some("data-ReadObject")
    );
    assert!(cp
        .rls_requests
        .lock()
        .unwrap()
        .iter()
        .all(|r| r.key_map["x-goog-request-params"] == "bucket=projects/_/buckets/b"));
}

#[tokio::test]
async fn eds_push_changes_the_next_discovery() {
    let (cp, source) = start(vec!["34.126.14.1:5001".into()], false).await;
    assert_eq!(source.discover().await.unwrap().read.endpoints.len(), 1);
    let new: Vec<String> = vec![
        "34.126.14.2:6001".into(),
        "34.126.14.2:6002".into(),
        "34.126.14.2:6003".into(),
    ];
    cp.endpoints.send_replace(new.clone());
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if source.discover().await.unwrap().read.endpoints == expect(&new) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("EDS update did not arrive");
}

#[tokio::test]
async fn an_undecodable_resource_is_nacked_and_the_stream_survives() {
    let (cp, source) = start(vec!["34.126.14.1:5001".into()], true).await;
    // The cluster never becomes ready, so discovery times out instead of crashing.
    let r = tokio::time::timeout(Duration::from_secs(8), source.discover()).await;
    assert!(matches!(r, Ok(Err(_))), "{r:?}");
    let log = cp.ads_requests.lock().unwrap().clone();
    assert!(log
        .iter()
        .any(|r| r.type_url == CLUSTER_TYPE && r.error_detail.is_some()));
}

#[tokio::test]
async fn dropping_the_source_stops_the_ads_task() {
    let (cp, source) = start(vec!["34.126.14.1:5001".into()], false).await;
    source.discover().await.unwrap();
    assert_eq!(cp.endpoints.receiver_count(), 1);
    drop(source);
    tokio::time::timeout(Duration::from_secs(2), cp.endpoints.closed())
        .await
        .expect("ADS stream stayed open");
}

fn locality(priority: u32, health: &[i32]) -> LocalityLbEndpoints {
    LocalityLbEndpoints {
        priority,
        lb_endpoints: health
            .iter()
            .enumerate()
            .map(|(i, &h)| LbEndpoint {
                health_status: h,
                endpoint: Some(EndpointMsg {
                    address: Some(Address {
                        socket_address: Some(SocketAddressMsg {
                            address: format!("34.126.0.{}", priority as usize * 10 + i),
                            port_value: 443,
                        }),
                    }),
                    additional_addresses: vec![],
                }),
            })
            .collect(),
    }
}

#[test]
fn endpoints_fail_over_to_the_next_priority_with_a_usable_endpoint() {
    let cla = |l: Vec<LocalityLbEndpoints>| ClusterLoadAssignment {
        cluster_name: "c".into(),
        endpoints: l,
    };
    // Priority 0 is all unhealthy or draining: priority 1 serves.
    let eps = parse_endpoints(
        &cla(vec![locality(0, &[2, 3]), locality(1, &[1, 2])]),
        false,
    );
    assert_eq!(eps.len(), 1);
    assert_eq!(eps[0].ip().to_string(), "34.126.0.10");
    // A usable priority-0 endpoint keeps priority 1 out.
    let eps = parse_endpoints(&cla(vec![locality(1, &[1]), locality(0, &[2, 5])]), false);
    assert_eq!(eps[0].ip().to_string(), "34.126.0.1");
    // Nothing usable anywhere.
    assert!(parse_endpoints(&cla(vec![locality(0, &[2])]), false).is_empty());
}

#[test]
fn unreachable_ipv6_does_not_hide_a_lower_priority_ipv4_backend() {
    let mut primary = locality(0, &[1]);
    primary.lb_endpoints[0].endpoint.as_mut().unwrap().address = Some(sock("[2001:db8::1]:4000"));
    let assignment = ClusterLoadAssignment {
        cluster_name: "c".into(),
        endpoints: vec![primary, locality(1, &[1])],
    };
    assert_eq!(
        parse_endpoints(&assignment, false)[0].to_string(),
        "34.126.0.10:443"
    );
    assert_eq!(
        parse_endpoints(&assignment, true)[0].to_string(),
        "[2001:db8::1]:4000"
    );
}

/// Runs `apply_response` for one cluster named "c" that a client watches.
fn apply(
    ty: &'static str,
    resources: Vec<Any>,
    cluster_to_eds: &mut HashMap<String, String>,
) -> (Result<(), String>, watch::Receiver<ClusterSnapshot>) {
    let (tx, rx) = watch::channel(ClusterSnapshot::default());
    let shared = Arc::new(Mutex::new(Shared {
        clusters: HashMap::from([("c".to_string(), tx)]),
        cluster_to_eds: std::mem::take(cluster_to_eds),
    }));
    let env = DiscoveryEnv::c2p("z".into(), false);
    let (listener_tx, _) = watch::channel(None);
    let resp = DiscoveryResponse {
        resources,
        type_url: ty.into(),
        ..Default::default()
    };
    let r = apply_response(ty, &resp, &env, &shared, &listener_tx);
    *cluster_to_eds = std::mem::take(&mut shared.lock().unwrap().cluster_to_eds);
    (r, rx)
}

fn eds_cluster(name: &str, config: Option<&str>) -> Any {
    any(
        CLUSTER_TYPE,
        &Cluster {
            name: name.into(),
            cluster_type: 3,
            eds_cluster_config: config.map(|n| EdsClusterConfig {
                service_name: n.into(),
            }),
        },
    )
}

#[test]
fn an_unset_eds_service_name_defaults_to_the_cluster_name() {
    let mut map = HashMap::new();
    let (r, _) = apply(CLUSTER_TYPE, vec![eds_cluster("c", Some(""))], &mut map);
    r.unwrap();
    assert_eq!(map.get("c").map(String::as_str), Some("c"));
    let mut map = HashMap::new();
    apply(CLUSTER_TYPE, vec![eds_cluster("c", Some("svc"))], &mut map)
        .0
        .unwrap();
    assert_eq!(map.get("c").map(String::as_str), Some("svc"));
}

#[test]
fn shared_eds_updates_follow_the_current_cluster_bindings() {
    let (a, ra) = watch::channel(ClusterSnapshot::default());
    let (b, rb) = watch::channel(ClusterSnapshot::default());
    let shared = Arc::new(Mutex::new(Shared {
        clusters: HashMap::from([("a".into(), a), ("b".into(), b)]),
        ..Default::default()
    }));
    let env = DiscoveryEnv::c2p("z".into(), false);
    let (listener, _) = watch::channel(None);
    let push = |ty, resources| {
        let resp = DiscoveryResponse {
            resources,
            ..Default::default()
        };
        apply_response(ty, &resp, &env, &shared, &listener)
    };
    let old = || eds_cluster("a", Some("old"));
    let b = || eds_cluster("b", Some("old"));
    let update = |port| assignment("old", &[format!("34.126.0.1:{port}")]);
    push(CLUSTER_TYPE, vec![old()]).unwrap();
    push(ENDPOINT_TYPE, vec![update(443)]).unwrap();
    // A new stream gets fresh versions and nonces, but the same service still
    // has usable endpoints while waiting for the first EDS response.
    let (tx, mut rx) = mpsc::channel(2);
    let mut reconnect = Subscriptions {
        tx,
        node: None,
        states: HashMap::new(),
    };
    reconnect.sync_clusters(&shared).unwrap();
    assert_eq!(rx.try_recv().unwrap().type_url, CLUSTER_TYPE);
    assert_eq!(rx.try_recv().unwrap().resource_names, ["old"]);
    push(CLUSTER_TYPE, vec![old()]).unwrap();
    assert_eq!(ra.borrow().endpoints[0].port(), 443);
    push(CLUSTER_TYPE, vec![old(), b()]).unwrap();
    assert_eq!(rb.borrow().endpoints[0].port(), 443);
    push(ENDPOINT_TYPE, vec![update(444)]).unwrap();
    assert_eq!(*ra.borrow(), *rb.borrow());
    assert_eq!(ra.borrow().endpoints[0].port(), 444);
    push(CLUSTER_TYPE, vec![eds_cluster("a", Some("new")), b()]).unwrap();
    push(ENDPOINT_TYPE, vec![update(445)]).unwrap();
    assert!(!ra.borrow().ready);
    assert_eq!(rb.borrow().endpoints[0].port(), 445);
    push(
        ENDPOINT_TYPE,
        vec![assignment("new", &["34.126.0.2:446".into()])],
    )
    .unwrap();
    assert_eq!(ra.borrow().endpoints[0].port(), 446);
    let non_eds = any(
        CLUSTER_TYPE,
        &Cluster {
            name: "a".into(),
            cluster_type: 2,
            eds_cluster_config: None,
        },
    );
    push(CLUSTER_TYPE, vec![non_eds, b()]).unwrap();
    push(
        ENDPOINT_TYPE,
        vec![assignment("new", &["34.126.0.2:447".into()])],
    )
    .unwrap();
    assert!(ra.borrow().ready);
    assert!(ra.borrow().endpoints.is_empty());
    push(CLUSTER_TYPE, vec![b()]).unwrap();
    assert!(!ra.borrow().ready);
}

#[test]
fn rejected_listener_response_publishes_no_partial_update() {
    let mut env = DiscoveryEnv::c2p("z".into(), false);
    env.listener_name = LISTENER.into();
    let shared = Arc::new(Mutex::new(Shared::default()));
    let (tx, rx) = watch::channel(None);
    let response = DiscoveryResponse {
        resources: vec![
            listener(),
            Any {
                type_url: LISTENER_TYPE.into(),
                value: vec![0xff],
            },
        ],
        ..Default::default()
    };
    let result = apply_response(LISTENER_TYPE, &response, &env, &shared, &tx);
    assert!(result.is_err());
    assert!(rx.borrow().is_none());
}

#[test]
fn an_eds_response_with_a_bad_resource_applies_none_of_it() {
    let good = ClusterLoadAssignment {
        cluster_name: "svc".into(),
        endpoints: vec![locality(0, &[1])],
    };
    let bad = Any {
        type_url: ENDPOINT_TYPE.into(),
        value: vec![0xff, 0xff],
    };
    let mut map = HashMap::from([("c".to_string(), "svc".to_string())]);
    let (r, rx) = apply(
        ENDPOINT_TYPE,
        vec![any(ENDPOINT_TYPE, &good), bad],
        &mut map,
    );
    assert!(r.is_err());
    assert!(!rx.borrow().ready);
}

#[test]
fn key_builder_picks_the_matching_service_only() {
    let kb = GrpcKeyBuilder {
        names: vec![KeyBuilderName {
            service: "a.B".into(),
            method: String::new(),
        }],
        headers: vec![NameMatcher {
            key: "k".into(),
            names: vec!["x-goog-request-params".into()],
        }],
        extra_keys: Some(ExtraKeys {
            host: "h".into(),
            service: "s".into(),
            method: String::new(),
        }),
        constant_keys: [("c".to_string(), "1".to_string())].into(),
    };
    let keys = crate::transport::directpath::route_lookup::build_key_map(
        std::slice::from_ref(&kb),
        "host",
        "a.B",
        "M",
        "p=1",
    )
    .unwrap();
    assert_eq!(keys.len(), 4);
    assert_eq!(
        (
            &keys["k"][..],
            &keys["h"][..],
            &keys["s"][..],
            &keys["c"][..]
        ),
        ("p=1", "host", "a.B", "1")
    );
    assert!(crate::transport::directpath::route_lookup::build_key_map(
        &[kb],
        "host",
        "other.Service",
        "M",
        "p"
    )
    .is_none());
}
