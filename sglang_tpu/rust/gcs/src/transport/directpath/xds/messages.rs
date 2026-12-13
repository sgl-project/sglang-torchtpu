//! Minimal prost definitions for the Envoy resources used by ADS.

use std::collections::HashMap;

use prost::Message;

pub(super) use crate::wire::Any;

#[derive(Clone, PartialEq, Message)]
pub struct ProtoDuration {
    #[prost(int64, tag = "1")]
    pub seconds: i64,
    #[prost(int32, tag = "2")]
    pub nanos: i32,
}

#[derive(Clone, PartialEq, Message)]
pub struct Locality {
    #[prost(string, tag = "2")]
    pub zone: String,
}

/// `google.protobuf.Value` with only the kind the node metadata uses.
#[derive(Clone, PartialEq, Message)]
pub struct Value {
    #[prost(oneof = "value::Kind", tags = "4")]
    pub kind: Option<value::Kind>,
}
pub mod value {
    #[derive(Clone, PartialEq, prost::Oneof)]
    pub enum Kind {
        #[prost(bool, tag = "4")]
        Bool(bool),
    }
}

#[derive(Clone, PartialEq, Message)]
pub struct Struct {
    #[prost(map = "string, message", tag = "1")]
    pub fields: HashMap<String, Value>,
}

#[derive(Clone, PartialEq, Message)]
pub struct Node {
    #[prost(string, tag = "1")]
    pub id: String,
    #[prost(message, optional, tag = "3")]
    pub metadata: Option<Struct>,
    #[prost(message, optional, tag = "4")]
    pub locality: Option<Locality>,
    #[prost(string, tag = "6")]
    pub user_agent_name: String,
    #[prost(string, tag = "7")]
    pub user_agent_version: String,
    #[prost(string, repeated, tag = "10")]
    pub client_features: Vec<String>,
}

#[derive(Clone, PartialEq, Message)]
pub struct RpcStatus {
    #[prost(int32, tag = "1")]
    pub code: i32,
    #[prost(string, tag = "2")]
    pub message: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct DiscoveryRequest {
    #[prost(string, tag = "1")]
    pub version_info: String,
    #[prost(message, optional, tag = "2")]
    pub node: Option<Node>,
    #[prost(string, repeated, tag = "3")]
    pub resource_names: Vec<String>,
    #[prost(string, tag = "4")]
    pub type_url: String,
    #[prost(string, tag = "5")]
    pub response_nonce: String,
    #[prost(message, optional, tag = "6")]
    pub error_detail: Option<RpcStatus>,
}

#[derive(Clone, PartialEq, Message)]
pub struct DiscoveryResponse {
    #[prost(string, tag = "1")]
    pub version_info: String,
    #[prost(message, repeated, tag = "2")]
    pub resources: Vec<Any>,
    #[prost(string, tag = "4")]
    pub type_url: String,
    #[prost(string, tag = "5")]
    pub nonce: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct Listener {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(message, optional, tag = "19")]
    pub api_listener: Option<ApiListener>,
}
#[derive(Clone, PartialEq, Message)]
pub struct ApiListener {
    #[prost(message, optional, tag = "1")]
    pub api_listener: Option<Any>,
}
#[derive(Clone, PartialEq, Message)]
pub struct HttpConnectionManager {
    #[prost(message, optional, tag = "4")]
    pub route_config: Option<RouteConfiguration>,
}
#[derive(Clone, PartialEq, Message)]
pub struct RouteConfiguration {
    #[prost(message, repeated, tag = "12")]
    pub cluster_specifier_plugins: Vec<ClusterSpecifierPlugin>,
}
#[derive(Clone, PartialEq, Message)]
pub struct ClusterSpecifierPlugin {
    #[prost(message, optional, tag = "1")]
    pub extension: Option<TypedExtensionConfig>,
}
#[derive(Clone, PartialEq, Message)]
pub struct TypedExtensionConfig {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(message, optional, tag = "2")]
    pub typed_config: Option<Any>,
}

#[derive(Clone, PartialEq, Message)]
pub struct RouteLookupClusterSpecifier {
    #[prost(message, optional, tag = "1")]
    pub route_lookup_config: Option<RouteLookupConfig>,
}
#[derive(Clone, PartialEq, Message)]
pub struct RouteLookupConfig {
    #[prost(message, repeated, tag = "2")]
    pub grpc_keybuilders: Vec<GrpcKeyBuilder>,
    #[prost(string, tag = "3")]
    pub lookup_service: String,
    #[prost(message, optional, tag = "5")]
    pub max_age: Option<ProtoDuration>,
    #[prost(string, tag = "9")]
    pub default_target: String,
}
#[derive(Clone, PartialEq, Message)]
pub struct GrpcKeyBuilder {
    #[prost(message, repeated, tag = "1")]
    pub names: Vec<KeyBuilderName>,
    #[prost(message, repeated, tag = "2")]
    pub headers: Vec<NameMatcher>,
    #[prost(message, optional, tag = "3")]
    pub extra_keys: Option<ExtraKeys>,
    #[prost(map = "string, string", tag = "4")]
    pub constant_keys: HashMap<String, String>,
}
#[derive(Clone, PartialEq, Message)]
pub struct KeyBuilderName {
    #[prost(string, tag = "1")]
    pub service: String,
    #[prost(string, tag = "2")]
    pub method: String,
}
#[derive(Clone, PartialEq, Message)]
pub struct NameMatcher {
    #[prost(string, tag = "1")]
    pub key: String,
    #[prost(string, repeated, tag = "2")]
    pub names: Vec<String>,
}
#[derive(Clone, PartialEq, Message)]
pub struct ExtraKeys {
    #[prost(string, tag = "1")]
    pub host: String,
    #[prost(string, tag = "2")]
    pub service: String,
    #[prost(string, tag = "3")]
    pub method: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct Cluster {
    #[prost(string, tag = "1")]
    pub name: String,
    /// 0 STATIC, 1 STRICT_DNS, 2 LOGICAL_DNS, 3 EDS.
    #[prost(int32, tag = "2")]
    pub cluster_type: i32,
    #[prost(message, optional, tag = "3")]
    pub eds_cluster_config: Option<EdsClusterConfig>,
}
#[derive(Clone, PartialEq, Message)]
pub struct EdsClusterConfig {
    #[prost(string, tag = "2")]
    pub service_name: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct ClusterLoadAssignment {
    #[prost(string, tag = "1")]
    pub cluster_name: String,
    #[prost(message, repeated, tag = "2")]
    pub endpoints: Vec<LocalityLbEndpoints>,
}
#[derive(Clone, PartialEq, Message)]
pub struct LocalityLbEndpoints {
    #[prost(message, repeated, tag = "2")]
    pub lb_endpoints: Vec<LbEndpoint>,
    #[prost(uint32, tag = "5")]
    pub priority: u32,
}
#[derive(Clone, PartialEq, Message)]
pub struct LbEndpoint {
    #[prost(message, optional, tag = "1")]
    pub endpoint: Option<EndpointMsg>,
    /// 0 UNKNOWN, 1 HEALTHY, 2 UNHEALTHY, 3 DRAINING, 4 TIMEOUT, 5 DEGRADED.
    #[prost(int32, tag = "2")]
    pub health_status: i32,
}
#[derive(Clone, PartialEq, Message)]
pub struct EndpointMsg {
    #[prost(message, optional, tag = "1")]
    pub address: Option<Address>,
    #[prost(message, repeated, tag = "4")]
    pub additional_addresses: Vec<AdditionalAddress>,
}
#[derive(Clone, PartialEq, Message)]
pub struct AdditionalAddress {
    #[prost(message, optional, tag = "1")]
    pub address: Option<Address>,
}
#[derive(Clone, PartialEq, Message)]
pub struct Address {
    #[prost(message, optional, tag = "1")]
    pub socket_address: Option<SocketAddressMsg>,
}
#[derive(Clone, PartialEq, Message)]
pub struct SocketAddressMsg {
    #[prost(string, tag = "2")]
    pub address: String,
    #[prost(uint32, tag = "3")]
    pub port_value: u32,
}
