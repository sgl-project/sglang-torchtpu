//! Translate listener and endpoint resources into routing snapshots.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use prost::Message;

use super::messages::*;
use super::{HCM_TYPE, RLS_MAX_AGE_CAP, RLS_PLUGIN_TYPE};

/// The part of the storage listener's RLS cluster-specifier plugin a lookup needs.
#[derive(Clone, Debug, PartialEq)]
pub struct RlsConfig {
    pub lookup_service: String,
    pub default_target: String,
    pub max_age: Duration,
    pub keybuilders: Vec<GrpcKeyBuilder>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClusterSnapshot {
    /// False until the cluster's EDS resource arrived (distinguishes "none yet" from empty).
    pub ready: bool,
    pub endpoints: Vec<SocketAddr>,
}

fn duration_of(d: &Option<ProtoDuration>) -> Duration {
    d.as_ref()
        .map(|d| Duration::new(d.seconds.max(0) as u64, d.nanos.max(0) as u32))
        .unwrap_or_default()
}

fn socket_of(addr: &Option<Address>) -> Option<SocketAddr> {
    let s = addr.as_ref()?.socket_address.as_ref()?;
    let ip: IpAddr = s.address.parse().ok()?;
    let port = u16::try_from(s.port_value).ok()?;
    (port != 0).then(|| SocketAddr::new(ip, port))
}

/// Return the cluster and its EDS service. Non-EDS clusters have no subscription.
pub(super) fn parse_cluster(any: &Any) -> Result<(String, Option<String>), String> {
    let cluster = Cluster::decode(any.value.as_slice()).map_err(|e| format!("Cluster: {e}"))?;
    if cluster.cluster_type != 3 {
        return Ok((cluster.name, None));
    }
    let config = cluster
        .eds_cluster_config
        .ok_or_else(|| format!("EDS cluster {} has no eds_cluster_config", cluster.name))?;
    // An empty EDS service name defaults to the cluster name.
    let service = if config.service_name.is_empty() {
        cluster.name.clone()
    } else {
        config.service_name
    };
    Ok((cluster.name, Some(service)))
}

pub fn parse_listener(any: &Any, want: &str) -> Result<Option<RlsConfig>, String> {
    let listener = Listener::decode(any.value.as_slice()).map_err(|e| format!("Listener: {e}"))?;
    if listener.name != want {
        return Ok(None);
    }
    let hcm_any = listener
        .api_listener
        .and_then(|l| l.api_listener)
        .ok_or("listener has no api_listener")?;
    if hcm_any.type_url != HCM_TYPE {
        return Err(format!("unexpected api_listener type {}", hcm_any.type_url));
    }
    let hcm = HttpConnectionManager::decode(hcm_any.value.as_slice())
        .map_err(|e| format!("HttpConnectionManager: {e}"))?;
    let routes = hcm
        .route_config
        .ok_or("listener uses RDS; only an inline route_config is supported")?;
    for plugin in routes.cluster_specifier_plugins {
        let Some(cfg) = plugin.extension.and_then(|e| e.typed_config) else {
            continue;
        };
        if cfg.type_url != RLS_PLUGIN_TYPE {
            continue;
        }
        let spec = RouteLookupClusterSpecifier::decode(cfg.value.as_slice())
            .map_err(|e| format!("RouteLookupClusterSpecifier: {e}"))?;
        let c = spec
            .route_lookup_config
            .ok_or("RLS plugin without config")?;
        // gRPC caps max_age at 5 minutes; an absent max_age would otherwise mean a lookup per
        // call.
        let max_age = Some(duration_of(&c.max_age))
            .filter(|d| !d.is_zero())
            .unwrap_or(RLS_MAX_AGE_CAP)
            .min(RLS_MAX_AGE_CAP);
        return Ok(Some(RlsConfig {
            lookup_service: c.lookup_service,
            default_target: c.default_target,
            max_age,
            keybuilders: c.grpc_keybuilders,
        }));
    }
    Err("listener has no RLS cluster-specifier plugin".into())
}

/// Prefer IPv6 on capable hosts and otherwise use the first IPv4 address.
fn dial_address(endpoint: &EndpointMsg, ipv6: bool) -> Option<SocketAddr> {
    let addresses = std::iter::once(&endpoint.address)
        .chain(endpoint.additional_addresses.iter().map(|a| &a.address))
        .filter_map(socket_of);
    let mut ipv4 = None;
    for addr in addresses {
        if addr.is_ipv6() && ipv6 {
            return Some(addr);
        }
        if addr.is_ipv4() && ipv4.is_none() {
            ipv4 = Some(addr);
        }
    }
    ipv4
}

/// Only a healthy, dialable endpoint can displace a lower priority group.
pub fn parse_endpoints(cla: &ClusterLoadAssignment, ipv6: bool) -> Vec<SocketAddr> {
    let mut best = u32::MAX;
    let mut addresses = Vec::new();
    for locality in &cla.endpoints {
        if locality.priority > best {
            continue;
        }
        for lb in &locality.lb_endpoints {
            // UNKNOWN, HEALTHY and DEGRADED are eligible.
            if !matches!(lb.health_status, 0 | 1 | 5) {
                continue;
            }
            let Some(addr) = lb.endpoint.as_ref().and_then(|ep| dial_address(ep, ipv6)) else {
                continue;
            };
            if locality.priority < best {
                addresses.clear();
                best = locality.priority;
            }
            addresses.push(addr);
        }
    }
    addresses
}
