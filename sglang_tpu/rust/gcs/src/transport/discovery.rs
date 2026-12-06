//! DirectPath FastPusher endpoint inventory.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};

// ============================================================================
// DirectPath endpoints supported by this direct-to-FastPusher connector
// ============================================================================

fn directpath_endpoints_from_proc_tcp(proc_tcp: &str) -> Vec<SocketAddr> {
    let mut addresses = Vec::new();
    for line in proc_tcp.lines().skip(1) {
        let mut columns = line.split_whitespace();
        let _slot = columns.next();
        let _local = columns.next();
        let Some(remote) = columns.next() else {
            continue;
        };
        if columns.next() != Some("01") {
            continue;
        } // TCP_ESTABLISHED
        let Some((hex_ip, hex_port)) = remote.split_once(':') else {
            continue;
        };
        if hex_ip.len() != 8 {
            continue;
        }
        let Ok(ip) = u32::from_str_radix(hex_ip, 16) else {
            continue;
        };
        let Ok(port) = u16::from_str_radix(hex_port, 16) else {
            continue;
        };
        if !(1000..20000).contains(&port) {
            continue;
        }
        let octets = ip.to_le_bytes();
        // Preserve the existing FastPusher inventory boundary. Generic GCS
        // frontend connections are not compatible direct data backends.
        if octets[0] == 34 && octets[1] == 126 && matches!(octets[2], 14 | 16) {
            let address = SocketAddr::new(IpAddr::V4(Ipv4Addr::from(octets)), port);
            if !addresses.contains(&address) {
                addresses.push(address);
            }
            if addresses.len() == 128 {
                break;
            }
        }
    }
    addresses
}

/// A bounded local FastPusher inventory from established connections.
/// Generic GCS xDS resources name routing frontends, not FastPushers. This
/// connector does not implement their route lookup/subchannel routing. An empty
/// inventory leaves client construction's existing TLS fallback in effect.
pub async fn discover_directpath_fastpushers(_token: &str, _vm_zone: &str) -> Vec<SocketAddr> {
    use std::io::Read as _;
    let mut proc_tcp = String::new();
    if let Ok(file) = std::fs::File::open("/proc/net/tcp") {
        let _ = file.take(1024 * 1024).read_to_string(&mut proc_tcp);
    }
    directpath_endpoints_from_proc_tcp(&proc_tcp)
}

#[cfg(test)]
mod tests {
    use super::*;
    // Root's valid generic EDS resource selected these two IPv4 frontends and
    // produced four structured redirects. Even active connections to them must
    // not be admitted as automatic direct data backends.
    const FRONTENDS: &str = "sl local_address rem_address st\n0: 00000000:0000 350A7E22:0D31 01\n1: 00000000:0000 350A7E22:0017 01\n";
    const FASTPUSHERS: &str =
        "2: 00000000:0000 010E7E22:10E1 01\n3: 00000000:0000 02107E22:10E2 01\n";

    #[test]
    fn generic_frontend_eds_is_not_selected_for_bidi() {
        let inventory = format!("{FRONTENDS}{FASTPUSHERS}");
        assert_eq!(
            directpath_endpoints_from_proc_tcp(&inventory),
            vec![
                "34.126.14.1:4321".parse::<SocketAddr>().unwrap(),
                "34.126.16.2:4322".parse().unwrap()
            ]
        );
    }
}
