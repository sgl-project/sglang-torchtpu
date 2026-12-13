use super::*;
use tonic::transport::Endpoint;

fn lazy_channel() -> Channel {
    Endpoint::from_static("http://127.0.0.1:1").connect_lazy()
}

#[tokio::test]
async fn each_operation_uses_only_its_route_and_keeps_its_header_during_refresh() {
    use super::super::discovery::Route;
    let pool = DirectPathPool::fixed(vec![lazy_channel(), lazy_channel()]);
    let read = "127.0.0.1:1".parse().unwrap();
    let write = "127.0.0.1:2".parse().unwrap();
    pool.slots[1].install(BackendChannel {
        addr: write,
        channel: lazy_channel(),
    });
    *pool.routes.write().unwrap() = Routes {
        read: Route {
            endpoints: HashSet::from([read]),
            header: Some("read".parse().unwrap()),
        },
        write: Route {
            endpoints: HashSet::from([write]),
            header: Some("write".parse().unwrap()),
        },
    };
    let empty = DirectPathPool::new(2);
    assert_eq!(
        empty.dial_plan(&pool.routes.read().unwrap()),
        vec![(0, read), (1, write)]
    );
    let held = pool.pick(Operation::Read).unwrap();
    assert_eq!(held.guard.index(), 0);
    let writer = pool.pick(Operation::Write).unwrap();
    assert_eq!(writer.guard.index(), 1);
    assert_eq!(writer.header.as_ref().unwrap(), "write");
    pool.routes.write().unwrap().read = Route::default();
    assert!(pool.pick(Operation::Read).is_none());
    assert!(pool.pick(Operation::Write).is_some());
    let mut req = tonic::Request::new(());
    held.apply_metadata(&mut req);
    assert_eq!(req.metadata().get("x-google-rls-data").unwrap(), "read");
}

#[tokio::test]
async fn a_failed_slot_leaves_rotation_so_reads_use_tls() {
    let pool = DirectPathPool::fixed(vec![lazy_channel()]);
    let channel = pool.pick(Operation::Read).expect("healthy slot is picked");
    pool.mark_failed(channel.guard.index(), channel.guard.generation());
    drop(channel);
    assert!(pool.pick(Operation::Read).is_none());
    assert_eq!(pool.counters.tls_fallback_picks.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn only_transport_unknown_errors_cool_down_a_channel() {
    let pool = DirectPathPool::fixed(vec![lazy_channel()]);
    let channel = pool.pick(Operation::Read).unwrap();
    channel.report_failure(&tonic::Status::unknown("server error"));
    assert!(pool.pick(Operation::Read).is_some());
    let reset = std::io::Error::from(std::io::ErrorKind::ConnectionReset);
    let status = tonic::Status::from_error(Box::new(reset));
    assert_eq!(status.code(), tonic::Code::Unknown);
    channel.report_failure(&status);
    assert!(pool.pick(Operation::Read).is_none());
}

#[tokio::test]
async fn a_failure_of_a_replaced_channel_is_ignored() {
    let pool = DirectPathPool::fixed(vec![lazy_channel()]);
    let channel = pool.pick(Operation::Read).unwrap();
    pool.slots[0].generation.fetch_add(1, Ordering::Relaxed);
    pool.mark_failed(channel.guard.index(), channel.guard.generation());
    assert!(pool.pick(Operation::Read).is_some());
}

#[tokio::test]
async fn one_failure_keeps_the_channel_two_replace_it() {
    let pool = DirectPathPool::fixed(vec![lazy_channel()]);
    let channel = pool.pick(Operation::Read).unwrap();
    pool.mark_failed(0, channel.guard.generation());
    pool.evict(&pool.routes.read().unwrap());
    assert_eq!(pool.live(), 1);
    assert!(
        pool.pick(Operation::Read).is_some(),
        "a lone failure rejoins the rotation"
    );
    pool.mark_failed(0, channel.guard.generation());
    pool.mark_failed(0, channel.guard.generation());
    pool.evict(&pool.routes.read().unwrap());
    assert_eq!(pool.live(), 0);
}

#[tokio::test]
async fn a_failure_in_two_consecutive_periods_replaces_the_channel() {
    let pool = DirectPathPool::fixed(vec![lazy_channel()]);
    let same: SocketAddr = "127.0.0.1:1".parse().unwrap();
    let channel = pool.pick(Operation::Read).unwrap();
    pool.mark_failed(0, channel.guard.generation());
    pool.evict(&pool.routes.read().unwrap());
    assert_eq!(pool.live(), 1);
    pool.mark_failed(0, channel.guard.generation());
    pool.evict(&pool.routes.read().unwrap());
    assert_eq!(pool.live(), 0);
    assert!(pool.is_avoided(&same));
    // A quiet period in between forgives the first failure.
    let pool = DirectPathPool::fixed(vec![lazy_channel()]);
    let channel = pool.pick(Operation::Read).unwrap();
    pool.mark_failed(0, channel.guard.generation());
    pool.evict(&pool.routes.read().unwrap());
    pool.evict(&pool.routes.read().unwrap());
    pool.mark_failed(0, channel.guard.generation());
    pool.evict(&pool.routes.read().unwrap());
    assert_eq!(pool.live(), 1);
}

#[tokio::test]
async fn default_routes_stop_using_existing_channels() {
    let pool = DirectPathPool::fixed(vec![lazy_channel()]);
    pool.reconcile(&Dialer::new(), Routes::default()).await;
    assert_eq!(pool.live(), 0);
    assert!(pool.pick(Operation::Read).is_none());
}

#[tokio::test]
async fn a_backend_missing_twice_in_a_row_is_evicted_and_a_failed_dial_is_counted() {
    let pool = DirectPathPool::fixed(vec![lazy_channel()]);
    let other: SocketAddr = "127.0.0.1:2".parse().unwrap();
    let dialer = Dialer::new();
    let routes = || {
        let mut routes = Routes::default();
        routes.read.endpoints.insert(other);
        routes
    };
    // Stop picking a removed endpoint immediately but wait a second round to evict it.
    pool.reconcile(&dialer, routes()).await;
    assert!(pool.slots[0].chan.read().unwrap().is_some());
    assert!(pool.pick(Operation::Read).is_none());
    pool.reconcile(&dialer, routes()).await;
    // No ALTS peer listens there, so the replacement dial fails and the slot stays empty (TLS).
    assert_eq!(pool.counters.dials_failed.load(Ordering::Relaxed), 1);
    assert_eq!(pool.live(), 0);
    assert!(pool.pick(Operation::Read).is_none());
}
