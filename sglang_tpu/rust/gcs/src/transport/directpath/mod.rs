//! Resolve storage routes and maintain the corresponding ALTS channels.
mod dialer;
mod discovery;
mod pool;
mod route_lookup;
mod xds;

use super::GceMetadataProvider;
use dialer::Dialer;
pub(super) use discovery::discovery_source;
pub(super) use pool::DirectPathPool;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinSet;

const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(30);

pub(super) async fn connect(
    tokens: &GceMetadataProvider,
    bucket: &str,
    appendable: bool,
    count: usize,
) -> (Arc<DirectPathPool>, JoinSet<()>) {
    let pool = Arc::new(DirectPathPool::new(count));
    let mut tasks = JoinSet::new();
    if let Some(source) = discovery_source(tokens, bucket, appendable).await {
        let dialer = Dialer::new();
        let (ready, initial) = tokio::sync::oneshot::channel();
        let worker = pool.clone();
        tasks.spawn(async move {
            worker.refresh(&source, &dialer).await;
            let _ = ready.send(());
            worker.run_refresh(source, dialer).await;
        });
        if tokio::time::timeout(DISCOVERY_TIMEOUT, initial)
            .await
            .is_err()
        {
            eprintln!("GCS DirectPath: discovery exceeded {DISCOVERY_TIMEOUT:?}, continuing in the background");
        }
    }
    (pool, tasks)
}
