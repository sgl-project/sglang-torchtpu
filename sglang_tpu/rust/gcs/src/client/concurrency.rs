//! Submit batch jobs lazily and collect their results in input order.

use std::future::Future;

use tokio::task::JoinSet;

pub(super) struct BatchResult<T> {
    /// Each job's value in input order; `None` when it failed.
    pub(super) values: Vec<Option<T>>,
    /// Jobs that returned an error or failed to join.
    pub(super) failures: usize,
    pub(super) first_error: Option<String>,
}

/// Keep at most `concurrency` tasks in the set, including completed tasks awaiting collection.
/// Drain the set before returning so no job can still access caller-owned buffers.
pub(super) async fn run_concurrently<T, F>(
    concurrency: usize,
    jobs: impl IntoIterator<Item = F>,
) -> BatchResult<T>
where
    T: Send + 'static,
    F: Future<Output = Result<T, String>> + Send + 'static,
{
    assert!(concurrency > 0);
    let mut jobs = jobs.into_iter().enumerate();
    let mut tasks = JoinSet::new();
    let mut result = BatchResult {
        values: Vec::with_capacity(jobs.size_hint().0),
        failures: 0,
        first_error: None,
    };
    loop {
        for (idx, job) in jobs.by_ref().take(concurrency - tasks.len()) {
            result.values.push(None);
            tasks.spawn(async move { (idx, job.await) });
        }
        let Some(res) = tasks.join_next().await else {
            break;
        };
        let error = match res {
            Ok((idx, Ok(value))) => {
                result.values[idx] = Some(value);
                continue;
            }
            Ok((_, Err(error))) => error,
            Err(error) => format!("batch task failed: {error}"),
        };
        result.failures += 1;
        result.first_error.get_or_insert(error);
    }
    result
}

impl BatchResult<()> {
    /// Read and write callers need the same ordered mask and failure accounting.
    pub(super) fn success_mask(
        self,
        operation: &str,
        failures: &std::sync::atomic::AtomicU64,
    ) -> Vec<bool> {
        if let Some(error) = self.first_error {
            failures.fetch_add(self.failures as u64, std::sync::atomic::Ordering::Relaxed);
            eprintln!("GCS {operation} failed (first error of this batch): {error}");
        }
        self.values.into_iter().map(|v| v.is_some()).collect()
    }
}
