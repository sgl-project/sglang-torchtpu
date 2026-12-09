// `sglang_gcs_client`: native GCS v2 client for the SGLang HiCache L3 KV backend,
// with PyO3 bindings.

mod client;
mod transport;
mod wire;

pub use client::GcsClient;

// ============================================================================
// PyO3 Python Extension (`import sglang_gcs_client`)
// ============================================================================

// pyo3 0.22's macro expansion converts a PyErr into itself for `&str` arguments.
#[cfg(feature = "python")]
#[allow(clippy::useless_conversion)]
mod py_bindings {
    use super::*;
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::prelude::*;
    use std::collections::BTreeMap;

    #[pyclass(name = "GcsClient")]
    pub struct PyGcsClient {
        client: GcsClient,
    }

    #[pymethods]
    impl PyGcsClient {
        #[new]
        // `num_channels` has no default here: the Python side owns it (`HiCacheGCS` passes the measured 32).
        fn new(py: Python<'_>, bucket: &str, num_channels: usize) -> PyResult<Self> {
            let bkt = bucket.to_string();
            let client = py
                .allow_threads(move || GcsClient::new(&bkt, num_channels))
                .map_err(PyRuntimeError::new_err)?;
            Ok(Self { client })
        }

        fn batch_exists(&self, py: Python<'_>, keys: Vec<String>) -> Vec<bool> {
            let c = self.client.clone();
            py.allow_threads(move || c.batch_exists(keys))
        }

        fn batch_read_into_ptrs(
            &self,
            py: Python<'_>,
            keys: Vec<String>,
            dst_ptrs: Vec<usize>,
            sizes: Vec<usize>,
        ) -> Vec<bool> {
            let c = self.client.clone();
            // SAFETY: the Python caller owns the buffers for the call (see the README contract).
            py.allow_threads(move || unsafe { c.batch_read_into_ptrs(keys, dst_ptrs, sizes) })
        }

        /// Reads into raw addresses: the caller must keep the `bases` allocations alive and
        /// own the listed pages exclusively until this returns, and must not use a page
        /// whose flag is false. See `GcsClient::batch_read_into_pages`.
        fn batch_read_into_pages(
            &self,
            py: Python<'_>,
            keys: Vec<String>,
            page_ids: Vec<usize>,
            bases: Vec<usize>,
            sizes: Vec<usize>,
            num_blocks: usize,
        ) -> Vec<bool> {
            let c = self.client.clone();
            // SAFETY: the caller upholds the contract above.
            py.allow_threads(move || unsafe {
                c.batch_read_into_pages(keys, page_ids, bases, sizes, num_blocks)
            })
        }

        fn batch_write_from_ptrs(
            &self,
            py: Python<'_>,
            keys: Vec<String>,
            src_ptrs: Vec<usize>,
            sizes: Vec<usize>,
        ) -> Vec<bool> {
            let c = self.client.clone();
            // SAFETY: the Python caller keeps the source buffers alive and unmodified for the call.
            py.allow_threads(move || unsafe { c.batch_write_from_ptrs(keys, src_ptrs, sizes) })
        }

        fn batch_delete(&self, py: Python<'_>, keys: Vec<String>) -> usize {
            let c = self.client.clone();
            py.allow_threads(move || c.runtime.block_on(c.batch_delete_async(keys)))
        }

        #[pyo3(signature = (prefix = ""))]
        fn list_objects(&self, py: Python<'_>, prefix: &str) -> PyResult<Vec<String>> {
            let p = prefix.to_string();
            let c = self.client.clone();
            py.allow_threads(move || c.runtime.block_on(c.list_objects_async(&p)))
                .map(|objs| objs.into_iter().map(|o| o.name).collect())
                .map_err(PyRuntimeError::new_err)
        }

        /// `(name, size)` for every live object under `prefix`.
        #[pyo3(signature = (prefix = ""))]
        fn list_object_sizes(&self, py: Python<'_>, prefix: &str) -> PyResult<Vec<(String, u64)>> {
            let p = prefix.to_string();
            let c = self.client.clone();
            py.allow_threads(move || c.runtime.block_on(c.list_objects_async(&p)))
                .map(|objs| objs.into_iter().map(|o| (o.name, o.size)).collect())
                .map_err(PyRuntimeError::new_err)
        }

        /// Immediate subdirectories of `prefix` (names end with `/`).
        fn list_dirs(&self, py: Python<'_>, prefix: &str) -> PyResult<Vec<String>> {
            let p = prefix.to_string();
            let c = self.client.clone();
            py.allow_threads(move || c.runtime.block_on(c.list_dirs_async(&p)))
                .map_err(PyRuntimeError::new_err)
        }

        /// True when this call created the empty object, False when it already existed.
        fn create_if_absent(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
            let k = key.to_string();
            let c = self.client.clone();
            py.allow_threads(move || c.runtime.block_on(c.create_if_absent_async(&k)))
                .map_err(PyRuntimeError::new_err)
        }

        fn stats(&self) -> BTreeMap<String, u64> {
            self.client.stats()
        }
    }

    #[pymodule]
    pub fn sglang_gcs_client(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyGcsClient>()?;
        Ok(())
    }
}
