use super::{GcsClient, PageGroup};
use crate::messages::ListedObject;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::BTreeMap;

#[pyclass(name = "GcsClient")]
pub struct PyGcsClient {
    client: GcsClient,
}

#[pymethods]
impl PyGcsClient {
    // Let the plugin reject older wheels before GC tries to unpack a listing.
    #[classattr]
    const LIST_ENTRY_FIELDS: (&'static str, &'static str, &'static str) =
        ("name", "size", "create_time_us");

    #[new]
    // The Python client factory sets the channel count.
    #[pyo3(signature = (bucket, num_channels, *, appendable))]
    fn new(py: Python<'_>, bucket: &str, num_channels: usize, appendable: bool) -> PyResult<Self> {
        let client = py
            .allow_threads(move || GcsClient::new(bucket, num_channels, appendable))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { client })
    }

    fn batch_exists(&self, py: Python<'_>, keys: Vec<String>) -> Vec<Option<bool>> {
        py.allow_threads(move || self.client.batch_exists(keys))
    }

    /// The immutable Python bytes stay alive until the synchronous write returns.
    fn put_bytes(&self, py: Python<'_>, key: String, data: &[u8]) -> bool {
        self.batch_write_from_ptrs(
            py,
            vec![key],
            vec![data.as_ptr() as usize],
            vec![data.len()],
        )[0]
    }

    /// Fill a private Python buffer and expose it only after a successful exact-size read.
    fn get_bytes<'py>(
        &self,
        py: Python<'py>,
        key: String,
        size: usize,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let mut success = false;
        let data = PyBytes::new_bound_with(py, size, |buf| {
            success = self.batch_read_into_ptrs(
                py,
                vec![key],
                vec![buf.as_mut_ptr() as usize],
                vec![size],
            )[0];
            Ok(())
        })?;
        Ok(success.then_some(data))
    }

    fn batch_read_into_ptrs(
        &self,
        py: Python<'_>,
        keys: Vec<String>,
        dst_ptrs: Vec<usize>,
        sizes: Vec<usize>,
    ) -> Vec<bool> {
        // SAFETY: the Python caller owns the buffers for the call (see the README contract).
        py.allow_threads(move || unsafe { self.client.batch_read_into_ptrs(keys, dst_ptrs, sizes) })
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
        // SAFETY: the caller upholds the contract above.
        py.allow_threads(move || unsafe {
            self.client
                .batch_read_into_pages(keys, page_ids, bases, sizes, num_blocks)
        })
    }

    /// Reads a flat key list into successive groups of caller-owned host pages.
    fn batch_read_into_page_groups(
        &self,
        py: Python<'_>,
        keys: Vec<String>,
        groups: Vec<PageGroup>,
    ) -> Vec<bool> {
        // SAFETY: the caller exclusively owns all destination pages until this returns.
        py.allow_threads(move || unsafe { self.client.batch_read_into_page_groups(keys, groups) })
    }

    fn batch_write_from_ptrs(
        &self,
        py: Python<'_>,
        keys: Vec<String>,
        src_ptrs: Vec<usize>,
        sizes: Vec<usize>,
    ) -> Vec<bool> {
        // SAFETY: the Python caller keeps the source buffers alive and unmodified for the call.
        py.allow_threads(move || unsafe {
            self.client.batch_write_from_ptrs(keys, src_ptrs, sizes)
        })
    }

    /// `(deleted, first_error)`; an object that is already gone counts as deleted.
    fn batch_delete(&self, py: Python<'_>, keys: Vec<String>) -> (usize, Option<String>) {
        py.allow_threads(move || self.client.batch_delete(keys))
    }

    /// `(name, size, create_time_us)` for every live object under `prefix`.
    fn list_objects(&self, py: Python<'_>, prefix: &str) -> PyResult<Vec<ListedObject>> {
        py.allow_threads(move || self.client.list_objects(prefix))
            .map_err(PyRuntimeError::new_err)
    }

    /// Return (objects, next_token). Pass the token with the same prefix until it is None.
    #[pyo3(signature = (prefix, page_token=None))]
    fn list_objects_page(
        &self,
        py: Python<'_>,
        prefix: String,
        page_token: Option<String>,
    ) -> PyResult<(Vec<ListedObject>, Option<String>)> {
        py.allow_threads(move || {
            self.client
                .list_objects_page(&prefix, page_token.as_deref())
        })
        .map(|page| (page.objects, page.next_page_token))
        .map_err(PyRuntimeError::new_err)
    }

    /// True when this call created the empty object, False when it already existed.
    fn create_if_absent(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        py.allow_threads(move || self.client.create_if_absent(key))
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
