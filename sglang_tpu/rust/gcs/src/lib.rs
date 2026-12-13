// `sglang_gcs_client` exposes the native GCS v2 client to HiCache through PyO3.

mod client;
mod messages;
mod transport;
mod wire;

pub use client::{GcsClient, PageGroup};

// pyo3 0.22's macro expansion converts a PyErr into itself for `&str` arguments.
#[cfg(feature = "python")]
#[allow(clippy::useless_conversion)]
mod py_bindings;
