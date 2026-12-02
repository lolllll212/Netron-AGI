//! Short-lived parallel parser/index and BM25 kernels. No mapped files/readers.
mod ast_index;
mod cache;
mod fts_index;
mod import_graph;

use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (root, incremental=false))]
pub fn reposearch_index_repo(py: Python<'_>, root: String, incremental: bool) -> PyResult<String> {
    py.allow_threads(move || cache::index(&root, incremental))
        .map_err(|error| PyOSError::new_err(error.to_string()))
}

#[pyfunction]
pub fn reposearch_bm25(py: Python<'_>, documents: String, terms: Vec<String>) -> PyResult<String> {
    py.allow_threads(move || fts_index::rank(&documents, &terms))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}
