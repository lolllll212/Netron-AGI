use std::sync::Mutex;
use std::time::Instant;

use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeccConfig {
    pub t_min: f32,
    pub t_warm: f32,
    pub t_max: f32,
    pub lambda_0: f32,
    pub gamma_0: f32,
    pub beta_prior: f32,
    pub c_floor: f32,
    pub c_max: f32,
    pub kappa_t: f32,
    pub tau: f32,
    pub alpha_cancel: f32,
    pub tau_floor: f32,
    pub rho_reopen: f32,
    pub eta_learn: f32,
    pub eta_cond: f32,
    pub lambda_elig: f32,
    pub theta_prune: f32,
    pub gamma_protect: f32,
    pub theta_cryst: f32,
    pub theta_shift: f32,
    pub couple_entanglement: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeccExportedEdge {
    pub src: u32,
    pub dst: u32,
    pub logit: f32,
    pub conductance: f32,
    pub importance: f32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct DeccRolloutStats {
    pub steps: u64,
    pub successes: u64,
    pub cancellations: u64,
    pub crystallizations: u64,
    pub shift_requests: u64,
    pub birth_requests: u64,
    pub mean_entropy: f64,
    pub max_abs_mean_z: f64,
    pub elapsed_us: f64,
}

#[repr(C)]
pub struct DeccGraphRaw {
    pub n_nodes: usize,
    pub n_edges: usize,
    pub edge_cap: usize,
    pub row_ptr: *mut u32,
    pub col_dst: *mut u32,
    pub logit: *mut f32,
    pub conductance: *mut f32,
    pub importance: *mut f32,
    pub eligibility: *mut f32,
    pub node_temp: *mut f32,
    pub node_entropy: *mut f32,
    pub node_last_cancelled: *mut i32,
    pub node_flags: *mut u32,
    pub scratch: *mut f32,
    pub scratch_cap: usize,
    pub cfg: DeccConfig,
}

extern "C" {
    fn netron_decc_default_config(cfg: *mut DeccConfig);
    fn netron_decc_init(
        g: *mut DeccGraphRaw,
        n_nodes: usize,
        n_edges: usize,
        row_ptr: *const u32,
        col_dst: *const u32,
        logit: *const f32,
        conductance: *const f32,
        importance: *const f32,
        eligibility: *const f32,
        node_temp: *const f32,
        cfg: *const DeccConfig,
    ) -> i32;
    fn netron_decc_free(g: *mut DeccGraphRaw);
    fn netron_decc_memory_bytes(g: *const DeccGraphRaw) -> usize;
    fn netron_decc_node_probs(
        g: *mut DeccGraphRaw,
        node: u32,
        trunc_err: f32,
        out_probs: *mut f32,
        out_h_norm: *mut f32,
    ) -> i32;
    fn netron_decc_step_batch(
        g: *mut DeccGraphRaw,
        batch_len: usize,
        nodes: *const u32,
        edge_offsets: *const u32,
        rewards: *const f32,
        surprises: *const f32,
        trunc_errs: *const f32,
        out_next_local: *mut u32,
        out_h_norm: *mut f32,
        out_flags: *mut u32,
    ) -> i32;
    fn netron_decc_rollout_episodes(
        g: *mut DeccGraphRaw,
        n_episodes: usize,
        nodes: *const u32,
        target_local_edges: *const u32,
        trunc_errs: *const f32,
        seed: u64,
        out_stats: *mut DeccRolloutStats,
    ) -> i32;
    fn netron_decc_consolidate_prune_export(
        g: *mut DeccGraphRaw,
        out_exported: *mut DeccExportedEdge,
        max_export: usize,
        out_exported_count: *mut usize,
    ) -> i32;
    fn netron_decc_upsert_edges(
        g: *mut DeccGraphRaw,
        count: usize,
        edges: *const DeccExportedEdge,
    ) -> i32;
}

struct DeccGraphInner {
    raw: DeccGraphRaw,
}

unsafe impl Send for DeccGraphInner {}

impl Drop for DeccGraphInner {
    fn drop(&mut self) {
        unsafe { netron_decc_free(&mut self.raw) };
    }
}

fn check_status(status: i32, context: &str) -> PyResult<()> {
    match status {
        0 => Ok(()),
        1 => Err(PyValueError::new_err(format!(
            "{context}: invalid arguments"
        ))),
        2 => Err(PyMemoryError::new_err(format!(
            "{context}: allocation failed"
        ))),
        other => Err(PyRuntimeError::new_err(format!(
            "{context}: failed ({other})"
        ))),
    }
}

fn parse_config(config: Option<&Bound<'_, PyDict>>) -> PyResult<DeccConfig> {
    let mut cfg = unsafe {
        let mut c = std::mem::MaybeUninit::<DeccConfig>::uninit();
        netron_decc_default_config(c.as_mut_ptr());
        c.assume_init()
    };
    let Some(dict) = config else {
        return Ok(cfg);
    };
    macro_rules! set_f32 {
        ($key:expr, $field:ident) => {
            if let Some(val) = dict.get_item($key)? {
                cfg.$field = val.extract::<f32>()?;
            }
        };
    }
    set_f32!("T_min", t_min);
    set_f32!("T_warm", t_warm);
    set_f32!("T_max", t_max);
    set_f32!("lambda_0", lambda_0);
    set_f32!("gamma_0", gamma_0);
    set_f32!("beta_prior", beta_prior);
    set_f32!("c_floor", c_floor);
    set_f32!("c_max", c_max);
    set_f32!("kappa_T", kappa_t);
    set_f32!("tau", tau);
    set_f32!("alpha_cancel", alpha_cancel);
    set_f32!("tau_floor", tau_floor);
    set_f32!("rho_reopen", rho_reopen);
    set_f32!("eta_learn", eta_learn);
    set_f32!("eta_cond", eta_cond);
    set_f32!("lambda_elig", lambda_elig);
    set_f32!("theta_prune", theta_prune);
    set_f32!("gamma_protect", gamma_protect);
    set_f32!("theta_cryst", theta_cryst);
    set_f32!("theta_shift", theta_shift);
    if let Some(val) = dict.get_item("couple_entanglement")? {
        let b: bool = val.extract()?;
        cfg.couple_entanglement = if b { 1 } else { 0 };
    }
    Ok(cfg)
}

#[pyclass]
pub struct DeccGraph {
    inner: Mutex<DeccGraphInner>,
}

#[pymethods]
impl DeccGraph {
    #[new]
    #[pyo3(signature = (row_ptr, col_dst, logit, conductance, importance=None, eligibility=None, node_temp=None, config=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        row_ptr: Vec<u32>,
        col_dst: Vec<u32>,
        logit: Vec<f32>,
        conductance: Vec<f32>,
        importance: Option<Vec<f32>>,
        eligibility: Option<Vec<f32>>,
        node_temp: Option<Vec<f32>>,
        config: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if row_ptr.is_empty() {
            return Err(PyValueError::new_err("row_ptr must have at least 1 entry"));
        }
        let n_nodes = row_ptr.len() - 1;
        let n_edges = col_dst.len();
        if logit.len() != n_edges || conductance.len() != n_edges {
            return Err(PyValueError::new_err(
                "col_dst, logit, and conductance must have the same length",
            ));
        }
        if let Some(ref imp) = importance {
            if imp.len() != n_edges {
                return Err(PyValueError::new_err("importance length mismatch"));
            }
        }
        if let Some(ref elig) = eligibility {
            if elig.len() != n_edges {
                return Err(PyValueError::new_err("eligibility length mismatch"));
            }
        }
        if let Some(ref temps) = node_temp {
            if temps.len() != n_nodes {
                return Err(PyValueError::new_err("node_temp length mismatch"));
            }
        }
        let cfg = parse_config(config)?;
        let mut raw = unsafe { std::mem::zeroed::<DeccGraphRaw>() };
        let st = unsafe {
            netron_decc_init(
                &mut raw,
                n_nodes,
                n_edges,
                row_ptr.as_ptr(),
                if n_edges > 0 {
                    col_dst.as_ptr()
                } else {
                    std::ptr::null()
                },
                if n_edges > 0 {
                    logit.as_ptr()
                } else {
                    std::ptr::null()
                },
                if n_edges > 0 {
                    conductance.as_ptr()
                } else {
                    std::ptr::null()
                },
                importance.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()),
                eligibility
                    .as_ref()
                    .map_or(std::ptr::null(), |v| v.as_ptr()),
                node_temp.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()),
                &cfg,
            )
        };
        check_status(st, "DeccGraph::new")?;
        Ok(Self {
            inner: Mutex::new(DeccGraphInner { raw }),
        })
    }

    #[getter]
    fn node_count(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
        Ok(guard.raw.n_nodes)
    }

    #[getter]
    fn edge_count(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
        Ok(guard.raw.n_edges)
    }

    fn memory_bytes(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
        Ok(unsafe { netron_decc_memory_bytes(&guard.raw) })
    }

    #[pyo3(signature = (node, trunc_err=0.0))]
    fn probs(&self, node: u32, trunc_err: f32) -> PyResult<(Vec<f32>, f32)> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
        if (node as usize) >= guard.raw.n_nodes {
            return Err(PyValueError::new_err("node index out of bounds"));
        }
        let (start, end) = unsafe {
            (
                *guard.raw.row_ptr.add(node as usize) as usize,
                *guard.raw.row_ptr.add(node as usize + 1) as usize,
            )
        };
        let deg = end - start;
        let mut out = vec![0.0f32; deg];
        let mut h = 0.0f32;
        let st = unsafe {
            netron_decc_node_probs(
                &mut guard.raw,
                node,
                trunc_err,
                if deg > 0 {
                    out.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                &mut h,
            )
        };
        check_status(st, "DeccGraph::probs")?;
        Ok((out, h))
    }

    fn step_batch(
        &self,
        py: Python<'_>,
        nodes: Vec<u32>,
        edge_offsets: Vec<u32>,
        rewards: Vec<f32>,
        surprises: Vec<f32>,
        trunc_errs: Vec<f32>,
    ) -> PyResult<Vec<(u32, f32, u32)>> {
        let n = nodes.len();
        if edge_offsets.len() != n
            || rewards.len() != n
            || surprises.len() != n
            || trunc_errs.len() != n
        {
            return Err(PyValueError::new_err(
                "batch arrays must have identical lengths",
            ));
        }
        let mut next_local = vec![0u32; n];
        let mut h_norm = vec![0.0f32; n];
        let mut flags = vec![0u32; n];
        let st = py.allow_threads(|| -> PyResult<i32> {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
            Ok(unsafe {
                netron_decc_step_batch(
                    &mut guard.raw,
                    n,
                    nodes.as_ptr(),
                    edge_offsets.as_ptr(),
                    rewards.as_ptr(),
                    surprises.as_ptr(),
                    trunc_errs.as_ptr(),
                    next_local.as_mut_ptr(),
                    h_norm.as_mut_ptr(),
                    flags.as_mut_ptr(),
                )
            })
        })?;
        check_status(st, "DeccGraph::step_batch")?;
        Ok((0..n)
            .map(|i| (next_local[i], h_norm[i], flags[i]))
            .collect())
    }

    #[pyo3(signature = (nodes, target_local_edges, trunc_errs, seed=17))]
    fn rollout_episodes(
        &self,
        py: Python<'_>,
        nodes: Vec<u32>,
        target_local_edges: Vec<u32>,
        trunc_errs: Vec<f32>,
        seed: u64,
    ) -> PyResult<Py<PyDict>> {
        let n = nodes.len();
        if target_local_edges.len() != n || trunc_errs.len() != n {
            return Err(PyValueError::new_err(
                "rollout arrays must have identical lengths",
            ));
        }
        let (st, stats) = py.allow_threads(|| -> PyResult<(i32, DeccRolloutStats)> {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
            let mut stats = DeccRolloutStats::default();
            let started = Instant::now();
            let st = unsafe {
                netron_decc_rollout_episodes(
                    &mut guard.raw,
                    n,
                    nodes.as_ptr(),
                    target_local_edges.as_ptr(),
                    trunc_errs.as_ptr(),
                    seed,
                    &mut stats,
                )
            };
            stats.elapsed_us = started.elapsed().as_secs_f64() * 1_000_000.0;
            Ok((st, stats))
        })?;
        check_status(st, "DeccGraph::rollout_episodes")?;
        let out = PyDict::new(py);
        out.set_item("steps", stats.steps)?;
        out.set_item("successes", stats.successes)?;
        out.set_item("cancellations", stats.cancellations)?;
        out.set_item("crystallizations", stats.crystallizations)?;
        out.set_item("shift_requests", stats.shift_requests)?;
        out.set_item("birth_requests", stats.birth_requests)?;
        out.set_item("mean_entropy", stats.mean_entropy)?;
        out.set_item("max_abs_mean_z", stats.max_abs_mean_z)?;
        out.set_item("elapsed_us", stats.elapsed_us)?;
        Ok(out.unbind())
    }

    fn consolidate_prune_export(&self, py: Python<'_>) -> PyResult<Vec<(u32, u32, f32, f32, f32)>> {
        let (st, exported) = py.allow_threads(|| -> PyResult<(i32, Vec<DeccExportedEdge>)> {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
            let max_exp = guard.raw.n_edges.max(1);
            let mut buf = vec![
                DeccExportedEdge {
                    src: 0,
                    dst: 0,
                    logit: 0.0,
                    conductance: 0.0,
                    importance: 0.0
                };
                max_exp
            ];
            let mut count = 0usize;
            let st = unsafe {
                netron_decc_consolidate_prune_export(
                    &mut guard.raw,
                    buf.as_mut_ptr(),
                    max_exp,
                    &mut count,
                )
            };
            buf.truncate(count);
            Ok((st, buf))
        })?;
        check_status(st, "DeccGraph::consolidate_prune_export")?;
        Ok(exported
            .into_iter()
            .map(|e| (e.src, e.dst, e.logit, e.conductance, e.importance))
            .collect())
    }

    fn upsert_edges(&self, py: Python<'_>, edges: Vec<(u32, u32, f32, f32, f32)>) -> PyResult<()> {
        let raw_edges: Vec<DeccExportedEdge> = edges
            .into_iter()
            .map(
                |(src, dst, logit, conductance, importance)| DeccExportedEdge {
                    src,
                    dst,
                    logit,
                    conductance,
                    importance,
                },
            )
            .collect();
        let st = py.allow_threads(|| -> PyResult<i32> {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
            Ok(unsafe {
                netron_decc_upsert_edges(
                    &mut guard.raw,
                    raw_edges.len(),
                    if raw_edges.is_empty() {
                        std::ptr::null()
                    } else {
                        raw_edges.as_ptr()
                    },
                )
            })
        })?;
        check_status(st, "DeccGraph::upsert_edges")
    }

    fn node_state(&self, py: Python<'_>, node: u32) -> PyResult<Py<PyDict>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
        if (node as usize) >= guard.raw.n_nodes {
            return Err(PyValueError::new_err("node index out of bounds"));
        }
        let idx = node as usize;
        unsafe {
            let start = *guard.raw.row_ptr.add(idx) as usize;
            let end = *guard.raw.row_ptr.add(idx + 1) as usize;
            let len = end - start;
            let out = PyDict::new(py);
            out.set_item("temp", *guard.raw.node_temp.add(idx))?;
            out.set_item("entropy", *guard.raw.node_entropy.add(idx))?;
            out.set_item("last_cancelled", *guard.raw.node_last_cancelled.add(idx))?;
            out.set_item("flags", *guard.raw.node_flags.add(idx))?;
            out.set_item(
                "col_dst",
                std::slice::from_raw_parts(guard.raw.col_dst.add(start), len).to_vec(),
            )?;
            out.set_item(
                "logit",
                std::slice::from_raw_parts(guard.raw.logit.add(start), len).to_vec(),
            )?;
            out.set_item(
                "conductance",
                std::slice::from_raw_parts(guard.raw.conductance.add(start), len).to_vec(),
            )?;
            out.set_item(
                "importance",
                std::slice::from_raw_parts(guard.raw.importance.add(start), len).to_vec(),
            )?;
            out.set_item(
                "eligibility",
                std::slice::from_raw_parts(guard.raw.eligibility.add(start), len).to_vec(),
            )?;
            Ok(out.unbind())
        }
    }

    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("DeccGraph lock poisoned"))?;
        let n_nodes = guard.raw.n_nodes;
        let n_edges = guard.raw.n_edges;
        unsafe {
            let out = PyDict::new(py);
            out.set_item(
                "row_ptr",
                std::slice::from_raw_parts(guard.raw.row_ptr, n_nodes + 1).to_vec(),
            )?;
            out.set_item(
                "col_dst",
                std::slice::from_raw_parts(guard.raw.col_dst, n_edges).to_vec(),
            )?;
            out.set_item(
                "logit",
                std::slice::from_raw_parts(guard.raw.logit, n_edges).to_vec(),
            )?;
            out.set_item(
                "conductance",
                std::slice::from_raw_parts(guard.raw.conductance, n_edges).to_vec(),
            )?;
            out.set_item(
                "importance",
                std::slice::from_raw_parts(guard.raw.importance, n_edges).to_vec(),
            )?;
            out.set_item(
                "eligibility",
                std::slice::from_raw_parts(guard.raw.eligibility, n_edges).to_vec(),
            )?;
            out.set_item(
                "node_temp",
                std::slice::from_raw_parts(guard.raw.node_temp, n_nodes).to_vec(),
            )?;
            out.set_item(
                "node_entropy",
                std::slice::from_raw_parts(guard.raw.node_entropy, n_nodes).to_vec(),
            )?;
            out.set_item(
                "node_last_cancelled",
                std::slice::from_raw_parts(guard.raw.node_last_cancelled, n_nodes).to_vec(),
            )?;
            out.set_item(
                "node_flags",
                std::slice::from_raw_parts(guard.raw.node_flags, n_nodes).to_vec(),
            )?;
            Ok(out.unbind())
        }
    }
}
