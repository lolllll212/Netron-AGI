use std::ffi::{CStr, CString};
use std::os::raw::c_char;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

extern "C" {
    fn netron_wp_interval_arith(
        op: *const c_char,
        left_lo: f64,
        left_hi: f64,
        right_lo: f64,
        right_hi: f64,
        out_lo: *mut f64,
        out_hi: *mut f64,
        out_bottom: *mut i32,
    ) -> i32;
    fn netron_wp_div_guard(divisor_lo: f64, divisor_hi: f64) -> i32;
    fn netron_wp_index_guard(index_lo: f64, index_hi: f64, length: i64) -> i32;
    fn netron_wp_none_guard(definitely_none: i32, possibly_none: i32) -> i32;
    fn netron_wp_commit_guard(
        status: i32,
        proved: usize,
        refuted: usize,
        unknown: usize,
        v6_validated: i32,
    ) -> i32;
    fn netron_wp_obligation_digest(
        kind: *const c_char,
        subject: *const c_char,
        detail: *const c_char,
        status: i32,
        out: *mut c_char,
    );
}

fn c_string(value: &str) -> PyResult<CString> {
    CString::new(value).map_err(|_| PyValueError::new_err("string contains a NUL byte"))
}

/// Outward-rounded interval arithmetic over the C99 kernel.
#[pyfunction]
pub fn wp_interval_arith(
    op: &str,
    left_lo: f64,
    left_hi: f64,
    right_lo: f64,
    right_hi: f64,
) -> PyResult<(f64, f64, bool)> {
    let op = c_string(op)?;
    let mut out_lo = 0.0f64;
    let mut out_hi = 0.0f64;
    let mut bottom = 0i32;
    let status = unsafe {
        netron_wp_interval_arith(
            op.as_ptr(),
            left_lo,
            left_hi,
            right_lo,
            right_hi,
            &mut out_lo,
            &mut out_hi,
            &mut bottom,
        )
    };
    if status != 0 {
        return Err(PyValueError::new_err(
            "native interval kernel rejected the operation",
        ));
    }
    Ok((out_lo, out_hi, bottom != 0))
}

#[pyfunction]
pub fn wp_div_guard(divisor_lo: f64, divisor_hi: f64) -> i32 {
    unsafe { netron_wp_div_guard(divisor_lo, divisor_hi) }
}

#[pyfunction]
pub fn wp_index_guard(index_lo: f64, index_hi: f64, length: i64) -> i32 {
    unsafe { netron_wp_index_guard(index_lo, index_hi, length) }
}

#[pyfunction]
pub fn wp_none_guard(definitely_none: bool, possibly_none: bool) -> i32 {
    unsafe {
        netron_wp_none_guard(
            if definitely_none { 1 } else { 0 },
            if possibly_none { 1 } else { 0 },
        )
    }
}

#[pyfunction]
pub fn wp_commit_guard(
    status: i32,
    proved: usize,
    refuted: usize,
    unknown: usize,
    v6_validated: bool,
) -> bool {
    unsafe {
        netron_wp_commit_guard(
            status,
            proved,
            refuted,
            unknown,
            if v6_validated { 1 } else { 0 },
        ) != 0
    }
}

#[pyfunction]
pub fn wp_obligation_digest(
    kind: &str,
    subject: &str,
    detail: &str,
    status: i32,
) -> PyResult<String> {
    let kind = c_string(kind)?;
    let subject = c_string(subject)?;
    let detail = c_string(detail)?;
    let mut out = [0i8; 65];
    unsafe {
        netron_wp_obligation_digest(
            kind.as_ptr(),
            subject.as_ptr(),
            detail.as_ptr(),
            status,
            out.as_mut_ptr(),
        );
    }
    Ok(unsafe { CStr::from_ptr(out.as_ptr()) }
        .to_string_lossy()
        .into_owned())
}
