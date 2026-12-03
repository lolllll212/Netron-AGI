# Native Phase 2: projected Jacobi SVD

The bounded-chi hot path constructs a randomized Gram sketch, obtains a QR basis,
and decomposes its projection. The projection has at most `chi + oversampling`
rows or columns (default oversampling 8). `chi` is clamped to the smaller input
dimension; empty inputs retain the existing empty schema. Spectrum energy drives
entropy, truncation cost and volume-law classification.

Only the projection's `np.linalg.svd(..., full_matrices=False)` calls now dispatch
through `_native.thin_svd`. Sketch RNG, power iterations, QR, rank clamping,
metadata, return schemas, and score formulas stay unchanged. Classical SVD is
intentionally unchanged: its basis is used for clustering and signs/degenerate
subspace rotations can change discrete memberships. This change does not claim
bitwise vector equivalence or universal native speedup.

`_native.svd_truncate(matrix, chi)` returns thin U, singular values, Vt and the
fraction of squared spectrum energy discarded. The C99 kernel scales its input,
uses deterministic one-sided cyclic Jacobi rotations, explicitly sorts descending
values, and completes null columns orthonormally. Wide matrices are transposed
internally and their factors exchanged. No BLAS/LAPACK is needed by the native
kernel (the unchanged NumPy fallback may use NumPy's bundled numerical libraries).
This is a thin full decomposition internally followed by truncation, not a
matrix-free rank-chi solver: workspace is O(m*n + min(m,n)^2). It is targeted at
small projected dimensions, not unlimited dense input. Nonconvergence has an
explicit status and the Python seam falls back to NumPy. Old Phase-1 extensions
without the new symbol also fall back automatically.

Rust validates shape products, finite input, chi and allocation bounds, owns all
buffers and releases the GIL around C execution. The Python wrapper validates its
input independently. Thin U/V vectors can differ in sign or rotate in degenerate
subspaces: tests compare spectra, reconstruction and orthogonality, not raw signs.
Top-chi reconstructions need not be unique if chi cuts a degenerate singular group.

## Validation commands

```sh
maturin develop --release -m native/netron_native/Cargo.toml
cargo fmt --manifest-path native/netron_native/Cargo.toml -- --check
python -m pytest tests/test_native_parity.py tests/test_bounded_chi_backend.py
python tools/time_native_svd.py
python -m early_agi.bench --output /tmp/offline-parity-report.json
python benchmarks/structural-cleanup/check_parity.py /tmp/offline-parity-report.json
```

Timing includes Python-list conversion and the PyO3 boundary. Small projections
can be slower than optimized NumPy/LAPACK; measure before making performance
claims. A separate C sanitizer job covers standalone C reconstruction, null/rank
cases, rectangular shapes, sorting, truncation, and invalid inputs. The existing
native CI matrix runs numerical parity and exact offline report parity.
