# Optional THRML sampling and Gauge editor diagnostics

## Real Ising EBM sampler

```sh
python -m pip install -e '.[thrml]'
```

```python
from early_agi.backends import get_backend
from early_agi.backends.thrml_backend import BlockGibbsSchedule

result = get_backend("thrml").block_gibbs(
    [[0, 0.4], [0.4, 0]],
    biases=[0.1, -0.1],
    beta=1.0,
    schedule=BlockGibbsSchedule(n_warmup=100, n_samples=1000, thinning=2, seed=17),
)
print(result.as_dict())
```

`block_gibbs()` delegates to THRML/JAX, not the NumPy sampler. The model has
energy `E(s) = -s.T @ J @ s / 2 - h.T @ s`, with spins -1/+1 and probability
proportional to `exp(-beta * E)`. Returned energies exclude beta. Input couplings
are symmetrized and their diagonal removed, matching the existing energy API.
Singleton sequential blocks are valid even when the interaction graph is dense
or non-bipartite. Independent-spin models omit THRML 0.1.4's invalid empty pair
factor while using its real bias conditional. Zero samples return empty frames.

The schedule follows THRML: the first observation is immediately after warmup;
subsequent observations are separated by `thinning` sweeps. A fixed seed is
repeatable in a fixed library/device environment, not a cross-platform promise.
Sampling counts must be integers, seeds fit unsigned 32 bits (`None` resolves
to 17), and parameters that overflow active JAX precision are rejected rather
than silently becoming infinite float32 fields. JAX may compile on first use. Tests compare a small dense model's empirical
moments with exact enumeration; this is not a mixing/performance guarantee for
large or frustrated models. No hardware accelerator is required.

Imports remain lazy. Without `[thrml]`, explicit sampling raises
`ThrmlUnavailableError` with installation guidance. It never claims THRML
execution for a fallback. Historical backend aliases/name `thrml_informed` and
rank-capped NumPy `measure_entanglement`, `truncate`, and `left_basis` remain
compatible. Those relaxation operations are **not** Ising sampling, and choosing
`--backend thrml` for a Gauge run does not automatically turn its relaxation into
an EBM. Core defaults, dependency list, and offline benchmark output are unchanged.

## Gauge stdio language server

After installing the base package, configure your LSP client with:

```json
{
  "command": "early-agi-gauge-lsp",
  "args": [],
  "filetypes": ["gauge"]
}
```

Use an absolute environment executable path where the editor requires one. On
Windows this can be `C:\\src\\Netron-AGI\\.venv-313\\Scripts\\early-agi-gauge-lsp.exe`.
Alternatively launch `python -m early_agi.gauge.lsp` using that environment.

The transport is LSP Content-Length-framed JSON-RPC, not newline-delimited JSON.
Capabilities advertise full-document sync (kind 1) and UTF-16 positions. Open and
change publish syntax/static-semantic diagnostics; close clears them. Stale change
versions are ignored. `initialize`, `shutdown`, and `exit` implement the standard
lifecycle. Server stdout contains protocol frames only; transport errors go to
stderr. No optional LSP SDK, network connection, model, SQLite handle, program
execution, or file-URI disk access is involved. Documents are held only in memory.

This first diagnostics-only server does not advertise incremental edits,
completion, formatting, hover, or execution. Headers are capped at 8 KiB, messages
at 4 MiB, stored documents at 64 / 16 MiB total text, URI bytes at 8 KiB,
and diagnostics at 100 per publication. Invalid JSON bodies receive parse errors
without losing framing; invalid requests receive JSON-RPC errors. Broken/oversized
framing terminates safely because resynchronization is not reliable. Deep parser
nesting produces a diagnostic instead of killing the server. Desktop editor UX still requires
local dogfooding; framed subprocess tests verify protocol behavior offline.

## Release checks and local editor setup

`--help` and `--version` exit immediately (do not send them when starting an LSP
session). The executable reports the installed package version; this work does
not itself bump the package from 0.4.0 to a release tag.

PowerShell isolated setup, from your actual checkout:

```powershell
py -3.13 -m venv .venv-313
.\.venv-313\Scripts\python.exe -m pip install .
.\.venv-313\Scripts\early-agi-gauge-lsp.exe --version
# Optional, only for actual EBM sampling:
.\.venv-313\Scripts\python.exe -m pip install ".[thrml]"
```

For Neovim 0.11+, add this to your Lua config and substitute your actual absolute
executable path. Use forward slashes in Windows Lua paths to avoid escape errors.

```lua
vim.filetype.add({ extension = { gauge = "gauge" } })
vim.lsp.config("gauge", {
  cmd = { "C:/src/Netron-AGI/.venv-313/Scripts/early-agi-gauge-lsp.exe" },
  filetypes = { "gauge" },
  root_markers = { ".git" },
})
vim.lsp.enable("gauge")
```

Open a `.gauge` file within the checkout. Introduce `scale L1 -> L0`, confirm the
static error, fix it, and confirm the diagnostic clears. Use `:checkhealth vim.lsp`
if the executable does not start. No API key is required. For other editors use a
real LSP-client extension with stdio/full-document synchronization; the earlier
JSON shows command settings conceptually, not a universal VS Code settings key.
Do not enable incremental sync or send newline-delimited JSON manually.

Build/install validation independent of an editable checkout:

```sh
python -m pip install build
python -m build --wheel
python tools/smoke_gauge_lsp.py dist/early_agi-0.4.0-py3-none-any.whl
```

Use the actual generated wheel filename if the package version changes. The
smoke creates a disposable venv, installs the wheel/base dependencies, removes
PYTHONPATH/PYTHONHOME, invokes the real console executable outside the checkout,
and verifies initialize/diagnostics/shutdown/exit and no THRML/JAX import.
Dependency installation needs package-index access; protocol tests remain offline.
CI runs this on Linux/Windows and Python 3.10/3.13. Real THRML tests run in a
separate optional Linux matrix so no base-package job needs the sampler stack.
These are configured gates, not claims that remote CI or desktop UX was run here.

Transport rejects duplicate lengths/JSON keys, signed or non-decimal lengths, and
non-UTF-8 charsets. Body parse errors can recover at the next known frame boundary;
invalid headers terminate rather than guessing a new boundary. Short reads/writes
are handled without losing bytes. Logs remain on stderr and document sync never
executes Gauge or opens a sink. The server is synchronous and diagnostics-only;
very large analysis workloads may still block until their diagnostic pass ends.
