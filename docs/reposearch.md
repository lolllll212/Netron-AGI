# Persistent repository search (optional native acceleration)

```python
from early_agi.search import index_repo, search_code, search_imports

index_repo(".")
print(index_repo(".", incremental=True))
print(search_code("RepoScanner", "."))
print(search_code("func_call(ast.parse) AND func_call(print)", ".", mode="ast"))
print(search_imports("early_agi.core.coupling", "."))
```

`index_repo` returns `files_indexed`, `files_skipped`, `files_deleted` and
`files_total`. Search returns a list of objects with `file_path` (repo-relative
POSIX), `line_number` (one-based), `snippet` (up to three source lines) and `score`.
Ordering is descending score, then path, then line. Limits range from 0 to 1000.
`search_code(..., mode="imports")` uses the same import query as `search_imports`.
Imports match a dotted module prefix on component boundaries. Relative imports
resolve from the source package path, not the current working directory.

FTS uses BM25 over nonempty code-line documents, including symbol declarations.
Identifiers retain their full normalized spelling and snake/camel components.
Queries are lexical OR, not a Lucene/Tantivy expression DSL: punctuation such as
`ast.parse`, `foo(bar)`, `x[0]`, quotes and brackets never reaches an unsafe parser.
AST queries accept `func_call(dotted.name)` clauses conjoined with uppercase `AND`;
all clauses must occur in the same file. Each matching call line is returned.
Invalid AST queries produce no hits. This is syntactic indexing, not type-aware
call resolution. Search operates on the last explicit index snapshot; it does
not silently rebuild or promise live filesystem results.

## Persistence and incremental behavior

All files live under `<repo>/.netron/index/`, never `.netron_index/`.
The versioned `index.json` is the authoritative atomic snapshot; `fts_cache.json`,
`ast_cache.json` and `import_graph.json` are derived snapshots. Incremental updates
compare byte size, seconds and nanoseconds of mtime. Unchanged sources/facts/terms
are retained, changed/new files parsed, and deleted files removed. A modification
that deliberately preserves all three metadata values is outside this cache's
invalidation contract; use `incremental=False` to force a rebuild. JSON snapshots
are rewritten atomically, not append-only postings files. Very large repositories
still incur snapshot serialization/memory costs; no latency claim is made here.

Exclusions in both walkers: `.git`, `.netron`, `.venv*`, `__pycache__`,
`node_modules`, and **all** `target` directories. Symlinks are not followed. Gitignore
rules are intentionally not applied: ignored ordinary Python source is still
searchable, consistent with dirty-copy preservation. Runtime storage remains clean
in Git repositories that ignore `.netron/` (as this project already does). For
another repository add `.netron/` to its ignore policy; the search API does not
silently edit `.gitignore` or Git metadata to hide its files.

Readers load and close JSON files per call. No mapped index, Tantivy reader or
long-lived writer exists. Writers use an exclusive lock and staged replacement.
If a process crashes, remove a stale `writer.lock`/`native_writer.lock` only after
confirming no writer is alive. Do not put secrets in source: the index persists
source text. Rebuild after moving between incompatible parser/index versions.

## Native seam and pure-Python parity

`early_agi._native` exposes the same three public APIs and explicit
`python_index_repo`, `python_search_code`, `python_search_imports` reference paths.
Without the extension, all modes remain implemented in Python. New native exports
are feature-detected independently of older extension availability.

Rust keeps PyO3 0.24.2 and pins Rayon, ignore, serde/serde_json and tree-sitter
versions. `ignore::WalkBuilder` traverses Python files, Rayon parses changed files
with tree-sitter-python and persists `native_cache.json`/`native_imports.json`.
The Python coordinator owns locking/public snapshots and canonical import
normalization; the Rust BM25 kernel receives the same code-aware token documents
as the reference scorer. AST query evaluation is shared Python code over cached
native facts. Thus this is native parsing/traversal/BM25 acceleration, not an
all-Rust query server or a Tantivy database. Python's AST and tree-sitter have
different syntax-version support; native parser parity must be tested on supported
Python source before enabling acceleration in a production workload.

Set `NETRON_REPOSEARCH=1` to opt RepoScanner into persisted enumeration, add search
ranking to standalone localization, and reuse persisted source snapshots in live
memory signatures. Default signatures and scoring remain untouched; this does
not replace the name-free signature transform with a different Rust hash.

## Validation status

Tests cover unchanged-file search after incremental updates, edits/deletes,
relative imports, AST conjunctions, punctuation, exclusions, fallback dispatch and
TemporaryDirectory cleanup. Native parity tests exercise all three modes when
the extension is installed. The existing native CI matrix includes Linux and
Windows and now runs `tests/test_reposearch.py` explicitly.

The native build was verified locally on Windows with Rust 1.100.0 and maturin
1.16.0: `maturin develop --release -m native/netron_native/Cargo.toml` succeeded,
`cargo fmt --check` passed, and the native parity tests exercised all three modes
against the installed extension. Microbenchmark performance remains unmeasured
locally; Python fallback tests alone cannot establish native correctness or
Windows lock safety on other machines.
