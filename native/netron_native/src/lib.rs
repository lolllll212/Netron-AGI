mod decc;
mod reposearch;
mod verify;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use pyo3::exceptions::{PyMemoryError, PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use walkdir::WalkDir;

extern "C" {
    fn netron_sha256_hex(data: *const u8, len: usize, out: *mut std::os::raw::c_char);
    fn netron_canonicalize_crlf(src: *const u8, len: usize, dst: *mut u8) -> usize;
}

fn sha256_hex_bytes(data: &[u8]) -> String {
    let mut out = [0i8; 65];
    // The C kernel handles empty slices fine, but avoid passing a dangling
    // pointer for the zero-length case.
    let ptr = if data.is_empty() {
        std::ptr::null()
    } else {
        data.as_ptr()
    };
    unsafe {
        netron_sha256_hex(ptr, data.len(), out.as_mut_ptr());
        std::ffi::CStr::from_ptr(out.as_ptr())
            .to_string_lossy()
            .into_owned()
    }
}

fn canonicalize_bytes(data: &[u8]) -> Vec<u8> {
    let mut normalized = vec![0u8; data.len()];
    let ptr = if data.is_empty() {
        std::ptr::null()
    } else {
        data.as_ptr()
    };
    let out_ptr = if normalized.is_empty() {
        std::ptr::null_mut()
    } else {
        normalized.as_mut_ptr()
    };
    let size = unsafe { netron_canonicalize_crlf(ptr, data.len(), out_ptr) };
    normalized.truncate(size);
    normalized
}

fn normalize_ignore(entry: &str) -> Option<String> {
    let normalized = entry
        .trim()
        .replace('\\', "/")
        .trim_matches('/')
        .trim_start_matches("./")
        .to_string();
    if normalized.is_empty() || normalized == "." {
        None
    } else {
        Some(normalized)
    }
}

fn relative_posix(path: &Path, root: &Path) -> String {
    let relative = path.strip_prefix(root).unwrap_or(path);
    relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn is_reparse_directory(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        return fs::symlink_metadata(path)
            .map(|metadata| metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0)
            .unwrap_or(false);
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

fn is_ignored(relative: &Path, ignore_components: &[String], ignore_prefixes: &[String]) -> bool {
    let posix = relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/");
    for component in relative.components() {
        let name = component.as_os_str().to_string_lossy();
        if ignore_components.iter().any(|ignored| ignored == &*name) {
            return true;
        }
    }
    ignore_prefixes
        .iter()
        .any(|ignored| posix == *ignored || posix.starts_with(&format!("{ignored}/")))
}

fn read_file(path: &Path) -> io::Result<Vec<u8>> {
    fs::read(path).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("cannot read {}: {error}", path.display()),
        )
    })
}

fn collect_files(root: &Path, ignore_dirs: &[String]) -> io::Result<Vec<(PathBuf, String)>> {
    let mut ignore_components = Vec::new();
    let mut ignore_prefixes = Vec::new();
    for raw in ignore_dirs {
        if let Some(normalized) = normalize_ignore(raw) {
            if normalized.contains('/') {
                ignore_prefixes.push(normalized);
            } else {
                ignore_components.push(normalized);
            }
        }
    }
    if !root.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("workspace root is not a directory: {}", root.display()),
        ));
    }

    // Symlinks (including broken links and loops) are never followed or hashed.
    let walker = WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| {
            if entry.depth() == 0 || !entry.file_type().is_dir() {
                return true;
            }
            if is_reparse_directory(entry.path()) {
                return false;
            }
            let relative = entry.path().strip_prefix(root).unwrap_or(entry.path());
            !is_ignored(relative, &ignore_components, &ignore_prefixes)
        });

    let mut files = Vec::new();
    for entry in walker {
        let entry = entry.map_err(io::Error::from)?;
        if entry.depth() == 0 || !entry.file_type().is_file() {
            continue;
        }
        files.push((
            entry.path().to_path_buf(),
            relative_posix(entry.path(), root),
        ));
    }
    files.sort_by(|left, right| left.1.cmp(&right.1));
    Ok(files)
}

fn hash_workspace_files_impl(
    root: &Path,
    ignore_dirs: &[String],
) -> io::Result<Vec<(String, String, u64)>> {
    let files = collect_files(root, ignore_dirs)?;
    let mut hashed: Vec<(String, String, u64)> = files
        .par_iter()
        .map(|(path, relative)| {
            let raw = read_file(path)?;
            let canonical = canonicalize_bytes(&raw);
            Ok((
                relative.clone(),
                sha256_hex_bytes(&canonical),
                canonical.len() as u64,
            ))
        })
        .collect::<io::Result<Vec<_>>>()?;
    hashed.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(hashed)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Token {
    Word(String),
    Dot,
    Comma,
    Star,
    Newline,
    Semi,
    Colon,
    Other(char),
}

fn is_identifier_start(ch: char) -> bool {
    ch == '_' || ch.is_alphabetic()
}

fn is_identifier_continue(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

fn skip_string(chars: &[char], start: usize) -> usize {
    let quote = chars[start];
    let len = chars.len();
    let triple = start + 2 < len && chars[start + 1] == quote && chars[start + 2] == quote;
    let mut index = start + if triple { 3 } else { 1 };
    while index < len {
        let ch = chars[index];
        if ch == '\\' {
            index += 2;
            continue;
        }
        if triple {
            if ch == quote
                && index + 2 < len
                && chars[index + 1] == quote
                && chars[index + 2] == quote
            {
                return index + 3;
            }
        } else if ch == quote {
            return index + 1;
        } else if ch == '\n' || ch == '\r' {
            return index;
        }
        index += 1;
    }
    len
}

fn tokenize(source: &str) -> Vec<Token> {
    let chars: Vec<char> = source.chars().collect();
    let mut tokens = Vec::new();
    let mut index = 0usize;
    let mut bracket_depth = 0usize;

    while index < chars.len() {
        let ch = chars[index];
        if ch != '\n' && ch != '\r' && ch.is_whitespace() {
            index += 1;
            continue;
        }
        if ch == '\\' {
            if index + 1 < chars.len() && chars[index + 1] == '\r' {
                index += if index + 2 < chars.len() && chars[index + 2] == '\n' {
                    3
                } else {
                    2
                };
                continue;
            }
            if index + 1 < chars.len() && chars[index + 1] == '\n' {
                index += 2;
                continue;
            }
            index += 1;
            continue;
        }
        if ch == '#' {
            while index < chars.len() && chars[index] != '\n' && chars[index] != '\r' {
                index += 1;
            }
            continue;
        }
        if ch == '\'' || ch == '"' {
            index = skip_string(&chars, index);
            continue;
        }
        if ch == '\r' || ch == '\n' {
            if ch == '\r' && index + 1 < chars.len() && chars[index + 1] == '\n' {
                index += 2;
            } else {
                index += 1;
            }
            if bracket_depth == 0 {
                tokens.push(Token::Newline);
            }
            continue;
        }
        match ch {
            '(' | '[' | '{' => {
                bracket_depth += 1;
                index += 1;
            }
            ')' | ']' | '}' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                index += 1;
            }
            '.' => {
                tokens.push(Token::Dot);
                index += 1;
            }
            ',' => {
                tokens.push(Token::Comma);
                index += 1;
            }
            '*' => {
                tokens.push(Token::Star);
                index += 1;
            }
            ';' => {
                if bracket_depth == 0 {
                    tokens.push(Token::Semi);
                }
                index += 1;
            }
            ':' => {
                if bracket_depth == 0 {
                    tokens.push(Token::Colon);
                }
                index += 1;
            }
            _ if is_identifier_start(ch) => {
                let start = index;
                index += 1;
                while index < chars.len() && is_identifier_continue(chars[index]) {
                    index += 1;
                }
                tokens.push(Token::Word(chars[start..index].iter().collect()));
            }
            _ => {
                if bracket_depth == 0 {
                    tokens.push(Token::Other(ch));
                }
                index += 1;
            }
        }
    }
    tokens
}

fn token_is_word(token: &Token, expected: &str) -> bool {
    matches!(token, Token::Word(word) if word == expected)
}

fn read_dotted(tokens: &[Token], mut index: usize) -> (String, usize) {
    let mut module = String::new();
    let mut saw_word = false;
    while index < tokens.len() {
        match &tokens[index] {
            Token::Dot => {
                module.push('.');
                index += 1;
            }
            Token::Word(word) if !saw_word || module.ends_with('.') => {
                if word == "as" {
                    break;
                }
                module.push_str(word);
                saw_word = true;
                index += 1;
            }
            Token::Word(word) if word == "as" => break,
            _ => break,
        }
    }
    (module, index)
}

fn parse_import_statement(tokens: &[Token], start: usize, imports: &mut Vec<String>) -> usize {
    let mut index = start + 1;
    loop {
        while index < tokens.len() && matches!(tokens[index], Token::Comma) {
            index += 1;
        }
        if index >= tokens.len() || matches!(tokens[index], Token::Newline | Token::Semi) {
            break;
        }
        if token_is_word(&tokens[index], "as") {
            index += 1;
            if index < tokens.len() {
                index += 1;
            }
            continue;
        }
        let (module, next) = read_dotted(tokens, index);
        index = next;
        if !module.is_empty() && module != "." {
            imports.push(module);
        }
        if index < tokens.len() && token_is_word(&tokens[index], "as") {
            index += 1;
            if index < tokens.len() {
                index += 1;
            }
        }
        if index < tokens.len() && matches!(tokens[index], Token::Comma) {
            index += 1;
            continue;
        }
        while index < tokens.len()
            && !matches!(tokens[index], Token::Comma | Token::Newline | Token::Semi)
        {
            index += 1;
        }
        if index < tokens.len() && matches!(tokens[index], Token::Comma) {
            index += 1;
            continue;
        }
        break;
    }
    index
}

fn parse_from_statement(tokens: &[Token], start: usize, imports: &mut Vec<String>) -> usize {
    let mut index = start + 1;
    let mut module = String::new();
    while index < tokens.len() {
        match &tokens[index] {
            Token::Word(word) if word == "import" => break,
            Token::Word(word) => {
                module.push_str(word);
                index += 1;
            }
            Token::Dot => {
                module.push('.');
                index += 1;
            }
            Token::Newline | Token::Semi => break,
            _ => index += 1,
        }
    }
    if !module.is_empty() {
        imports.push(module);
    }
    while index < tokens.len() && !matches!(tokens[index], Token::Newline | Token::Semi) {
        index += 1;
    }
    index
}

fn extract_imports(source: &str) -> Vec<String> {
    let tokens = tokenize(source);
    let mut imports = Vec::new();
    let mut index = 0usize;
    while index < tokens.len() {
        if token_is_word(&tokens[index], "import") {
            index = parse_import_statement(&tokens, index, &mut imports);
        } else if token_is_word(&tokens[index], "from") {
            index = parse_from_statement(&tokens, index, &mut imports);
        } else {
            index += 1;
        }
    }
    imports.sort();
    imports.dedup();
    imports
}

fn walk_python_files_impl(
    root: &Path,
    ignore_dirs: &[String],
    max_files: usize,
) -> io::Result<(Vec<String>, bool)> {
    let mut paths: Vec<String> = collect_files(root, ignore_dirs)?
        .into_iter()
        .map(|(_, relative)| relative)
        .filter(|relative| relative.ends_with(".py"))
        .collect();
    let truncated = max_files > 0 && paths.len() > max_files;
    if truncated {
        paths.truncate(max_files);
    }
    Ok((paths, truncated))
}

fn scan_python_imports_impl(
    root: &Path,
    ignore_dirs: &[String],
) -> io::Result<BTreeMap<String, Vec<String>>> {
    let files: Vec<(PathBuf, String)> = collect_files(root, ignore_dirs)?
        .into_iter()
        .filter(|(_, relative)| relative.ends_with(".py"))
        .collect();
    let scanned: Vec<(String, Vec<String>)> = files
        .par_iter()
        .map(|(path, relative)| {
            let bytes = read_file(path)?;
            let source = String::from_utf8_lossy(&bytes);
            Ok((relative.clone(), extract_imports(&source)))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let mut result = BTreeMap::new();
    for (relative, imports) in scanned {
        result.insert(relative, imports);
    }
    Ok(result)
}

extern "C" {
    fn netron_svd(
        a: *const f64,
        m: usize,
        n: usize,
        chi: usize,
        u: *mut f64,
        s: *mut f64,
        vt: *mut f64,
        error: *mut f64,
    ) -> i32;
}

fn zero_buffer(length: usize) -> PyResult<Vec<f64>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(length)
        .map_err(|_| PyMemoryError::new_err("SVD allocation failed"))?;
    buffer.resize(length, 0.0);
    Ok(buffer)
}

/// Thin row-major Jacobi factors; all allocation sizes are checked before FFI.
#[pyfunction]
fn svd_truncate(
    py: Python<'_>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
    chi: usize,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, f64)> {
    if chi == 0 || rows.checked_mul(cols) != Some(data.len()) || data.iter().any(|x| !x.is_finite())
    {
        return Err(PyValueError::new_err(
            "invalid matrix shape, chi, or non-finite input",
        ));
    }
    let rank = rows.min(cols).min(chi);
    let workspace = rows
        .min(cols)
        .checked_mul(rows.min(cols))
        .ok_or_else(|| PyValueError::new_err("matrix size overflow"))?;
    for length in [data.len(), workspace] {
        if length > (isize::MAX as usize) / std::mem::size_of::<f64>() {
            return Err(PyValueError::new_err("matrix allocation size overflow"));
        }
    }
    let mut u = zero_buffer(rows * rank)?;
    let mut s = zero_buffer(rank)?;
    let mut vt = zero_buffer(rank * cols)?;
    let mut error = 0.0;
    let status = py.allow_threads(|| unsafe {
        netron_svd(
            data.as_ptr(),
            rows,
            cols,
            chi,
            u.as_mut_ptr(),
            s.as_mut_ptr(),
            vt.as_mut_ptr(),
            &mut error,
        )
    });
    if status != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "Jacobi SVD failed (status {status})"
        )));
    }
    Ok((u, s, vt, error))
}

/// Hash every regular file below ``root`` with SHA-256 after canonical CRLF
/// normalization. Returns ``(relative_posix_path, hex_digest, canonical_size)``
/// tuples sorted by path.
#[pyfunction]
#[pyo3(signature = (root, ignore_dirs=Vec::new()))]
fn hash_workspace_files(
    py: Python<'_>,
    root: PathBuf,
    ignore_dirs: Vec<String>,
) -> PyResult<Vec<(String, String, u64)>> {
    let display = root.display().to_string();
    py.allow_threads(|| hash_workspace_files_impl(&root, &ignore_dirs))
        .map_err(|error| PyOSError::new_err(format!("cannot hash workspace {display}: {error}")))
}

/// Return the sorted relative POSIX paths of ``.py`` files below ``root``.
/// ``max_files=0`` means unlimited; otherwise the result is bounded and the
/// boolean flag reports that more files were available.
#[pyfunction]
#[pyo3(signature = (root, ignore_dirs=Vec::new(), max_files=0))]
fn walk_python_files(
    py: Python<'_>,
    root: PathBuf,
    ignore_dirs: Vec<String>,
    max_files: usize,
) -> PyResult<(Vec<String>, bool)> {
    let display = root.display().to_string();
    py.allow_threads(|| walk_python_files_impl(&root, &ignore_dirs, max_files))
        .map_err(|error| PyOSError::new_err(format!("cannot walk workspace {display}: {error}")))
}

/// Scan ``.py`` files below ``root`` and return sorted, unique imported module
/// names keyed by relative POSIX path.
#[pyfunction]
#[pyo3(signature = (root, ignore_dirs=Vec::new()))]
fn scan_python_imports(
    py: Python<'_>,
    root: PathBuf,
    ignore_dirs: Vec<String>,
) -> PyResult<BTreeMap<String, Vec<String>>> {
    let display = root.display().to_string();
    py.allow_threads(|| scan_python_imports_impl(&root, &ignore_dirs))
        .map_err(|error| PyOSError::new_err(format!("cannot scan workspace {display}: {error}")))
}

/// SHA-256 helper used by the cold sink; canonicalization is opt-in so the
/// historical content-addressing semantics remain byte-exact.
#[pyfunction]
#[pyo3(signature = (data, canonicalize=false))]
fn sha256_hex(py: Python<'_>, data: &Bound<'_, PyBytes>, canonicalize: bool) -> PyResult<String> {
    let bytes = data.as_bytes().to_vec();
    Ok(py.allow_threads(move || {
        if canonicalize {
            sha256_hex_bytes(&canonicalize_bytes(&bytes))
        } else {
            sha256_hex_bytes(&bytes)
        }
    }))
}

#[pymodule]
fn netron_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(reposearch::reposearch_index_repo, module)?)?;
    module.add_function(wrap_pyfunction!(reposearch::reposearch_bm25, module)?)?;
    module.add_function(wrap_pyfunction!(hash_workspace_files, module)?)?;
    module.add_function(wrap_pyfunction!(svd_truncate, module)?)?;
    module.add_function(wrap_pyfunction!(walk_python_files, module)?)?;
    module.add_function(wrap_pyfunction!(scan_python_imports, module)?)?;
    module.add_function(wrap_pyfunction!(sha256_hex, module)?)?;
    module.add_function(wrap_pyfunction!(verify::wp_interval_arith, module)?)?;
    module.add_function(wrap_pyfunction!(verify::wp_div_guard, module)?)?;
    module.add_function(wrap_pyfunction!(verify::wp_index_guard, module)?)?;
    module.add_function(wrap_pyfunction!(verify::wp_none_guard, module)?)?;
    module.add_function(wrap_pyfunction!(verify::wp_commit_guard, module)?)?;
    module.add_function(wrap_pyfunction!(verify::wp_obligation_digest, module)?)?;
    module.add_class::<decc::DeccGraph>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
