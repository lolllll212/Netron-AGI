use super::{ast_index, import_graph};
use ignore::WalkBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Clone, Serialize, Deserialize)]
pub struct Entry {
    pub stamp: [u64; 3],
    pub source: String,
    pub facts: ast_index::Facts,
}

#[derive(Default, Serialize, Deserialize)]
struct Cache {
    version: u32,
    files: BTreeMap<String, Entry>,
}

fn excluded(path: &Path) -> bool {
    path.components().any(|part| {
        let name = part.as_os_str().to_string_lossy();
        matches!(
            name.as_ref(),
            ".git"
                | ".netron"
                | "__pycache__"
                | "node_modules"
                | "target"
                | "build"
                | "dist"
                | "htmlcov"
        ) || name.starts_with(".venv")
            || name.ends_with(".egg-info")
    })
}

fn linked(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

fn ordinary(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if linked(&metadata) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "index links forbidden",
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn save(path: &Path, data: &impl Serialize) -> io::Result<()> {
    ordinary(path)?;
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let encoded = serde_json::to_vec(data)?;
    file.write_all(&encoded)?;
    file.sync_all()?;
    drop(file);
    let result = fs::rename(&temp, path);
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

struct Lock(PathBuf);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub fn index(root: &str, incremental: bool) -> io::Result<String> {
    let root = Path::new(root).canonicalize()?;
    let state = root.join(".netron").join("index");
    ordinary(&root.join(".netron"))?;
    ordinary(&state)?;
    fs::create_dir_all(&state)?;
    let lock_path = state.join("native_writer.lock");
    drop(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)?,
    );
    let _lock = Lock(lock_path);
    let manifest = state.join("native_cache.json");
    ordinary(&manifest)?;
    let previous: Cache = if incremental {
        match fs::read(&manifest) {
            Ok(data) => serde_json::from_slice(&data).unwrap_or_default(),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Cache::default(),
            Err(error) => return Err(error),
        }
    } else {
        Cache::default()
    };
    let paths: Vec<PathBuf> = WalkBuilder::new(&root)
        .hidden(false)
        .git_ignore(false)
        .git_global(false)
        .git_exclude(false)
        .parents(false)
        .ignore(false)
        .follow_links(false)
        .filter_entry({
            let root = root.clone();
            move |entry| {
                entry
                    .path()
                    .strip_prefix(&root)
                    .map(|p| !excluded(p))
                    .unwrap_or(false)
                    && fs::symlink_metadata(entry.path())
                        .map(|m| !linked(&m))
                        .unwrap_or(false)
            }
        })
        .build()
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            entry.file_type().map(|t| t.is_file()).unwrap_or(false)
                && entry.path().extension().map(|s| s == "py").unwrap_or(false)
        })
        .map(|entry| entry.into_path())
        .collect();
    let parsed: io::Result<Vec<(String, Entry)>> = paths
        .par_iter()
        .map(|path| {
            let relative = path
                .strip_prefix(&root)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?
                .to_string_lossy()
                .replace('\\', "/");
            let metadata = path.metadata()?;
            let modified = metadata
                .modified()?
                .duration_since(UNIX_EPOCH)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            let stamp = [
                metadata.len(),
                modified.as_secs(),
                u64::from(modified.subsec_nanos()),
            ];
            if previous.version == 1 {
                if let Some(entry) = previous.files.get(&relative) {
                    if entry.stamp == stamp {
                        return Ok((relative, entry.clone()));
                    }
                }
            }
            let source = String::from_utf8_lossy(&fs::read(path)?).into_owned();
            let facts = ast_index::parse(&source)?;
            Ok((
                relative,
                Entry {
                    stamp,
                    source,
                    facts,
                },
            ))
        })
        .collect();
    let current = Cache {
        version: 1,
        files: parsed?.into_iter().collect(),
    };
    save(
        &state.join("native_imports.json"),
        &import_graph::imports(&current.files),
    )?;
    save(&manifest, &current)?;
    Ok(serde_json::to_string(&current)?)
}
