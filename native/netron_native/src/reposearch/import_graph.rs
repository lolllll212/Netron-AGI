//! Package-relative import edges, using only repository-relative module paths.
use super::cache::Entry;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize)]
pub struct Edge {
    module: String,
    line_number: usize,
}

pub fn imports(files: &BTreeMap<String, Entry>) -> BTreeMap<String, Vec<Edge>> {
    let mut graph = BTreeMap::new();
    for (path, entry) in files {
        let mut package: Vec<&str> = path.split('/').collect();
        package.pop();
        let mut edges = Vec::new();
        for fact in &entry.facts.imports {
            let cleaned = fact
                .text
                .lines()
                .map(|line| line.split('#').next().unwrap_or(""))
                .collect::<Vec<_>>()
                .join(" ");
            let normalized = cleaned
                .replace(['(', ')', '\\'], " ")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            let mut modules = Vec::new();
            if let Some(rest) = normalized.strip_prefix("import ") {
                modules.extend(
                    rest.split(',')
                        .filter_map(|alias| alias.split_whitespace().next().map(str::to_owned)),
                );
            } else if let Some(rest) = normalized.strip_prefix("from ") {
                if let Some((origin, names)) = rest.split_once(" import ") {
                    let level = origin.chars().take_while(|c| *c == '.').count();
                    if level > package.len() {
                        continue;
                    }
                    let mut base: Vec<&str> = if level == 0 {
                        Vec::new()
                    } else {
                        package[..package.len() - level + 1].to_vec()
                    };
                    let module = origin.trim_start_matches('.');
                    if !module.is_empty() {
                        base.extend(module.split('.'));
                    }
                    let prefix = base.join(".");
                    if !prefix.is_empty() {
                        modules.push(prefix.clone());
                    }
                    for name in names
                        .split(',')
                        .filter_map(|alias| alias.split_whitespace().next())
                    {
                        if name != "*" {
                            modules.push(if prefix.is_empty() {
                                name.to_owned()
                            } else {
                                format!("{prefix}.{name}")
                            });
                        }
                    }
                }
            }
            edges.extend(modules.into_iter().map(|module| Edge {
                module,
                line_number: fact.line_number,
            }));
        }
        edges.sort_by(|a, b| (a.line_number, &a.module).cmp(&(b.line_number, &b.module)));
        graph.insert(path.clone(), edges);
    }
    graph
}
