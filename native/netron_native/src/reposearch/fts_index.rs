//! BM25 over code-aware line/symbol documents; punctuation never reaches a DSL.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
struct Document(String, usize, BTreeMap<String, usize>);
#[derive(Serialize)]
struct Hit(String, usize, f64);

pub fn rank(documents: &str, terms: &[String]) -> Result<String, serde_json::Error> {
    let docs: Vec<Document> = serde_json::from_str(documents)?;
    let terms: BTreeSet<String> = terms.iter().cloned().collect();
    let n = docs.len() as f64;
    if n == 0.0 {
        return serde_json::to_string(&Vec::<Hit>::new());
    }
    let average = docs
        .iter()
        .map(|d| d.2.values().sum::<usize>() as f64)
        .sum::<f64>()
        / n;
    if average == 0.0 {
        return serde_json::to_string(&Vec::<Hit>::new());
    }
    let frequencies: BTreeMap<String, usize> = terms
        .iter()
        .map(|term| {
            (
                term.clone(),
                docs.iter().filter(|d| d.2.contains_key(term)).count(),
            )
        })
        .collect();
    let mut hits = Vec::new();
    for Document(path, line, counts) in docs {
        let length = counts.values().sum::<usize>() as f64;
        let mut score = 0.0;
        for term in &terms {
            let tf = counts.get(term).copied().unwrap_or(0) as f64;
            if tf > 0.0 {
                let df = frequencies.get(term).copied().unwrap_or(0) as f64;
                let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / average));
            }
        }
        if score > 0.0 {
            hits.push(Hit(path, line, score));
        }
    }
    serde_json::to_string(&hits)
}
