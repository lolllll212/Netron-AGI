use serde::{Deserialize, Serialize};
use std::io;
use tree_sitter::{Node, Parser};

#[derive(Clone, Serialize, Deserialize, Default)]
pub struct Named {
    pub name: String,
    pub line_number: usize,
}

#[derive(Clone, Serialize, Deserialize, Default)]
pub struct Import {
    pub text: String,
    pub line_number: usize,
}

#[derive(Clone, Serialize, Deserialize, Default)]
pub struct Facts {
    pub valid: bool,
    pub calls: Vec<Named>,
    pub symbols: Vec<Named>,
    pub imports: Vec<Import>,
}

fn text(node: Node<'_>, source: &[u8]) -> String {
    node.utf8_text(source)
        .map(str::to_owned)
        .unwrap_or_default()
}

fn visit(node: Node<'_>, source: &[u8], facts: &mut Facts) {
    let line = node.start_position().row + 1;
    match node.kind() {
        "call" => {
            if let Some(function) = node.child_by_field_name("function") {
                if matches!(function.kind(), "identifier" | "attribute") {
                    let name: String = text(function, source)
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect();
                    if name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
                    {
                        facts.calls.push(Named {
                            name,
                            line_number: line,
                        });
                    }
                }
            }
        }
        "function_definition" | "class_definition" => {
            if let Some(name) = node.child_by_field_name("name") {
                facts.symbols.push(Named {
                    name: text(name, source),
                    line_number: line,
                });
            }
        }
        "import_statement" | "import_from_statement" | "future_import_statement" => {
            facts.imports.push(Import {
                text: text(node, source),
                line_number: line,
            });
        }
        _ => {}
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        visit(child, source, facts);
    }
}

pub fn parse(source: &str) -> io::Result<Facts> {
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_python::LANGUAGE.into())
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
    let tree = parser
        .parse(source, None)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "tree-sitter parse cancelled"))?;
    let mut facts = Facts::default();
    if tree.root_node().has_error() {
        return Ok(facts);
    }
    facts.valid = true;
    visit(tree.root_node(), source.as_bytes(), &mut facts);
    facts
        .calls
        .sort_by(|a, b| (a.line_number, &a.name).cmp(&(b.line_number, &b.name)));
    facts
        .symbols
        .sort_by(|a, b| (a.line_number, &a.name).cmp(&(b.line_number, &b.name)));
    facts
        .imports
        .sort_by(|a, b| (a.line_number, &a.text).cmp(&(b.line_number, &b.text)));
    Ok(facts)
}
