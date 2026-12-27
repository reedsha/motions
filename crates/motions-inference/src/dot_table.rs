//! Atomic, validated dot-table JSON persistence.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use motions_core::DotTable;

/// Validates and atomically writes a [`DotTable`] to disk as JSON.
pub fn write_dot_table(path: &Path, table: &DotTable) -> Result<()> {
    table
        .validate()
        .context("refusing to write invalid dot table")?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir: {}", parent.display()))?;
    }

    let tmp_path = path.with_extension("json.tmp");
    let payload = serde_json::to_vec_pretty(table).context("serialize dot table")?;
    fs::write(&tmp_path, payload)
        .with_context(|| format!("write temp dot table: {}", tmp_path.display()))?;
    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "rename temp dot table {} -> {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Reads and validates a [`DotTable`] from disk.
pub fn read_dot_table(path: &Path) -> Result<DotTable> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("read dot table: {}", path.display()))?;
    let table: DotTable = serde_json::from_str(&raw)
        .with_context(|| format!("parse dot table JSON: {}", path.display()))?;
    table
        .validate()
        .with_context(|| format!("invalid dot table schema: {}", path.display()))?;
    Ok(table)
}
