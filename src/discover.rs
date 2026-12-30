use crate::rules::{in_scope, ToolError, GIT_LOCATION_VARS_HOST};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const SKIP_DIRS: &[&str] = &[".git", "node_modules", ".venv", "venv", "bin", "obj", "__pycache__", ".agents", "artifacts"];

pub fn discover(root: &Path) -> Result<Vec<String>, ToolError> {
    if root.join(".git").exists() {
        let mut cmd = Command::new("git");
        cmd.arg("ls-files").arg("-z").current_dir(root);
        for k in GIT_LOCATION_VARS_HOST {
            cmd.env_remove(k);
        }
        let output = cmd.output().map_err(|e| ToolError(format!("failed to run git: {}", e)))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(ToolError(format!("git ls-files failed: {}", stderr.trim())));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut found: Vec<String> = Vec::new();
        for p in stdout.split('\0') {
            if !p.is_empty() && in_scope(p) && root.join(p).is_file() {
                found.push(p.to_string());
            }
        }
        found.sort();
        found.sort_by(|a, b| a.cmp(b));
        return Ok(found);
    }
    let mut found = Vec::new();
    walk(root, root, &mut found)?;
    found.sort();
    Ok(found)
}

pub fn discover_all_files(root: &Path) -> Result<Vec<String>, ToolError> {
    if root.join(".git").exists() {
        let mut cmd = Command::new("git");
        cmd.arg("ls-files").arg("-z").current_dir(root);
        for k in GIT_LOCATION_VARS_HOST { cmd.env_remove(k); }
        let output = cmd.output().map_err(|e| ToolError(format!("failed to run git: {}", e)))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(ToolError(format!("git ls-files failed: {}", stderr.trim())));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut found: Vec<String> = Vec::new();
        for p in stdout.split('\0') {
            if !p.is_empty() && !p.starts_with(".agents/skills/") && root.join(p).is_file() {
                found.push(p.to_string());
            }
        }
        found.sort();
        return Ok(found);
    }
    let mut found = Vec::new();
    walk_all(root, root, &mut found)?;
    found.sort();
    Ok(found)
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), ToolError> {
    let entries = fs::read_dir(dir).map_err(|e| ToolError(format!("{}: {}", dir.display(), e)))?;
    let mut names: Vec<(bool, String, PathBuf)> = Vec::new();
    for ent in entries {
        let ent = ent.map_err(|e| ToolError(e.to_string()))?;
        let name = ent.file_name().to_string_lossy().into_owned();
        let path = ent.path();
        let is_dir = path.is_dir();
        names.push((is_dir, name, path));
    }
    names.sort_by(|a, b| a.1.cmp(&b.1));
    for (is_dir, name, path) in names {
        if is_dir {
            if SKIP_DIRS.contains(&name.as_str()) { continue; }
            walk(root, &path, out)?;
        } else {
            let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
            if in_scope(&rel) { out.push(rel); }
        }
    }
    Ok(())
}

fn walk_all(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), ToolError> {
    let entries = fs::read_dir(dir).map_err(|e| ToolError(format!("{}: {}", dir.display(), e)))?;
    let mut names: Vec<(bool, String, PathBuf)> = Vec::new();
    for ent in entries {
        let ent = ent.map_err(|e| ToolError(e.to_string()))?;
        let name = ent.file_name().to_string_lossy().into_owned();
        let path = ent.path();
        let is_dir = path.is_dir();
        names.push((is_dir, name, path));
    }
    names.sort_by(|a, b| a.1.cmp(&b.1));
    for (is_dir, name, path) in names {
        if is_dir {
            if SKIP_DIRS.contains(&name.as_str()) { continue; }
            walk_all(root, &path, out)?;
        } else {
            let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
            if !rel.starts_with(".agents/skills/") { out.push(rel); }
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn _unused(_: HashSet<String>) {}
