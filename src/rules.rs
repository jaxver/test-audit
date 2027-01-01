use crate::pyast::*;
use crate::pyparse::parse_python;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

pub const CHECK: &str = "test-audit";
pub const HELPER_DEPTH: usize = 4;

pub const HINTS: &[(&str, &str)] = &[
    ("py-cannot-fail", "this assertion is true whatever the code does; assert the value the code should produce"),
    ("py-source-grep", "the test reads source text instead of running it; run the code and assert what it does"),
    ("py-xfail-non-strict", "set strict=True, or the marker passes whether or not the bug is fixed"),
    ("py-no-assert", "nothing can fail this test; assert the outcome, or delete it"),
    ("cs-no-assert", "nothing can fail this test; assert the outcome, or delete it"),
    ("rs-no-assert", "nothing can fail this test; assert the outcome, or delete it"),
    ("ts-no-assert", "nothing can fail this test; assert the outcome, or delete it"),
    ("py-weak-only", "assert the exact value instead of non-null, type or non-empty, or delete the test"),
    ("model-defect", "the model flagged this test as likely defective"),
    ("verified-defect", "targeted mutation survived with zero assertion kills; assert the behavior that changed"),
];

pub fn hint_for(rule: &str) -> &'static str {
    HINTS.iter().find(|(r, _)| *r == rule).map(|(_, h)| *h).unwrap_or("")
}

pub fn category_for(rule: &str) -> Option<&'static str> {
    match rule {
        "py-cannot-fail" | "py-source-grep" | "py-no-assert" | "cs-no-assert" | "rs-no-assert" | "ts-no-assert" => Some("no-outcome"),
        "py-weak-only" => Some("weak-assertion"),
        "py-xfail-non-strict" => Some("hygiene"),
        _ => None,
    }
}

pub fn is_report_only(rule: &str) -> bool {
    matches!(
        rule,
        "py-no-assert" | "cs-no-assert" | "rs-no-assert" | "ts-no-assert" | "py-weak-only" | "model-defect" | "verified-defect"
    )
}

pub fn is_blocking_rule(rule: &str) -> bool {
    matches!(rule, "py-cannot-fail" | "py-source-grep" | "py-xfail-non-strict")
}

#[derive(Clone, Debug)]
pub struct ToolError(pub String);

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{}", self.0) }
}

#[derive(Clone, Debug)]
pub struct Finding {
    pub path: String,
    pub test: String,
    pub line: usize,
    pub rule: String,
    pub hint: String,
    pub category: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub strong: usize,
    pub weak: usize,
    pub wiring: usize,
    pub raises: usize,
    pub calls: HashSet<String>,
    pub raise_targets: HashSet<String>,
    pub xfail_loose: bool,
}

impl Summary {
    pub fn asserts(&self) -> usize { self.strong + self.weak + self.wiring + self.raises }
    fn merge_helper(&mut self, other: &Summary) {
        self.strong += other.strong;
        self.weak += other.weak;
        self.wiring += other.wiring;
        self.raises += other.raises;
    }
}

const SOURCE_READS: &[&str] = &["read_text", "read_bytes", "open", "read", "readlines", "getsource", "getsourcelines", "parse"];
const BUILTIN_FIXTURES: &[&str] = &["tmp_path", "tmp_path_factory", "tmpdir", "monkeypatch", "capsys", "capfd", "caplog", "recwarn"];
const MOCK_WIRING_CALLS: &[&str] = &[
    "assert_called", "assert_called_once", "assert_called_with", "assert_called_once_with", "assert_any_call",
    "assert_has_calls", "assert_not_called", "assert_awaited", "assert_awaited_once", "assert_awaited_with",
    "assert_awaited_once_with", "assert_any_await", "assert_has_awaits", "assert_not_awaited",
];
const MOCK_WIRING_READS: &[&str] = &["call_count", "called", "call_args", "call_args_list", "mock_calls", "method_calls", "await_count", "awaited", "await_args"];
const UNITTEST_WEAK: &[&str] = &["assertIsNotNone", "assertIsInstance", "assertTrue"];
const UNITTEST_RAISES: &[&str] = &["assertRaises", "assertRaisesRegex", "assertWarns", "assertWarnsRegex"];
const TIMEOUT_WAITS: &[&str] = &["wait_for", "wait_until"];
const BOUNDARY_MODULES: &[&str] = &[
    "subprocess", "socket", "ssl", "requests", "httpx", "urllib", "urllib3", "http", "aiohttp", "websocket",
    "websockets", "shutil", "psutil", "os", "tempfile", "glob", "platform", "getpass", "signal", "sqlite3",
    "psycopg", "psycopg2", "asyncpg", "docker", "boto3", "selenium", "playwright", "smtplib", "keyring",
    "ctypes", "winreg", "fcntl", "msvcrt", "webbrowser",
];
const PATH_CALLS: &[&str] = &["Path", "PurePath", "open", "joinpath", "with_name", "read_text"];
const TREE_SCANS: &[&str] = &["glob", "rglob", "iterdir", "walk", "scandir", "listdir"];
const MODULE_DUNDERS: &[&str] = &["self", "cls", "__file__", "__name__", "__doc__"];
const DYNAMIC_CALLS: &[&str] = &["exec", "eval", "compile", "__import__"];
const EXCLUDED_PREFIXES: &[&str] = &[".agents/skills/"];
pub const GIT_LOCATION_VARS: &[&str] = &[
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_PREFIX",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE",
];
pub const GIT_LOCATION_VARS_HOST: &[&str] = GIT_LOCATION_VARS;

const PY_BUILTIN_CALLS: &[&str] = &[
    "ArithmeticError", "AssertionError", "AttributeError", "BaseException", "BaseExceptionGroup",
    "BlockingIOError", "BrokenPipeError", "BufferError", "BytesWarning", "ChildProcessError",
    "ConnectionAbortedError", "ConnectionError", "ConnectionRefusedError", "ConnectionResetError",
    "DeprecationWarning", "EOFError", "Ellipsis", "EncodingWarning", "EnvironmentError", "Exception",
    "ExceptionGroup", "False", "FileExistsError", "FileNotFoundError", "FloatingPointError", "FutureWarning",
    "GeneratorExit", "IOError", "ImportError", "ImportWarning", "IndentationError", "IndexError",
    "InterruptedError", "IsADirectoryError", "KeyError", "KeyboardInterrupt", "LookupError", "MemoryError",
    "ModuleNotFoundError", "NameError", "None", "NotADirectoryError", "NotImplemented",
    "NotImplementedError", "OSError", "OverflowError", "PendingDeprecationWarning", "PermissionError",
    "ProcessLookupError", "RecursionError", "ReferenceError", "ResourceWarning", "RuntimeError",
    "RuntimeWarning", "StopAsyncIteration", "StopIteration", "SyntaxError", "SyntaxWarning", "SystemError",
    "SystemExit", "TabError", "TimeoutError", "True", "TypeError", "UnboundLocalError", "UnicodeDecodeError",
    "UnicodeEncodeError", "UnicodeError", "UnicodeTranslateError", "UnicodeWarning", "UserWarning",
    "ValueError", "Warning", "ZeroDivisionError", "__build_class__", "__debug__", "__doc__", "__import__",
    "__loader__", "__name__", "__package__", "__spec__", "abs", "aiter", "all", "anext", "any", "ascii",
    "bin", "bool", "breakpoint", "bytearray", "bytes", "callable", "chr", "classmethod", "compile",
    "complex", "copyright", "credits", "delattr", "dict", "dir", "divmod", "enumerate", "eval", "exec",
    "exit", "filter", "float", "format", "frozenset", "getattr", "globals", "hasattr", "hash", "help", "hex",
    "id", "input", "int", "isinstance", "issubclass", "iter", "len", "license", "list", "locals", "map",
    "max", "memoryview", "min", "next", "object", "oct", "open", "ord", "pow", "print", "property", "quit",
    "range", "repr", "reversed", "round", "set", "setattr", "slice", "sorted", "staticmethod", "str", "sum",
    "super", "tuple", "type", "vars", "zip",
];

pub(crate) const EXTERNAL_ROOTS: &[&str] = &[
    "__future__", "_abc", "_aix_support", "_ast", "_asyncio", "_bisect", "_blake2", "_bz2", "_codecs",
    "_codecs_cn", "_codecs_hk", "_codecs_iso2022", "_codecs_jp", "_codecs_kr", "_codecs_tw", "_collections",
    "_collections_abc", "_compat_pickle", "_compression", "_contextvars", "_crypt", "_csv", "_ctypes",
    "_curses", "_curses_panel", "_datetime", "_dbm", "_decimal", "_elementtree", "_frozen_importlib",
    "_frozen_importlib_external", "_functools", "_gdbm", "_hashlib", "_heapq", "_imp", "_io", "_json",
    "_locale", "_lsprof", "_lzma", "_markupbase", "_md5", "_msi", "_multibytecodec", "_multiprocessing",
    "_opcode", "_operator", "_osx_support", "_overlapped", "_pickle", "_posixshmem", "_posixsubprocess",
    "_py_abc", "_pydatetime", "_pydecimal", "_pyio", "_pylong", "_pytest", "_queue", "_random", "_scproxy",
    "_sha1", "_sha2", "_sha3", "_signal", "_sitebuiltins", "_socket", "_sqlite3", "_sre", "_ssl", "_stat",
    "_statistics", "_string", "_strptime", "_struct", "_symtable", "_thread", "_threading_local", "_tkinter",
    "_tokenize", "_tracemalloc", "_typing", "_uuid", "_warnings", "_weakref", "_weakrefset", "_winapi",
    "_zoneinfo", "abc", "aifc", "antigravity", "argparse", "array", "ast", "asyncio", "atexit", "audioop",
    "base64", "bdb", "binascii", "bisect", "builtins", "bz2", "cProfile", "calendar", "cgi", "cgitb",
    "chunk", "cmath", "cmd", "code", "codecs", "codeop", "collections", "colorsys", "compileall",
    "concurrent", "configparser", "contextlib", "contextvars", "copy", "copyreg", "crypt", "csv", "ctypes",
    "curses", "dataclasses", "datetime", "dbm", "decimal", "difflib", "dis", "doctest", "email", "encodings",
    "ensurepip", "enum", "errno", "faulthandler", "fcntl", "filecmp", "fileinput", "fnmatch", "fractions",
    "freezegun", "ftplib", "functools", "gc", "genericpath", "getopt", "getpass", "gettext", "glob",
    "graphlib", "grp", "gzip", "hashlib", "heapq", "hmac", "html", "http", "hypothesis", "idlelib",
    "imaplib", "imghdr", "inspect", "io", "ipaddress", "itertools", "json", "keyword", "lib2to3",
    "linecache", "locale", "logging", "lzma", "mailbox", "mailcap", "marshal", "math", "mimetypes", "mmap",
    "modulefinder", "msilib", "msvcrt", "netrc", "nis", "nntplib", "nt", "ntpath", "nturl2path", "numbers",
    "numpy", "opcode", "operator", "optparse", "orjson", "os", "ossaudiodev", "pandas", "pathlib", "pdb",
    "pickle", "pickletools", "pipes", "pkgutil", "platform", "plistlib", "poplib", "posix", "posixpath",
    "pprint", "profile", "pstats", "pty", "pwd", "py_compile", "pyclbr", "pydoc", "pydoc_data", "pyexpat",
    "pytest", "queue", "quopri", "random", "rapidfuzz", "re", "readline", "reprlib", "resource",
    "rlcompleter", "sched", "secrets", "select", "selectors", "shelve", "shlex", "shutil", "signal", "site",
    "smtplib", "sndhdr", "socket", "socketserver", "spwd", "sqlite3", "sre_compile", "sre_constants",
    "sre_parse", "ssl", "stat", "statistics", "string", "stringprep", "struct", "sunau", "symtable", "sys",
    "sysconfig", "syslog", "tabnanny", "tarfile", "telnetlib", "tempfile", "termios", "textwrap", "thefuzz",
    "this", "threading", "time", "timeit", "tkinter", "token", "tokenize", "tomllib", "trace", "traceback",
    "tracemalloc", "tty", "turtle", "turtledemo", "types", "typing", "unicodedata", "unittest", "urllib",
    "uu", "uuid", "venv", "warnings", "wave", "weakref", "webbrowser", "winreg", "winsound", "wsgiref",
    "xdrlib", "xml", "xmlrpc", "yaml", "zipapp", "zipfile", "zipimport", "zlib", "zoneinfo",
];

fn re_case(pat: &str) -> Regex { Regex::new(&format!("(?i){}", pat)).expect("regex") }
fn re(pat: &str) -> Regex { Regex::new(pat).expect("regex") }

struct Patterns {
    source_suffix: Regex,
    fixture_words: Regex,
    artifact_words: Regex,
    raising_call: Regex,
    test_support: Regex,
}
impl Patterns {
    fn new() -> Self {
        Patterns {
            source_suffix: re(r"\.(?:cs|xaml|axaml|py)$"),
            fixture_words: re_case(r"fixture|testdata|test_data|samples?\b"),
            artifact_words: re_case(r"schema"),
            raising_call: re(r"^(?:assert|expect|validate)"),
            test_support: re_case(r"(?:^|/)[^/]*(?:test|helper|fixture|support|assert|conftest)[^/]*(?:/|$)"),
        }
    }
}

pub struct PythonModule {
    pub path: String,
    pub tree: Rc<PyNode>,
    pub functions: HashMap<String, Rc<PyNode>>,
    pub imports: HashMap<String, (String, Option<String>)>,
    pub top_level: HashMap<String, Rc<PyNode>>,
}

impl PythonModule {
    pub fn new(path: String, tree: Rc<PyNode>) -> Self {
        let mut functions = HashMap::new();
        let mut imports = HashMap::new();
        let mut top_level = HashMap::new();
        let body = match &tree.kind { PyKind::Module { body } => body.clone(), _ => Vec::new() };
        for node in &body {
            match &node.kind {
                PyKind::FunctionDef { name, .. } | PyKind::ClassDef { name, .. } => {
                    top_level.entry(name.clone()).or_insert_with(|| node.clone());
                }
                PyKind::Assign { targets, value } => {
                    for t in targets {
                        for id in names_assigned_target(t) {
                            top_level.entry(id).or_insert_with(|| value.clone());
                        }
                    }
                }
                PyKind::AnnAssign { target, value: Some(v), .. } => {
                    for id in names_assigned_target(target) {
                        top_level.entry(id).or_insert_with(|| v.clone());
                    }
                }
                _ => {}
            }
        }
        for node in &body {
            if let PyKind::FunctionDef { name, .. } = &node.kind {
                functions.entry(name.clone()).or_insert_with(|| node.clone());
            } else if let PyKind::ClassDef { body: cbody, .. } = &node.kind {
                for item in cbody {
                    if let PyKind::FunctionDef { name, .. } = &item.kind {
                        if !name.starts_with("test") {
                            functions.entry(name.clone()).or_insert_with(|| item.clone());
                        }
                    }
                }
            }
        }
        for node in walk_bfs(tree.as_ref()) {
            match &node.kind {
                PyKind::Import { names } => {
                    for (alias, module) in names {
                        if let Some(a) = alias {
                            imports.insert(a.clone(), (module.clone(), None));
                        } else {
                            let head = module.split('.').next().unwrap_or(module).to_string();
                            imports.insert(head.clone(), (head, None));
                        }
                    }
                }
                PyKind::ImportFrom { module, level, names } => {
                    if *level == 0 {
                        if let Some(m) = module {
                            for (alias_bound, orig) in names {
                                imports.insert(alias_bound.clone(), (m.clone(), Some(orig.clone())));
                            }
                        }
                    } else if *level > 0 {
                        let parts: Vec<&str> = path.split('/').collect();
                        let keep = parts.len().saturating_sub(*level);
                        let base = parts[..keep].join("/");
                        let base_mod = base.replace('/', ".");
                        let full = match module {
                            Some(m) if !m.is_empty() => format!("{}.{}", base_mod, m),
                            _ => base_mod,
                        };
                        for (alias_bound, orig) in names {
                            imports.insert(alias_bound.clone(), (format!(".{}", full), Some(orig.clone())));
                        }
                    }
                }
                _ => {}
            }
        }
        PythonModule { path, tree, functions, imports, top_level }
    }
}

fn names_assigned_target(node: &PyNode) -> Vec<String> {
    let mut out = Vec::new();
    for sub in walk_bfs(node) {
        if let PyKind::Name { id, .. } = &sub.kind { out.push(id.clone()); }
    }
    out
}

pub fn is_python_test_file(path: &str) -> bool {
    if !path.ends_with(".py") { return false; }
    if EXCLUDED_PREFIXES.iter().any(|p| path.starts_with(p)) { return false; }
    let name = path.rsplit('/').next().unwrap_or(path);
    if name == "conftest.py" { return false; }
    name.starts_with("test_") || name.ends_with("_test.py")
}

pub fn in_scope(path: &str) -> bool {
    if EXCLUDED_PREFIXES.iter().any(|p| path.starts_with(p)) { return false; }
    is_python_test_file(path) || crate::csharp::is_csharp_test_file(path)
}

pub struct Scanner {
    pub root: PathBuf,
    pub tests: usize,
    modules: HashMap<String, Option<Rc<PythonModule>>>,
    summaries: HashMap<usize, Summary>,
    resolve_cache: HashMap<(String, String), Option<String>>,
    patterns: Patterns,
    error: Option<ToolError>,
}

impl Scanner {
    pub fn new(root: &Path) -> Self {
        Scanner {
            root: root.to_path_buf(),
            tests: 0,
            modules: HashMap::new(),
            summaries: HashMap::new(),
            resolve_cache: HashMap::new(),
            patterns: Patterns::new(),
            error: None,
        }
    }

    pub fn module(&mut self, path: &str) -> Result<Option<Rc<PythonModule>>, ToolError> {
        if let Some(m) = self.modules.get(path) { return Ok(m.clone()); }
        let full = self.root.join(path);
        let bytes = fs::read(&full).map_err(|e| ToolError(format!("{}: {}", path, e)))?;
        let text_owned = String::from_utf8_lossy(&bytes).into_owned();
        let text = text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned);
        let parsed = parse_python(text);
        let result = parsed.map(|tree| Rc::new(PythonModule::new(path.to_string(), tree)));
        self.modules.insert(path.to_string(), result.clone());
        Ok(result)
    }

    pub fn resolve_module(&mut self, from_path: &str, dotted_name: &str) -> Option<String> {
        let dir = if let Some((d, _)) = from_path.rsplit_once('/') { d.to_string() } else { String::new() };
        let key = (dir, dotted_name.to_string());
        if let Some(v) = self.resolve_cache.get(&key) { return v.clone(); }
        let rel = dotted_name.trim_start_matches('.').replace('.', "/");
        let mut bases: Vec<String> = Vec::new();
        if dotted_name.starts_with('.') {
            bases.push(String::new());
        } else {
            let parts: Vec<&str> = from_path.split('/').collect();
            let dirparts = &parts[..parts.len().saturating_sub(1)];
            for i in (0..=dirparts.len()).rev() {
                bases.push(dirparts[..i].join("/"));
            }
        }
        let mut result: Option<String> = None;
        'outer: for base in bases {
            let stem = if base.is_empty() { rel.clone() } else { format!("{}/{}", base, rel) };
            for candidate in [format!("{}.py", stem), format!("{}/__init__.py", stem)] {
                if self.root.join(&candidate).is_file() {
                    result = Some(candidate);
                    break 'outer;
                }
            }
        }
        self.resolve_cache.insert(key, result.clone());
        result
    }

    fn conftests(&mut self, path: &str) -> Vec<Rc<PythonModule>> {
        let parts: Vec<&str> = path.split('/').collect();
        let dirparts = &parts[..parts.len().saturating_sub(1)];
        let mut found = Vec::new();
        for i in (0..=dirparts.len()).rev() {
            let mut cparts = dirparts[..i].to_vec();
            cparts.push("conftest.py");
            let candidate = cparts.join("/");
            if self.root.join(&candidate).is_file() {
                match self.module(&candidate) {
                    Ok(Some(m)) => found.push(m),
                    Ok(None) => {}
                    Err(e) => { if self.error.is_none() { self.error = Some(e); } }
                }
            }
        }
        found
    }

    fn helper_module(&mut self, path: Option<String>) -> Option<Rc<PythonModule>> {
        let p = path?;
        if !self.patterns.test_support.is_match(&p) { return None; }
        match self.module(&p) {
            Ok(v) => v,
            Err(e) => { if self.error.is_none() { self.error = Some(e); } None }
        }
    }

    fn lookup_helper(&mut self, module: &Rc<PythonModule>, call: &PyNode, params: &HashSet<String>) -> Option<(Rc<PythonModule>, Rc<PyNode>)> {
        let func = match &call.kind { PyKind::Call { func, .. } => func, _ => return None };
        let mut name: Option<String> = None;
        match &func.kind {
            PyKind::Name { id, .. } => name = Some(id.clone()),
            PyKind::Attribute { value, attr } => {
                if let PyKind::Name { id, .. } = &value.kind {
                    if id == "self" || id == "cls" {
                        name = Some(attr.clone());
                    } else if let Some((target, member)) = module.imports.get(id) {
                        let full = if let Some(m) = member { format!("{}.{}", target, m) } else { target.clone() };
                        if let Some(resolved) = self.resolve_module(&module.path, &full) {
                            if let Some(other) = self.helper_module(Some(resolved)) {
                                if other.functions.contains_key(attr) {
                                    let f = other.functions.get(attr).unwrap().clone();
                                    return Some((other, f));
                                }
                            }
                        }
                        return None;
                    }
                }
            }
            _ => {}
        }
        let name = name?;
        if module.functions.contains_key(&name) && !(name.starts_with("test") && !params.contains(&name)) {
            return Some((module.clone(), module.functions.get(&name).unwrap().clone()));
        }
        if let Some((target, Some(m))) = module.imports.get(&name) {
            if let Some(resolved) = self.resolve_module(&module.path, target) {
                if let Some(other) = self.helper_module(Some(resolved)) {
                    if other.functions.contains_key(m) {
                        let f = other.functions.get(m).unwrap().clone();
                        return Some((other, f));
                    }
                }
            }
        }
        for conftest in self.conftests(&module.path) {
            if conftest.functions.contains_key(&name) {
                let f = conftest.functions.get(&name).unwrap().clone();
                return Some((conftest, f));
            }
        }
        None
    }

    fn summarize(&mut self, module: &Rc<PythonModule>, fn_node: &Rc<PyNode>, depth: usize, stack: &[usize]) -> Summary {
        let fid = node_id(fn_node.as_ref());
        if !stack.is_empty() {
            if let Some(c) = self.summaries.get(&fid) { return c.clone(); }
        }
        let mut summary = Summary::default();
        let (params_vec, kwonly_vec, decorators) = match &fn_node.kind {
            PyKind::FunctionDef { params, kwonly, decorators, .. } => (params.clone(), kwonly.clone(), decorators.clone()),
            _ => (Vec::new(), Vec::new(), Vec::new()),
        };
        let params: HashSet<String> = params_vec.iter().chain(kwonly_vec.iter()).cloned().collect();
        let nodes = walk_bfs(fn_node.as_ref());
        for d in &decorators { self.decorator(d, &mut summary); }
        for node in &nodes {
            if let PyKind::With { items, body, .. } = &node.kind {
                for ctx in items.iter().map(|(c, _)| c) {
                    if matches!(&ctx.kind, PyKind::Call { .. }) && self.is_raises(ctx) {
                        for stmt in body {
                            for nm in names_in(stmt) { summary.raise_targets.insert(nm); }
                        }
                    }
                }
            }
        }
        for node in &nodes {
            if std::ptr::eq(*node, fn_node.as_ref()) { continue; }
            match &node.kind {
                PyKind::Assert { test, .. } => self.handle_assert(test, &mut summary),
                PyKind::Raise { exc: Some(exc), .. } => {
                    let target = if let PyKind::Call { func, .. } = &exc.kind { func.as_ref() } else { exc.as_ref() };
                    let dt = dotted(target);
                    let last = dt.split('.').next_back().unwrap_or("");
                    if last == "AssertionError" || last == "Failed" || dt.ends_with("fail.Exception") {
                        summary.strong += 1;
                    }
                }
                PyKind::Call { .. } => {
                    let mut new_stack = stack.to_vec();
                    new_stack.push(fid);
                    self._call(module, node, &mut summary, &params, depth, &new_stack);
                }
                _ => {}
            }
        }
        if !stack.is_empty() {
            self.summaries.insert(fid, summary.clone());
        }
        summary
    }

    fn decorator(&self, decorator: &PyNode, summary: &mut Summary) {
        let text = match &decorator.kind {
            PyKind::Call { func, .. } => dotted(func),
            _ => dotted(decorator),
        };
        if text.ends_with("mark.xfail") {
            let mut strict = false;
            if let PyKind::Call { keywords, .. } = &decorator.kind {
                for (k, v) in keywords {
                    if k.as_deref() == Some("strict") && matches!(&v.kind, PyKind::Constant { value: Const::Bool(true) }) {
                        strict = true;
                    }
                }
            }
            summary.xfail_loose = !strict;
        }
    }

    fn is_raises(&self, call: &PyNode) -> bool {
        if let PyKind::Call { func, .. } = &call.kind {
            let name = dotted(func);
            if name.ends_with("pytest.raises") || name.ends_with("pytest.warns") || name == "raises" {
                return true;
            }
            return UNITTEST_RAISES.contains(&call_name(call).as_str());
        }
        false
    }

    fn handle_assert(&self, test: &PyNode, summary: &mut Summary) {
        let has_reads = walk_bfs(test).into_iter().any(|sub| {
            if let PyKind::Attribute { attr, .. } = &sub.kind { MOCK_WIRING_READS.contains(&attr.as_str()) } else { false }
        });
        if has_reads {
            summary.wiring += 1;
        } else if is_weak_test(test) {
            summary.weak += 1;
        } else {
            summary.strong += 1;
        }
    }

    fn _call(&mut self, module: &Rc<PythonModule>, node: &PyNode, summary: &mut Summary, params: &HashSet<String>, depth: usize, stack: &[usize]) {
        let (func, args, keywords) = match &node.kind { PyKind::Call { func, args, keywords } => (func, args, keywords), _ => return };
        let name = call_name(node);
        let full = dotted(func);
        summary.calls.insert(name.clone());
        if keywords.iter().any(|(k, v)| k.as_deref() == Some("side_effect") && names_in(v).contains("AssertionError"))
            || (matches!(name.as_str(), "Mock" | "MagicMock" | "AsyncMock") && args.iter().any(|a| names_in(a).contains("AssertionError")))
        {
            summary.strong += 1;
        }
        if keywords.iter().any(|(k, v)| k.as_deref() == Some("check") && matches!(&v.kind, PyKind::Constant { value: Const::Bool(true) })) {
            summary.strong += 1;
        }
        if TIMEOUT_WAITS.contains(&name.as_str()) && (args.len() >= 2 || keywords.iter().any(|(k, _)| k.as_deref() == Some("timeout"))) {
            summary.strong += 1;
        }
        if name == "find" && (full == "hypothesis.find" || module.imports.get("find").map(|(t, _)| t.as_str()) == Some("hypothesis")) {
            summary.strong += 1;
        }
        if name == "xfail" && full.ends_with("pytest.xfail") { summary.xfail_loose = true; }
        if MOCK_WIRING_CALLS.contains(&name.as_str()) {
            summary.wiring += 1;
            return;
        }
        if self.is_raises(node) {
            summary.raises += 1;
            if let Some(arg) = args.get(1) {
                for nm in names_in(arg) { summary.raise_targets.insert(nm); }
            }
            return;
        }
        if full.ends_with("pytest.fail") || (name == "fail" && full.starts_with("self.")) {
            summary.strong += 1;
            return;
        }
        if full.starts_with("self.") && name.starts_with("assert") {
            let judged = name == "assertTrue" && !args.is_empty();
            let weak = if judged { is_weak_test(&args[0]) } else { UNITTEST_WEAK.contains(&name.as_str()) };
            if weak { summary.weak += 1; } else { summary.strong += 1; }
            return;
        }
        let helper = if depth > 0 { self.lookup_helper(module, node, params) } else { None };
        if let Some((helper_module, helper_fn)) = &helper {
            let hid = node_id(helper_fn.as_ref());
            if !stack.contains(&hid) {
                let mut new_stack = stack.to_vec();
                let sub = self.summarize(helper_module, helper_fn, depth - 1, &new_stack);
                new_stack.clear();
                if sub.asserts() > 0 {
                    summary.merge_helper(&sub);
                    if sub.raises > 0 {
                        for arg in args.iter().chain(keywords.iter().map(|(_, v)| v)) {
                            for nm in names_in(arg) { summary.raise_targets.insert(nm); }
                        }
                    }
                    return;
                }
            }
        }
        let bare = name.trim_start_matches('_');
        if (self.patterns.raising_call.is_match(bare) || name == "verify" || name == "check")
            && (helper.is_none() || self.patterns.raising_call.is_match(bare))
        {
            summary.strong += 1;
        }
    }

    fn is_repo_import(&mut self, module: &Rc<PythonModule>, name: &str) -> bool {
        if let Some((target, member)) = module.imports.get(name) {
            if target.starts_with('.') { return true; }
            if self.resolve_module(&module.path, target).is_some() { return true; }
            if let Some(m) = member {
                if self.resolve_module(&module.path, &format!("{}.{}", target, m)).is_some() { return true; }
            }
            let head = target.split('.').next().unwrap_or(target);
            return !EXTERNAL_ROOTS.contains(&head);
        }
        false
    }

    fn production_reach(&mut self, module: &Rc<PythonModule>, owner: Option<&Rc<PyNode>>, fn_node: &Rc<PyNode>) -> &'static str {
        let mut decorators: Vec<&Rc<PyNode>> = Vec::new();
        if let PyKind::FunctionDef { decorators: d, .. } = &fn_node.kind { decorators.extend(d.iter()); }
        if let Some(o) = owner {
            if let PyKind::ClassDef { decorators: d, .. } = &o.kind { decorators.extend(d.iter()); }
        }
        let mut data: HashSet<String> = HashSet::new();
        for dec in &decorators {
            if let PyKind::Call { func, args, .. } = &dec.kind {
                if dotted(func).ends_with("parametrize") && !args.is_empty() {
                    if let Some(s) = const_str(&args[0]) {
                        for part in s.split(',') { data.insert(part.trim().to_string()); }
                    } else if let PyKind::List { elts } | PyKind::Tuple { elts } = &args[0].kind {
                        for e in elts {
                            if let Some(s) = const_str(e) { data.insert(s.to_string()); }
                        }
                    }
                }
            }
        }
        let (args_names, mut methods_map): (Vec<String>, HashMap<String, &Rc<PyNode>>) = {
            let mut an = Vec::new();
            if let PyKind::FunctionDef { params, kwonly, .. } = &fn_node.kind {
                an.extend(params.iter().cloned());
                an.extend(kwonly.iter().cloned());
            }
            let mut mm = HashMap::new();
            if let Some(o) = owner {
                if let PyKind::ClassDef { body, .. } = &o.kind {
                    for item in body {
                        if let PyKind::FunctionDef { name, .. } = &item.kind {
                            mm.entry(name.clone()).or_insert(item);
                        }
                    }
                }
            }
            (an, mm)
        };
        let arg_set: HashSet<String> = args_names.into_iter().filter(|a| a != "self" && a != "cls").collect();
        let mut has_non_builtin = false;
        for a in &arg_set {
            if !BUILTIN_FIXTURES.contains(&a.as_str()) && !data.contains(a) {
                has_non_builtin = true;
                break;
            }
        }
        if has_non_builtin { return "production"; }
        let mut stack: Vec<&PyNode> = vec![fn_node.as_ref()];
        let mut seen: HashSet<usize> = HashSet::new();
        let mut source = false;
        let mut reads = false;
        let mut scans = false;
        let mut fixture = false;
        let mut artifact = false;
        while let Some(node) = stack.pop() {
            let nid = node_id(node);
            if seen.contains(&nid) { continue; }
            seen.insert(nid);
            let bound = bound_names(node);
            for sub in walk_bfs(node) {
                let mut parts: Vec<&PyNode> = Vec::new();
                match &sub.kind {
                    PyKind::BinOp { left, op, right } if op == "/" => {
                        parts.push(left.as_ref());
                        parts.push(right.as_ref());
                    }
                    PyKind::Call { args, .. } if PATH_CALLS.contains(&call_name(sub).as_str()) => {
                        parts.extend(args.iter().map(|x| x.as_ref()));
                    }
                    _ => {}
                }
                for part in parts {
                    if let Some(s) = const_str(part) {
                        if self.patterns.source_suffix.is_match(s) { source = true; }
                        if self.patterns.fixture_words.is_match(s) { fixture = true; }
                        if self.patterns.artifact_words.is_match(s) { artifact = true; }
                    }
                }
                if let PyKind::Call { func, .. } = &sub.kind {
                    let cn = call_name(sub);
                    if SOURCE_READS.contains(&cn.as_str()) { reads = true; }
                    if TREE_SCANS.contains(&cn.as_str()) { scans = true; }
                    if let PyKind::Name { id, .. } = &func.kind {
                        if DYNAMIC_CALLS.contains(&id.as_str()) { return "production"; }
                    }
                }
                if let PyKind::Attribute { value, attr } = &sub.kind {
                    if let PyKind::Name { id, .. } = &value.kind {
                        if id == "self" || id == "cls" {
                            if let Some(m) = methods_map.get(attr) {
                                stack.push(m);
                            } else {
                                return "production";
                            }
                            continue;
                        }
                    }
                }
                if let PyKind::Name { id, ctx: Ctx::Load } = &sub.kind {
                    if bound.contains(id) { continue; }
                    let name = id.as_str();
                    if MODULE_DUNDERS.contains(&name) { continue; }
                    if PY_BUILTIN_CALLS.contains(&name) && !module.top_level.contains_key(name) { continue; }
                    if module.imports.contains_key(name) {
                        if self.is_repo_import(module, name) {
                            return "production";
                        }
                        let target = &module.imports.get(name).unwrap().0;
                        let head = target.split('.').next().unwrap_or(target);
                        if BOUNDARY_MODULES.contains(&head) && !matches!(head, "os" | "tempfile" | "glob" | "shutil" | "platform") {
                            return "production";
                        }
                    } else if let Some(target) = module.top_level.get(name) {
                        match &target.kind {
                            PyKind::FunctionDef { params, posonly, kwonly, .. } => {
                                let is_local = is_local_code(params, posonly, kwonly, target);
                                if is_local { return "production"; }
                                stack.push(target.as_ref());
                            }
                            PyKind::Call { func, .. } if call_name(func) == "compile" => return "production",
                            _ => stack.push(target.as_ref()),
                        }
                    } else {
                        return "production";
                    }
                }
            }
        }
        let _ = &mut methods_map;
        if artifact || scans { return "lint"; }
        if source && reads { return "grep"; }
        if reads && !fixture { "data" } else { "none" }
    }

    pub fn python_findings(&mut self, path: &str) -> Result<Vec<Finding>, ToolError> {
        let module = match self.module(path)? { Some(m) => m, None => return Ok(Vec::new()) };
        let raw_tests = python_tests(&module);
        self.tests += raw_tests.len();
        let mut summaries: Vec<Summary> = Vec::new();
        for (_, fn_node) in &raw_tests {
            let summary = self.summarize(&module, fn_node, HELPER_DEPTH, &[]);
            summaries.push(summary);
        }
        let mut raise_targets: HashSet<String> = HashSet::new();
        for s in &summaries { for n in &s.raise_targets { raise_targets.insert(n.clone()); } }
        let mut found: Vec<Finding> = Vec::new();
        for ((name, fn_node), summary) in raw_tests.iter().zip(summaries.iter()) {
            let fn_nodes: Vec<&PyNode> = walk_bfs(fn_node.as_ref());
            let mut rules: Vec<(String, usize)> = Vec::new();
            let fn_line = fn_node.line;
            if summary.xfail_loose { rules.push(("py-xfail-non-strict".into(), fn_line)); }
            if summary.asserts() == 0 {
                let non_builtin_calls: HashSet<String> = summary.calls.iter().filter(|c| !PY_BUILTIN_CALLS.contains(&c.as_str())).cloned().collect();
                if non_builtin_calls.intersection(&raise_targets).next().is_none() {
                    rules.push(("py-no-assert".into(), fn_line));
                }
            } else {
                if summary.weak > 0 && !(summary.strong > 0 || summary.raises > 0 || summary.wiring > 0) {
                    rules.push(("py-weak-only".into(), fn_line));
                }
                let mut owner: Option<Rc<PyNode>> = None;
                if name.contains("::") {
                    let cls = name.split("::").next().unwrap_or("");
                    if let Some(t) = module.top_level.get(cls) {
                        if matches!(&t.kind, PyKind::ClassDef { .. }) { owner = Some(t.clone()); }
                    }
                }
                let reach = self.production_reach(&module, owner.as_ref(), fn_node);
                let greps: Vec<&PyNode> = fn_nodes.iter().filter_map(|n| if let PyKind::Assert { test, .. } = &n.kind { Some(test.as_ref()) } else { None }).collect();
                if (reach == "grep" || summary.calls.contains("getsource"))
                    && !greps.is_empty() && greps.iter().all(|t| is_grep_assert(t))
                {
                    rules.push(("py-source-grep".into(), fn_line));
                }
            }
            if let Some(line) = cannot_fail_line(&fn_nodes) {
                rules.push(("py-cannot-fail".into(), line));
            }
            for (rule, line) in rules {
                found.push(Finding {
                    path: path.to_string(),
                    test: name.clone(),
                    line,
                    hint: hint_for(&rule).to_string(),
                    rule: rule.clone(),
                    category: category_for(&rule).map(|s| s.to_string()),
                });
            }
        }
        if !path.ends_with("/conftest.py") && path != "conftest.py" {
            self.modules.remove(path);
        }
        self.summaries.clear();
        if let Some(e) = self.error.take() { return Err(e); }
        Ok(found)
    }

    pub fn scan_file(&mut self, path: &str) -> Result<Vec<Finding>, ToolError> {
        if is_python_test_file(path) {
            return self.python_findings(path);
        }
        if crate::csharp::is_csharp_test_file(path) {
            let full = self.root.join(path);
            let bytes = fs::read(&full).map_err(|e| ToolError(format!("{}: {}", path, e)))?;
            let text_owned = String::from_utf8_lossy(&bytes).into_owned();
            let text = text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned);
            self.tests += crate::csharp::count_test_methods_in_csharp(text);
        }
        Ok(Vec::new())
    }
}

fn is_local_code(params: &[String], posonly: &[String], kwonly: &[String], node: &PyNode) -> bool {
    let has_args = !params.is_empty() || !posonly.is_empty() || !kwonly.is_empty();
    if !has_args { return false; }
    let mut reads = false;
    for sub in walk_bfs(node) {
        if let PyKind::Call { .. } = &sub.kind {
            let cn = call_name(sub);
            if SOURCE_READS.contains(&cn.as_str()) || cn == "load" || cn == "safe_load" { reads = true; break; }
        }
    }
    !reads
}

fn python_tests(module: &Rc<PythonModule>) -> Vec<(String, Rc<PyNode>)> {
    let mut out = Vec::new();
    let body = match &module.tree.kind { PyKind::Module { body } => body, _ => return out };
    for node in body {
        match &node.kind {
            PyKind::FunctionDef { name, decorators, .. } if name.starts_with("test") => {
                if !is_fixture(decorators) { out.push((name.clone(), node.clone())); }
            }
            PyKind::ClassDef { body: cbody, .. } => {
                for item in cbody {
                    if let PyKind::FunctionDef { name, decorators, .. } = &item.kind {
                        if name.starts_with("test") && !is_fixture(decorators) {
                            let cname = match &node.kind { PyKind::ClassDef { name, .. } => name.clone(), _ => String::new() };
                            out.push((format!("{}::{}", cname, name), item.clone()));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn is_fixture(decorators: &[Rc<PyNode>]) -> bool {
    decorators.iter().any(|d| {
        let text = match &d.kind { PyKind::Call { func, .. } => dotted(func), _ => dotted(d) };
        text.split('.').next_back().unwrap_or("") == "fixture"
    })
}

fn names_in(node: &PyNode) -> HashSet<String> {
    let mut out = HashSet::new();
    for sub in walk_bfs(node) {
        match &sub.kind {
            PyKind::Call { .. } => {
                let n = call_name(sub);
                if !n.is_empty() { out.insert(n); }
            }
            PyKind::Name { id, .. } => { out.insert(id.clone()); }
            PyKind::Attribute { attr, .. } => { out.insert(attr.clone()); }
            _ => {}
        }
    }
    out
}

fn is_weak_test(test: &PyNode) -> bool {
    match &test.kind {
        PyKind::BoolOp { op: BoolOpKind::And, values } => values.iter().all(|v| is_weak_test(v)),
        PyKind::Constant { .. } => true,
        PyKind::Compare { left, ops, comparators } if ops.len() == 1 && comparators.len() == 1 => {
            let op = ops[0];
            let right = &comparators[0];
            if op == CmpOp::IsNot && const_is_none(right) { return true; }
            if let PyKind::Call { .. } = &left.kind {
                if call_name(left) == "len" {
                    if let Some(v) = const_num_value(right) {
                        if (op == CmpOp::Gt && v == 0.0)
                            || (op == CmpOp::GtE && v == 1.0)
                            || (op == CmpOp::NotEq && v == 0.0)
                        { return true; }
                    }
                }
            }
            false
        }
        PyKind::Call { func, .. } => {
            if let PyKind::Name { id, .. } = &func.kind {
                matches!(id.as_str(), "isinstance" | "callable" | "hasattr")
            } else { false }
        }
        _ => false,
    }
}

fn const_num_value(node: &PyNode) -> Option<f64> {
    match &node.kind {
        PyKind::Constant { value } => match value {
            Const::Int(i) => Some(*i as f64),
            Const::Float(f) => Some(*f),
            Const::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        },
        _ => None,
    }
}

fn negates(a: &PyNode, b: &PyNode) -> bool {
    if let PyKind::UnaryOp { op, operand } = &a.kind {
        if op == "Not" && dump_eq(operand, b) { return true; }
    }
    if let (PyKind::Compare { left: al, ops: ao, comparators: ac }, PyKind::Compare { left: bl, ops: bo, comparators: bc }) = (&a.kind, &b.kind) {
        if ao.len() == 1 && bo.len() == 1 && ac.len() == 1 && bc.len() == 1 {
            let opposite = matches!((ao[0], bo[0]), (CmpOp::Is, CmpOp::IsNot) | (CmpOp::IsNot, CmpOp::Is) | (CmpOp::Eq, CmpOp::NotEq) | (CmpOp::NotEq, CmpOp::Eq) | (CmpOp::In, CmpOp::NotIn) | (CmpOp::NotIn, CmpOp::In));
            return opposite && dump_eq(al, bl) && dump_eq(&ac[0], &bc[0]);
        }
    }
    false
}

pub fn is_always_true(test: &PyNode) -> bool {
    match &test.kind {
        PyKind::Constant { value } => value.truthy(),
        PyKind::Tuple { elts } => !elts.is_empty(),
        PyKind::BoolOp { op: BoolOpKind::Or, values } => {
            if values.iter().any(|v| matches!(&v.kind, PyKind::Constant { value } if value.truthy())) { return true; }
            for a in values {
                for b in values {
                    if negates(a, b) { return true; }
                }
            }
            false
        }
        PyKind::Compare { left, ops, comparators } if ops.len() == 1 && comparators.len() == 1 => {
            let mut l = left;
            let mut op = ops[0];
            let mut r = &comparators[0];
            if matches!(op, CmpOp::Lt | CmpOp::LtE) {
                std::mem::swap(&mut l, &mut r);
                op = if op == CmpOp::Lt { CmpOp::Gt } else { CmpOp::GtE };
            }
            if let PyKind::Call { .. } = &l.kind {
                if call_name(l) == "len" {
                    let txt = ast_unparse_basic(r);
                    return (op == CmpOp::GtE && txt == "0") || (op == CmpOp::Gt && txt == "-1");
                }
            }
            false
        }
        PyKind::Call { .. } => {
            if call_name(test) == "isinstance" {
                if let PyKind::Call { args, .. } = &test.kind {
                    if args.len() == 2 {
                        let value = &args[0];
                        let kind = &args[1];
                        if let PyKind::Call { func, args: kargs, .. } = &kind.kind {
                            if call_name(kind) == "type" && matches!(&func.kind, PyKind::Name { id, .. } if id == "type") && kargs.len() == 1 {
                                return dump_eq(&kargs[0], value);
                            }
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

pub fn cannot_fail_line(nodes: &[&PyNode]) -> Option<usize> {
    let marker_ok = nodes.iter().any(|n| {
        matches!(&n.kind, PyKind::Raise { .. })
            || (matches!(n.kind, PyKind::Call { .. }) && call_name(n) == "fail")
            || matches!(&n.kind, PyKind::Assert { test, .. } if matches!(&test.kind, PyKind::Constant { value } if !value.truthy()))
    });
    let mut lines: Vec<usize> = Vec::new();
    for node in nodes {
        let mut test: Option<Rc<PyNode>> = None;
        match &node.kind {
            PyKind::Assert { test: t, .. } => test = Some(t.clone()),
            PyKind::Call { args, .. } if !args.is_empty() => {
                let name = call_name(node);
                if name == "assertTrue" {
                    test = Some(args[0].clone());
                } else if (name == "assertGreaterEqual" || name == "assertGreater") && args.len() >= 2 {
                    let op = if name == "assertGreaterEqual" { CmpOp::GtE } else { CmpOp::Gt };
                    let line = node.line;
                    test = Some(mk(PyKind::Compare { left: args[0].clone(), ops: vec![op], comparators: vec![args[1].clone()] }, line, line, 0, 0));
                }
            }
            _ => {}
        }
        if let Some(t) = test {
            if marker_ok && matches!(&t.kind, PyKind::Constant { .. }) { continue; }
            if is_always_true(&t) { lines.push(node.line); }
        }
    }
    lines.into_iter().min()
}

fn is_grep_operand(node: &PyNode) -> bool {
    match &node.kind {
        PyKind::Constant { value: Const::Int(_) | Const::Str(_) } => true,
        PyKind::List { elts } | PyKind::Tuple { elts } => elts.iter().all(|e| is_grep_operand(e)),
        PyKind::Call { args, .. } => {
            let name = call_name(node);
            if matches!(name.as_str(), "count" | "index" | "find" | "rfind" | "rindex" | "search" | "findall" | "match") && !args.is_empty() {
                return is_literal_text(&args[0]);
            }
            if name == "len" && !args.is_empty() {
                return is_grep_operand(&args[0]);
            }
            false
        }
        _ => false,
    }
}

pub fn is_grep_assert(test: &PyNode) -> bool {
    match &test.kind {
        PyKind::UnaryOp { op, operand } if op == "Not" => is_grep_assert(operand),
        PyKind::BoolOp { values, .. } => values.iter().all(|v| is_grep_assert(v)),
        PyKind::Call { args, .. } => {
            let name = call_name(test);
            if matches!(name.as_str(), "search" | "match" | "fullmatch" | "findall") && !args.is_empty() {
                return is_literal_text(&args[0]);
            }
            (name == "exists" || name == "is_file" || name == "is_dir") && args_is_empty(test)
        }
        PyKind::Compare { left, ops, comparators } if ops.len() == 1 && comparators.len() == 1 => {
            let op = ops[0];
            if op == CmpOp::In || op == CmpOp::NotIn {
                return is_literal_text(left);
            }
            is_grep_operand(left) && is_grep_operand(&comparators[0])
        }
        _ => false,
    }
}

fn args_is_empty(node: &PyNode) -> bool {
    matches!(&node.kind, PyKind::Call { args, .. } if args.is_empty())
}

fn bound_names(node: &PyNode) -> HashSet<String> {
    let mut out = HashSet::new();
    let root_ptr = node_id(node);
    for sub in walk_bfs(node) {
        match &sub.kind {
            PyKind::Name { id, ctx } if matches!(ctx, Ctx::Store | Ctx::Del) => { out.insert(id.clone()); }
            PyKind::FunctionDef { params, posonly, kwonly, vararg, kwarg, name, .. } => {
                for p in params.iter().chain(posonly.iter()).chain(kwonly.iter()) { out.insert(p.clone()); }
                if let Some(v) = vararg { out.insert(v.clone()); }
                if let Some(v) = kwarg { out.insert(v.clone()); }
                if node_id(sub) != root_ptr { out.insert(name.clone()); }
            }
            PyKind::Lambda { params, posonly, kwonly, vararg, kwarg, .. } => {
                for p in params.iter().chain(posonly.iter()).chain(kwonly.iter()) { out.insert(p.clone()); }
                if let Some(v) = vararg { out.insert(v.clone()); }
                if let Some(v) = kwarg { out.insert(v.clone()); }
            }
            PyKind::ClassDef { name, .. } => {
                if node_id(sub) != root_ptr { out.insert(name.clone()); }
            }
            PyKind::ExceptHandler { name: Some(n), .. } => { out.insert(n.clone()); }
            _ => {}
        }
    }
    out
}
