#!/usr/bin/env node
// Milestone 4.3 (v4.0 hardened): TypeScript/JavaScript gate host with:
// - Vitest transform pipeline (handles tsconfig paths, .tsx/JSX, CSS, vi.mock) when installed
// - Zero-dep Node loader fallback with tsconfig.json alias/extensionless/CSS-stub resolution
// - Two-stage (Stage A -> Stage B) tracing and budget-expiry soundness (Priority 1)
import { registerHooks, stripTypeScriptTypes } from 'node:module';
import { spawn } from 'node:child_process';
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const SELF = fileURLToPath(import.meta.url);
const ASSET_EXTS = new Set([
  '.css', '.scss', '.sass', '.less', '.svg', '.png', '.jpg', '.jpeg', '.webp', '.gif', '.woff', '.woff2',
]);
const RESOLVE_EXTS = ['', '.ts', '.tsx', '.mts', '.cts', '.js', '.mjs', '.cjs', '/index.ts', '/index.tsx', '/index.js', '/index.mjs'];

function splitTestId(testId) {
  const idx = testId.indexOf('::');
  if (idx >= 0) return [testId.slice(0, idx), testId.slice(idx + 2)];
  return [testId, null];
}

function normRel(root, rel) {
  return path.relative(root, path.resolve(root, rel)).split(path.sep).join('/');
}

function moduleFormat(filePath, source) {
  const ext = path.extname(filePath);
  if (ext === '.cjs') return 'commonjs';
  if (ext === '.mjs' || ext === '.mts') return 'module';
  if (ext === '.js') {
    if (/\brequire\s*\(/.test(source) && !/^\s*(?:import|export)\b/m.test(source)) return 'commonjs';
  }
  return 'module';
}

function loadTsConfigPaths(root) {
  const cfgPath = path.join(root, 'tsconfig.json');
  if (!existsSync(cfgPath)) return { baseDir: root, mappings: [] };
  try {
    let raw = readFileSync(cfgPath, 'utf8');
    // Strip single-line and block comments and trailing commas safely enough for tsconfig.json.
    raw = raw.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:\\])\/\/.*$/gm, '$1').replace(/,\s*([}\]])/g, '$1');
    const parsed = JSON.parse(raw);
    const co = parsed.compilerOptions || {};
    const baseDir = co.baseUrl ? path.resolve(root, co.baseUrl) : root;
    const mappings = [];
    for (const [pattern, targets] of Object.entries(co.paths || {})) {
      if (!Array.isArray(targets) || targets.length === 0) continue;
      mappings.push({ pattern, targets: targets.map((t) => String(t)) });
    }
    return { baseDir, mappings };
  } catch {
    return { baseDir: root, mappings: [] };
  }
}

function resolveCandidateFile(basePath) {
  for (const ext of RESOLVE_EXTS) {
    const cand = basePath + ext;
    try {
      if (existsSync(cand) && statSync(cand).isFile()) return cand;
    } catch { /* ignore */ }
  }
  return null;
}

function resolveWithTsConfig(specifier, parentFile, tsConfig) {
  const ext = path.extname(specifier).toLowerCase();
  if (ASSET_EXTS.has(ext)) return 'ta-asset://stub';

  if (specifier.startsWith('./') || specifier.startsWith('../')) {
    const base = path.resolve(path.dirname(parentFile), specifier);
    const found = resolveCandidateFile(base);
    if (found) return pathToFileURL(found).href;
    return null;
  }

  for (const { pattern, targets } of tsConfig.mappings) {
    if (pattern.includes('*')) {
      const [pre, post] = pattern.split('*');
      if (specifier.startsWith(pre) && specifier.endsWith(post)) {
        const star = specifier.slice(pre.length, specifier.length - post.length);
        for (const t of targets) {
          const targetRel = t.replace('*', star);
          const found = resolveCandidateFile(path.resolve(tsConfig.baseDir, targetRel));
          if (found) return pathToFileURL(found).href;
        }
      }
    } else if (specifier === pattern) {
      for (const t of targets) {
        const found = resolveCandidateFile(path.resolve(tsConfig.baseDir, t));
        if (found) return pathToFileURL(found).href;
      }
    }
  }
  return null;
}

function preamble() {
  return [
    'const __taS = globalThis.__TA_STATE__;',
    'function __taReach(id) { __taS.prod++; if (__taS.active === 0) __taS.hits.add(id); return __taS.active === id; }',
    'function __taProdHit() { __taS.prod++; }',
    'function __taAssertHit() { __taS.asserts++; }',
    '',
  ].join('\n');
}

function vitestPreamble() {
  return [
    "import { appendFileSync as __taAppend } from 'node:fs';",
    'function __taReach(id) {',
    '  const active = Number(process.env.TA_MUTANT_ID || 0);',
    '  if (active === 0 && process.env.TA_HIT_FILE) {',
    "    try { __taAppend(process.env.TA_HIT_FILE, String(id) + '\\n'); } catch {}",
    '  }',
    '  return active === id;',
    '}',
    '',
  ].join('\n');
}

function applySites(source, sites) {
  let out = source;
  // Apply from highest byte_span offset downward when spans match; fall back to indexOf.
  const ordered = [...sites].sort((a, b) => ((b.byte_span?.[0] ?? 0) - (a.byte_span?.[0] ?? 0)));
  for (const site of ordered) {
    const replacement = `(__taReach(${site.site_id}) ? (${site.after}) : (${site.before}))`;
    const span = site.byte_span;
    if (Array.isArray(span) && span.length === 2 && span[0] < span[1] && span[1] <= out.length && out.slice(span[0], span[1]) === site.before) {
      out = out.slice(0, span[0]) + replacement + out.slice(span[1]);
      continue;
    }
    const idx = out.indexOf(site.before);
    if (idx < 0) continue;
    out = out.slice(0, idx) + replacement + out.slice(idx + site.before.length);
  }
  return out;
}

function instrumentAssertions(source) {
  let out = source;
  out = out.replace(/\bassert\s*\(/g, '(__taAssertHit(), assert)(');
  out = out.replace(/\bassert(\.[A-Za-z_$][\w$]*)\s*\(/g, '(__taAssertHit(), assert$1)(');
  out = out.replace(/\bexpect\s*\(/g, '(__taAssertHit(), expect)(');
  return out;
}

function isTestPath(root, filePath, jobTestFile) {
  if (filePath === jobTestFile) return true;
  return /\.(test|spec)\.[^.]+$/.test(path.basename(filePath));
}

async function runWorkerJob(job) {
  const { root, plan, test_id: testId, mutant_id: mutantId } = job;
  globalThis.__TA_STATE__ = {
    active: Number(mutantId ?? 0),
    hits: new Set(),
    prod: 0,
    asserts: 0,
  };
  const [relFile, fnName] = splitTestId(testId);
  const jobTestFile = path.resolve(root, relFile);
  const tsConfig = loadTsConfigPaths(root);
  const sitesByFile = new Map();
  for (const site of plan.sites ?? []) {
    const abs = path.resolve(root, site.file_path);
    const list = sitesByFile.get(abs) ?? [];
    list.push(site);
    sitesByFile.set(abs, list);
  }

  registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier.startsWith('node:') || specifier === 'ta-asset://stub') {
        return nextResolve(specifier, context);
      }
      const parentFile = context.parentURL && context.parentURL.startsWith('file://')
        ? fileURLToPath(context.parentURL)
        : jobTestFile;
      const mapped = resolveWithTsConfig(specifier, parentFile, tsConfig);
      if (mapped) {
        return { url: mapped, shortCircuit: true };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (url === 'ta-asset://stub') {
        return { format: 'module', source: 'export default "";', shortCircuit: true };
      }
      if (!url.startsWith('file://')) return nextLoad(url, context);
      const filePath = fileURLToPath(url);
      const rel = normRel(root, filePath);
      if (rel.startsWith('..')) return nextLoad(url, context);
      const ext = path.extname(filePath);
      if (!['.ts', '.tsx', '.mts', '.cts', '.js', '.mjs', '.cjs'].includes(ext)) {
        return nextLoad(url, context);
      }
      const sites = sitesByFile.get(filePath) ?? [];
      const isTest = isTestPath(root, filePath, jobTestFile);
      const needsTsStrip = ['.ts', '.tsx', '.mts', '.cts'].includes(ext);
      if (sites.length === 0 && !isTest && !needsTsStrip) return nextLoad(url, context);
      let source = readFileSync(filePath, 'utf8');
      if (needsTsStrip) {
        try {
          source = stripTypeScriptTypes(source);
        } catch {
          // Leave source as-is; Node will surface the syntax error.
        }
      }
      if (sites.length > 0) source = applySites(source, sites);
      if (isTest) source = instrumentAssertions(source);
      const format = ext === '.cjs' ? 'commonjs' : moduleFormat(filePath, source);
      const header = (sites.length > 0 || isTest) ? preamble() : '';
      return { format, source: header + source, shortCircuit: true };
    },
  });

  const started = Date.now();
  let ok = true;
  let exceptionName = null;
  let exceptionMessage = null;
  let skipped = false;
  try {
    const mod = await import(pathToFileURL(jobTestFile).href);
    if (fnName) {
      const fn = mod[fnName] ?? (mod.default && mod.default[fnName]);
      if (typeof fn !== 'function') throw new Error('test function not found: ' + testId);
      const result = await fn();
      if (result && result.skip === true) skipped = true;
    } else if (typeof mod.default === 'function') {
      const result = await mod.default();
      if (result && result.skip === true) skipped = true;
    }
  } catch (err) {
    ok = false;
    exceptionName = err && err.name ? err.name : 'Error';
    exceptionMessage = err && err.message ? String(err.message) : String(err);
  }
  const st = globalThis.__TA_STATE__;
  process.stdout.write(
    JSON.stringify({
      ok,
      skipped,
      exception_name: exceptionName,
      exception_message: exceptionMessage,
      prod_frames_hit: st.prod,
      assertions_executed: st.asserts,
      reached_site_ids: [...st.hits].sort((a, b) => a - b),
      elapsed_ms: Date.now() - started,
    }) + '\n',
  );
}

function runProbe(root, plan, testId, mutantId, timeoutMs) {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, ['--no-warnings', SELF, '--worker'], {
      cwd: root,
      env: { ...process.env, TA_MUTANT_ID: String(mutantId), NODE_NO_WARNINGS: '1' },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let out = '';
    let stderr = '';
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try { child.kill('SIGKILL'); } catch { /* already gone */ }
    }, Math.max(1, timeoutMs));
    child.stdout.on('data', (d) => { out += d.toString(); });
    child.stderr.on('data', (d) => { stderr += d.toString(); });
    const finish = (value) => {
      clearTimeout(timer);
      resolve(value);
    };
    child.on('error', () => {
      finish({
        ok: false, skipped: false, exception_name: 'WorkerError', exception_message: stderr,
        prod_frames_hit: 0, assertions_executed: 0, reached_site_ids: [], elapsed_ms: 0, timed_out: timedOut,
      });
    });
    child.on('close', () => {
      if (timedOut) {
        return finish({
          ok: false, skipped: false, exception_name: null, exception_message: 'timeout',
          prod_frames_hit: 0, assertions_executed: 0, reached_site_ids: [], elapsed_ms: timeoutMs, timed_out: true,
        });
      }
      const line = out.trim().split('\n').filter(Boolean).pop();
      try {
        const parsed = JSON.parse(line);
        finish({ ...parsed, timed_out: false });
      } catch {
        finish({
          ok: false, skipped: false, exception_name: 'WorkerProtocolError', exception_message: stderr,
          prod_frames_hit: 0, assertions_executed: 0, reached_site_ids: [], elapsed_ms: 0, timed_out: false,
        });
      }
    });
    child.stdin.end(JSON.stringify({ root, plan, test_id: testId, mutant_id: mutantId }));
  });
}

function mapRawOutcome(result) {
  if (result.timed_out) return 'TimedOut';
  if (result.ok) return 'Passed';
  const name = result.exception_name ?? '';
  if (name === 'AssertionError' || name === 'JestAssertionError' || name.endsWith('AssertionError')) {
    return 'AssertionFailure';
  }
  if (name === 'TypeError') return 'GuardedDownstreamException';
  return 'OtherCrash';
}

function classifyRaw(role, raw) {
  if (raw === 'Passed') return 'Survived';
  if (raw === 'AssertionFailure') return { AssertKill: { via_guard_fallthrough: false } };
  if (raw === 'GuardedDownstreamException') {
    if (role === 'DefensiveGuard') return { AssertKill: { via_guard_fallthrough: true } };
    return 'CrashOrTimeout';
  }
  return 'CrashOrTimeout';
}

function rollupVerdict(role, reachedCount, probes, cone) {
  if (reachedCount === 0) {
    if (cone === 'Complete' || (cone && cone.Complete !== undefined)) return 'UncoveredInScopedSuite';
    const skipped = (cone && cone.Partial && cone.Partial.skipped_targets) || [];
    return { UncoveredOutsideScope: { skipped_targets: skipped } };
  }
  const probesRun = probes.length;
  const killer = probes.find((p) => typeof p.outcome === 'object' && p.outcome.AssertKill);
  if (killer) {
    return { Killed: { killer_test: killer.test_id, probes_run: probesRun } };
  }
  if (probes.some((p) => p.outcome === 'Survived')) {
    return { PseudoTestedSurvived: { reached_count: reachedCount, probes_run: probesRun } };
  }
  const crasher = probes.find((p) => p.outcome === 'CrashOrTimeout');
  if (crasher) {
    if (role === 'Standard') {
      return { PseudoTestedCrashOnly: { reached_count: reachedCount, crashing_test: crasher.test_id } };
    }
    return { VerificationInconclusive: { reason: 'GateBudgetExceeded' } };
  }
  return { VerificationInconclusive: { reason: 'GateBudgetExceeded' } };
}

function hasStaticSutRef(root, testId) {
  const [relFile] = splitTestId(testId);
  try {
    const src = readFileSync(path.resolve(root, relFile), 'utf8');
    const re = /(?:from\s+|import\s*\(\s*|require\s*\(\s*)['"]([^'"]+)['"]/g;
    let m;
    while ((m = re.exec(src)) !== null) {
      const spec = m[1];
      if (!spec.startsWith('node:') && !spec.startsWith('assert') && !spec.startsWith('vitest')) return true;
    }
  } catch { /* unreadable test file */ }
  return false;
}

// ---------------------------------------------------------------------------
// Vitest transform pipeline (handles Vite aliases, .tsx/JSX, CSS, vi.mock)

function findVitestBin(root) {
  let dir = path.resolve(root);
  for (let i = 0; i < 4; i++) {
    const cand = path.join(dir, 'node_modules', '.bin', 'vitest');
    if (existsSync(cand)) return cand;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return null;
}

function shouldUseVitest(root, plan, vitestBin) {
  if (!vitestBin) return false;
  const cfgNames = [
    'vitest.config.ts', 'vitest.config.mts', 'vitest.config.js', 'vitest.config.mjs',
    'vite.config.ts', 'vite.config.mts', 'vite.config.js', 'vite.config.mjs',
  ];
  if (cfgNames.some((c) => existsSync(path.join(root, c)))) return true;
  const allPaths = [
    ...(plan.trace_test_files || []),
    ...(plan.sites || []).map((s) => s.file_path),
  ];
  if (allPaths.some((p) => p.endsWith('.tsx') || p.endsWith('.jsx'))) return true;
  for (const tf of plan.trace_test_files || []) {
    try {
      const src = readFileSync(path.resolve(root, tf), 'utf8');
      if (/\bfrom\s+['"]vitest['"]|\bvi\.mock\s*\(|\bdescribe\s*\(|\bit\s*\(/.test(src)) {
        return true;
      }
    } catch { /* ignore */ }
  }
  return false;
}

function runVitestExec(vitestBin, root, args, envExtra, timeoutMs) {
  return new Promise((resolve) => {
    const started = Date.now();
    const child = spawn(vitestBin, args, {
      cwd: root,
      env: { ...process.env, ...envExtra, CI: '1', NODE_NO_WARNINGS: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try { child.kill('SIGKILL'); } catch { /* ignore */ }
    }, Math.max(1000, timeoutMs));
    child.stdout.on('data', (d) => { stdout += d.toString(); });
    child.stderr.on('data', (d) => { stderr += d.toString(); });
    child.on('error', () => {
      clearTimeout(timer);
      resolve({ code: 1, stdout, stderr, timedOut, elapsedMs: Date.now() - started });
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      resolve({ code: code ?? 1, stdout, stderr, timedOut, elapsedMs: Date.now() - started });
    });
  });
}

function parseVitestJson(stdout) {
  const start = stdout.indexOf('{');
  const end = stdout.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  try {
    return JSON.parse(stdout.slice(start, end + 1));
  } catch {
    return null;
  }
}

function readHitFileIds(hitFile) {
  if (!existsSync(hitFile)) return [];
  try {
    const raw = readFileSync(hitFile, 'utf8');
    const set = new Set();
    for (const line of raw.split('\n')) {
      const n = Number(line.trim());
      if (Number.isInteger(n) && n > 0) set.add(n);
    }
    return [...set].sort((a, b) => a - b);
  } catch {
    return [];
  }
}

function classifyVitestFailure(jsonReport, stderr, timedOut) {
  if (timedOut) return 'TimedOut';
  const msgs = [];
  for (const fr of jsonReport?.testResults || []) {
    if (fr.message) msgs.push(String(fr.message));
    for (const ar of fr.assertionResults || []) {
      for (const fm of ar.failureMessages || []) msgs.push(String(fm));
    }
  }
  const combined = msgs.join('\n') + '\n' + (stderr || '');
  if (/AssertionError|JestAssertionError|expected .* to (?:be|equal|match|contain|throw)|toBe\(|toEqual\(/i.test(combined)) {
    return 'AssertionFailure';
  }
  if (/\bTypeError\b/.test(combined)) return 'GuardedDownstreamException';
  return 'OtherCrash';
}

async function runVitestGate(root, plan, vitestBin) {
  const diagnostics = ['ts_runner=vitest_transform'];
  const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'ta_vitest_'));
  const originals = new Map();
  const sitesByFile = new Map();
  for (const site of plan.sites || []) {
    const abs = path.resolve(root, site.file_path);
    const list = sitesByFile.get(abs) || [];
    list.push(site);
    sitesByFile.set(abs, list);
  }
  try {
    for (const [abs, fileSites] of sitesByFile.entries()) {
      if (!existsSync(abs)) continue;
      const orig = readFileSync(abs, 'utf8');
      originals.set(abs, orig);
      const mutated = vitestPreamble() + applySites(orig, fileSites);
      writeFileSync(abs, mutated, 'utf8');
    }

    const budgetMs = Math.max(1, Number(plan.gate_budget_ms || 60000));
    const overallStart = Date.now();
    const deadline = overallStart + budgetMs;

    const stageA = (plan.stage_a_test_files && plan.stage_a_test_files.length > 0)
      ? [...new Set(plan.stage_a_test_files)]
      : [...new Set(plan.trace_test_files || [])];
    const stageASet = new Set(stageA);
    const stageB = [...new Set((plan.stage_b_test_files || []).filter((f) => !stageASet.has(f)))];

    const traces = [];
    const resultsBySite = new Map();
    let traceMs = 0;
    let probeMs = 0;
    let traceBudgetHit = false;
    let anyBaselineRan = false;
    let anyBaselinePassed = false;

    const traceFileList = async (files) => {
      const t0 = Date.now();
      const added = [];
      for (const relFile of files) {
        const rem = deadline - Date.now();
        if (rem <= 500) {
          traceBudgetHit = true;
          diagnostics.push('gate_budget_exceeded: vitest trace budget exhausted');
          break;
        }
        const hitFile = path.join(tmpDir, `hits_${traces.length}.txt`);
        try { rmSync(hitFile, { force: true }); } catch { /* ignore */ }
        const res = await runVitestExec(
          vitestBin,
          root,
          ['run', '--reporter=json', '--no-file-parallelism', relFile],
          { TA_MUTANT_ID: '0', TA_HIT_FILE: hitFile },
          Math.min(rem, 30000),
        );
        if (res.timedOut) {
          traceBudgetHit = true;
          diagnostics.push(`gate_budget_exceeded: vitest trace timeout on ${relFile}`);
          break;
        }
        const reachedIds = readHitFileIds(hitFile);
        const parsed = parseVitestJson(res.stdout);
        const filePassed = res.code === 0;
        const assertionResults = [];
        for (const fr of parsed?.testResults || []) {
          for (const ar of fr.assertionResults || []) assertionResults.push(ar);
        }
        if (assertionResults.length === 0) {
          const rec = {
            test_id: relFile,
            file_path: relFile,
            was_skipped: false,
            passed: filePassed,
            baseline_ms: res.elapsedMs,
            reached_site_ids: reachedIds,
            prod_frames_hit: filePassed ? Math.max(1, reachedIds.length) : reachedIds.length,
            assertions_executed: filePassed ? 1 : 0,
            traced_error_branches: 0,
            traced_negative_return_branches: 0,
            has_static_sut_ref: hasStaticSutRef(root, relFile),
          };
          traces.push(rec);
          added.push(rec);
          anyBaselineRan = true;
          if (filePassed) anyBaselinePassed = true;
        } else {
          for (const ar of assertionResults) {
            const title = ar.fullName || ar.title || relFile;
            const passed = ar.status === 'passed';
            const skipped = ar.status === 'pending' || ar.status === 'skipped' || ar.status === 'todo';
            const rec = {
              test_id: `${relFile}::${title}`,
              file_path: relFile,
              was_skipped: skipped,
              passed,
              baseline_ms: Math.round(Number(ar.duration || res.elapsedMs)),
              reached_site_ids: reachedIds,
              prod_frames_hit: passed ? Math.max(1, reachedIds.length) : reachedIds.length,
              assertions_executed: passed ? 1 : 0,
              traced_error_branches: 0,
              traced_negative_return_branches: 0,
              has_static_sut_ref: hasStaticSutRef(root, relFile),
            };
            traces.push(rec);
            added.push(rec);
            anyBaselineRan = true;
            if (passed) anyBaselinePassed = true;
          }
        }
      }
      traceMs += Date.now() - t0;
      return added;
    };

    const probeOpenSites = async (newTraces) => {
      const p0 = Date.now();
      for (const site of plan.sites || []) {
        const prev = resultsBySite.get(site.site_id);
        if (prev && typeof prev.verdict === 'object' && prev.verdict.Killed) continue;
        const prevReached = prev ? new Set(prev.reached_tests) : new Set();
        const newlyReachedFiles = [...new Set(
          newTraces
            .filter((t) => t.passed && t.reached_site_ids.includes(site.site_id))
            .map((t) => t.file_path)
            .filter((f) => !prevReached.has(f)),
        )];
        if (newlyReachedFiles.length === 0) continue;
        const reachedTests = prev ? [...prev.reached_tests] : [];
        const probes = prev ? [...prev.probes] : [];
        let probeBudgetHit = false;
        const siteStart = Date.now();
        for (const relFile of newlyReachedFiles) {
          reachedTests.push(relFile);
          const rem = deadline - Date.now();
          if (rem <= 500) {
            probeBudgetHit = true;
            diagnostics.push(`gate_budget_exceeded: vitest site=${site.site_id} file=${relFile}`);
            break;
          }
          const res = await runVitestExec(
            vitestBin,
            root,
            ['run', '--reporter=json', '--no-file-parallelism', relFile],
            { TA_MUTANT_ID: String(site.site_id) },
            Math.min(rem, 30000),
          );
          const parsed = parseVitestJson(res.stdout);
          const raw = (res.code === 0 && !res.timedOut)
            ? 'Passed'
            : classifyVitestFailure(parsed, res.stderr, res.timedOut);
          const outcome = classifyRaw(site.role, raw);
          probes.push({ test_id: relFile, outcome, elapsed_ms: res.elapsedMs });
          if (typeof outcome === 'object' && outcome.AssertKill) break;
        }
        const verdict = (probeBudgetHit && probes.length === 0)
          ? { VerificationInconclusive: { reason: 'GateBudgetExceeded' } }
          : rollupVerdict(site.role, reachedTests.length, probes, plan.cone);
        resultsBySite.set(site.site_id, {
          site,
          verdict,
          reached_tests: reachedTests,
          probes,
          elapsed_ms: (prev?.elapsed_ms || 0) + (Date.now() - siteStart),
        });
      }
      probeMs += Date.now() - p0;
    };

    const aTraces = await traceFileList(stageA);
    if (anyBaselineRan && !anyBaselinePassed) {
      return {
        language: plan.language || 'typescript',
        site_results: (plan.sites || []).map((site) => ({
          site,
          verdict: { VerificationInconclusive: { reason: 'BaselineTestFailed' } },
          reached_tests: [],
          probes: [],
          elapsed_ms: 0,
        })),
        test_traces: traces,
        build_ms: 0,
        trace_ms: traceMs,
        probe_ms: 0,
        diagnostics,
      };
    }
    await probeOpenSites(aTraces);

    const hasOpen = (plan.sites || []).some((s) => {
      const r = resultsBySite.get(s.site_id);
      return !(r && typeof r.verdict === 'object' && r.verdict.Killed);
    });
    if (hasOpen && stageB.length > 0) {
      const bTraces = await traceFileList(stageB);
      await probeOpenSites(bTraces);
    }

    const siteResults = (plan.sites || []).map((site) => {
      const existing = resultsBySite.get(site.site_id);
      if (existing) return existing;
      const verdict = traceBudgetHit
        ? { VerificationInconclusive: { reason: 'GateBudgetExceeded' } }
        : rollupVerdict(site.role, 0, [], plan.cone);
      return { site, verdict, reached_tests: [], probes: [], elapsed_ms: 0 };
    });

    return {
      language: plan.language || 'typescript',
      site_results: siteResults,
      test_traces: traces,
      build_ms: 0,
      trace_ms: traceMs,
      probe_ms: probeMs,
      diagnostics,
    };
  } finally {
    for (const [abs, orig] of originals.entries()) {
      try { writeFileSync(abs, orig, 'utf8'); } catch { /* ignore */ }
    }
    try { rmSync(tmpDir, { recursive: true, force: true }); } catch { /* ignore */ }
  }
}

async function orchestrate(plan, root) {
  const vitestBin = findVitestBin(root);
  if (shouldUseVitest(root, plan, vitestBin)) {
    return runVitestGate(root, plan, vitestBin);
  }

  const diagnostics = [];
  const start = Date.now();
  const budgetMs = Math.max(1, Number(plan.gate_budget_ms || 60000));
  const deadline = start + budgetMs;

  const stageAFiles = (plan.stage_a_test_files && plan.stage_a_test_files.length > 0)
    ? new Set(plan.stage_a_test_files)
    : null;
  const rawTestIds = (plan.delta_test_ids && plan.delta_test_ids.length > 0)
    ? [...new Set(plan.delta_test_ids)]
    : [...new Set(plan.trace_test_files || [])];
  // Prioritize Stage A test targets ahead of Stage B outer-cone targets.
  const testIds = stageAFiles
    ? [
      ...rawTestIds.filter((id) => stageAFiles.has(splitTestId(id)[0])),
      ...rawTestIds.filter((id) => !stageAFiles.has(splitTestId(id)[0])),
    ]
    : rawTestIds;

  const traceStart = Date.now();
  const traces = [];
  let traceBudgetHit = false;
  for (const testId of testIds) {
    const remaining = deadline - Date.now();
    if (remaining <= 0) { traceBudgetHit = true; break; }
    const res = await runProbe(root, plan, testId, 0, Math.min(remaining, 10000));
    const [relFile] = splitTestId(testId);
    traces.push({
      test_id: testId,
      file_path: relFile,
      was_skipped: res.skipped === true,
      passed: res.ok === true,
      baseline_ms: res.elapsed_ms ?? 0,
      reached_site_ids: res.reached_site_ids ?? [],
      prod_frames_hit: res.prod_frames_hit ?? 0,
      assertions_executed: res.assertions_executed ?? 0,
      traced_error_branches: 0,
      traced_negative_return_branches: 0,
      has_static_sut_ref: hasStaticSutRef(root, testId),
    });
  }
  const traceMs = Date.now() - traceStart;
  if (traceBudgetHit) diagnostics.push('gate_budget_exceeded: trace budget exhausted');

  if (traces.some((t) => !t.passed)) {
    const siteResults = (plan.sites || []).map((site) => ({
      site,
      verdict: { VerificationInconclusive: { reason: 'BaselineTestFailed' } },
      reached_tests: [],
      probes: [],
      elapsed_ms: 0,
    }));
    return {
      language: plan.language || 'ts',
      site_results: siteResults,
      test_traces: traces,
      build_ms: 0,
      trace_ms: traceMs,
      probe_ms: 0,
      diagnostics,
    };
  }

  const probeStart = Date.now();
  const probeDeadline = probeStart + budgetMs;
  const siteResults = [];
  for (const site of plan.sites || []) {
    const siteStart = Date.now();
    const reached = traces
      .filter((t) => t.reached_site_ids.includes(site.site_id))
      .map((t) => t.test_id);
    if (reached.length === 0) {
      const verdict = traceBudgetHit
        ? { VerificationInconclusive: { reason: 'GateBudgetExceeded' } }
        : rollupVerdict(site.role, 0, [], plan.cone);
      siteResults.push({
        site,
        verdict,
        reached_tests: [],
        probes: [],
        elapsed_ms: Date.now() - siteStart,
      });
      continue;
    }
    const probes = [];
    let probeBudgetHit = false;
    for (const testId of reached) {
      const remaining = probeDeadline - Date.now();
      if (remaining <= 0) {
        probeBudgetHit = true;
        diagnostics.push(`gate_budget_exceeded: site=${site.site_id} test=${testId}`);
        break;
      }
      const res = await runProbe(root, plan, testId, site.site_id, Math.min(remaining, 10000));
      const outcome = classifyRaw(site.role, mapRawOutcome(res));
      probes.push({ test_id: testId, outcome, elapsed_ms: res.elapsed_ms ?? 0 });
      if (typeof outcome === 'object' && outcome.AssertKill) break;
    }
    const verdict = (probeBudgetHit && probes.length === 0)
      ? { VerificationInconclusive: { reason: 'GateBudgetExceeded' } }
      : rollupVerdict(site.role, reached.length, probes, plan.cone);
    siteResults.push({
      site,
      verdict,
      reached_tests: reached,
      probes,
      elapsed_ms: Date.now() - siteStart,
    });
  }
  return {
    language: plan.language || 'ts',
    site_results: siteResults,
    test_traces: traces,
    build_ms: 0,
    trace_ms: traceMs,
    probe_ms: Date.now() - probeStart,
    diagnostics,
  };
}

async function main() {
  const raw = readFileSync(0, 'utf8');
  if (process.argv.includes('--worker')) {
    await runWorkerJob(JSON.parse(raw));
    return;
  }
  const plan = JSON.parse(raw);
  const output = await orchestrate(plan, process.cwd());
  process.stdout.write(JSON.stringify(output) + '\n');
}

main().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
