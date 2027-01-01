#!/usr/bin/env node
// Milestone 4.3: TypeScript/JavaScript warm gate host with disposable Node workers.
import { registerHooks, stripTypeScriptTypes } from 'node:module';
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const SELF = fileURLToPath(import.meta.url);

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

function preamble() {
  return [
    'const __taS = globalThis.__TA_STATE__;',
    'function __taReach(id) { __taS.prod++; if (__taS.active === 0) __taS.hits.add(id); return __taS.active === id; }',
    'function __taProdHit() { __taS.prod++; }',
    'function __taAssertHit() { __taS.asserts++; }',
    '',
  ].join('\n');
}

function applySites(source, sites) {
  let out = source;
  for (const site of sites) {
    const replacement = `(__taReach(${site.site_id}) ? (${site.after}) : (${site.before}))`;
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
  const sitesByFile = new Map();
  for (const site of plan.sites ?? []) {
    const abs = path.resolve(root, site.file_path);
    const list = sitesByFile.get(abs) ?? [];
    list.push(site);
    sitesByFile.set(abs, list);
  }

  registerHooks({
    load(url, context, nextLoad) {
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
      if (sites.length === 0 && !isTest) return nextLoad(url, context);
      let source = readFileSync(filePath, 'utf8');
      if (['.ts', '.tsx', '.mts', '.cts'].includes(ext)) {
        try {
          source = stripTypeScriptTypes(source);
        } catch {
          // Leave source as-is; Node will surface the syntax error.
        }
      }
      if (sites.length > 0) source = applySites(source, sites);
      if (isTest) source = instrumentAssertions(source);
      const format = ext === '.cjs' ? 'commonjs' : moduleFormat(filePath, source);
      return { format, source: preamble() + source, shortCircuit: true };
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

async function orchestrate(plan, root) {
  const diagnostics = [];
  const start = Date.now();
  const budgetMs = Math.max(1, Number(plan.gate_budget_ms || 60000));
  const deadline = start + budgetMs;
  const testIds = (plan.delta_test_ids && plan.delta_test_ids.length > 0)
    ? [...new Set(plan.delta_test_ids)]
    : [...new Set(plan.trace_test_files || [])];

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
      siteResults.push({
        site,
        verdict: rollupVerdict(site.role, 0, [], plan.cone),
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
