// Undervisited Radar — rank the next Roblox breakout.
// Logistic regression, 27 features, L2 = 1, fitted on the 12 public practice
// snapshots (2,325 eligible games, 68 breakouts). One empty-week gate, then
// an expected-score list length. No randomness, no network, no other files.
// Deterministic: ties break by game id. Node 22, no dependencies.
//
// I/O contract (RULES.txt): read $MAKEFUN_INPUT_DIR/<id>.in (fallback
// /input/<id>.in), the input dir holding exactly one .in file; write
// $MAKEFUN_OUTPUT_DIR/<id>.out (fallback /output/<id>.out) as
// {"ranked": [...]} + newline, mode 0644. At most 10 ids, each once, each
// an eligible game (visits < 25,000). An empty list is a valid answer.
import { readFileSync, writeFileSync, readdirSync, chmodSync, mkdirSync } from 'node:fs';
import { join, basename } from 'node:path';
import { pathToFileURL } from 'node:url';

export interface Game {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

export interface Snapshot {
  snapshot_date: string;
  games: Game[];
}

// Fitted constants (spec §3.6, L2 = 1, fitted on the 12 practice snapshots).
const B = -4.813585;
const W = [
  0.157287, 0.15032, 0.345016, 0.372576, -0.13008, -0.023583, -0.105786,
  0.014986, 0.201312, -0.43159, -0.221518, 0.133161, 0.149837, -0.203895,
  0.116143, 0.25453, -0.268973, 0.198913, 0.22185, 0.342665, 0.468006,
  0.062631, 0.22675, -0.062631, 0.863197, 0.453426, 0.09476,
];
const MU = [
  2.046495, 0.017827, 0.052326, 2.459892, 3.572775, 0.384775, 0.076702,
  0.409214, 1.975911, 2.288884, 0.00075, 2.008535, 3.50054, 0.150691,
  11.931613, 2.053134, -0.000239, 0.477419, 0.22316, 0.054972, 0.677333,
  0.420215, 0.640609, 0.579785, 0.13641, 0.001143, 0.024097,
];
const SD = [
  0.671468, 0.081154, 0.029316, 0.620091, 1.581743, 0.335252, 0.1138,
  0.299962, 0.675122, 1.378278, 0.011424, 0.652415, 0.571093, 0.176361,
  4.02776, 0.68228, 0.028957, 1.469411, 0.704017, 0.370092, 0.269529,
  0.362476, 0.217632, 0.362476, 0.204861, 0.019165, 0.0206,
];

const ELIGIBLE_MAX_VISITS = 25000;
const MAX_PICKS = 10;

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function log10(x: number): number {
  return Math.log(x) / Math.LN10;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

// OLS slope of y against x (x = day index). Returns 0 with < 2 points.
function olsSlope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

// R^2 of the OLS line of y against x. 0 when the fit is undefined.
function rSquared(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 3) return 0;
  const my = mean(ys);
  let ssTot = 0;
  for (const y of ys) ssTot += (y - my) * (y - my);
  if (ssTot === 0) return 0;
  const b = olsSlope(xs, ys);
  const a = my - b * mean(xs);
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    const r = ys[i] - (a + b * xs[i]);
    ssRes += r * r;
  }
  return 1 - ssRes / ssTot;
}

// Quadratic coefficient of the OLS quadratic fit of y against x.
// 0 with < 5 points. Solved by Gaussian elimination on the 3x3 normal equations.
function quadCoeff(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 5) return 0;
  // Normal equations for y = a + b x + c x^2: sums of powers of x.
  let s0 = n;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  let s4 = 0;
  let t0 = 0;
  let t1 = 0;
  let t2 = 0;
  for (let i = 0; i < n; i++) {
    const x = xs[i];
    const y = ys[i];
    const x2 = x * x;
    s1 += x;
    s2 += x2;
    s3 += x2 * x;
    s4 += x2 * x2;
    t0 += y;
    t1 += x * y;
    t2 += x2 * y;
  }
  // Matrix [[s0,s1,s2],[s1,s2,s3],[s2,s3,s4]] * [a,b,c] = [t0,t1,t2].
  const m = [
    [s0, s1, s2, t0],
    [s1, s2, s3, t1],
    [s2, s3, s4, t2],
  ];
  for (let col = 0; col < 3; col++) {
    let pivot = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) pivot = r;
    }
    if (Math.abs(m[pivot][col]) < 1e-12) return 0;
    [m[col], m[pivot]] = [m[pivot], m[col]];
    for (let r = col + 1; r < 3; r++) {
      const f = m[r][col] / m[col][col];
      for (let c = col; c < 4; c++) m[r][c] -= f * m[col][c];
    }
  }
  const c = m[2][3] / m[2][2];
  return c;
}

// The 25 game features, in the exact order of spec §3.2.
export function gameFeatures(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const nzIdx: number[] = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) nzIdx.push(i);
  const nz = nzIdx.length;
  const last3 = mean(d.slice(-3));
  const last7 = mean(d.slice(-Math.min(7, n)));
  const last1 = n > 0 ? d[n - 1] : 0;
  const mx = n > 0 ? Math.max(...d) : 0;
  const maxDay = n > 0 ? d.indexOf(mx) : 0;
  const firstNz = nz > 0 ? d[nzIdx[0]] : 0;

  // Nonzero-only log series (x = day index, y = ln(value)).
  // The log-growth slope is 0 with fewer than 3 nonzero days: a trend from
  // 1-2 points is noise, and the fitted constants (spec §3.6) were fitted
  // with that guard — it is what keeps 2-day launch rockets from borrowing
  // a growth signal they have not earned (see f17: "0 bila nz < 3").
  const logNz = nzIdx.map((i) => Math.log(d[i]));
  const slopeNz = nz < 3 ? 0 : olsSlope(nzIdx, logNz);
  const r2Nz = rSquared(nzIdx, logNz);
  // All-days log series (y = ln(d + 1)).
  const xsAll = d.map((_, i) => i);
  const logAll = d.map((v) => Math.log(v + 1));
  const slopeAllDays = olsSlope(xsAll, logAll);
  const r2All = rSquared(xsAll, logAll);
  const curve = quadCoeff(nzIdx, logNz);

  const spikeRaw = mx / (median(d.slice(-Math.min(7, n))) || 1);
  const spike = clamp(spikeRaw, 0, 5);
  const young = nz <= 3 ? 1 : 0;
  const baby = nz <= 1 ? 1 : 0;
  const denom = Math.max(1, n - 1);

  // Growth reach: project the last-3-day level 30 days out, compounding the
  // observed daily log-growth for 20 days (growth clipped to [0, 0.2]).
  const greach = log10(
    1 +
      Math.min(
        5,
        (g.visits + last3 * 30 * Math.exp(20 * clamp(slopeNz, 0, 0.2))) / 100000,
      ),
  );

  return [
    log10(last3 + 1), // 1 level, robust 3-day
    clamp(slopeNz, -0.1, 0.3), // 2 log-growth, nonzero-only
    g.visits > 0 ? clamp(g.favorites / g.visits, 0, 0.15) : 0, // 3 fav ratio
    Math.log(Math.max(1, g.avg_session_min)), // 4 session length
    Math.log(Math.max(1, g.days_since_release)), // 5 age
    r2Nz, // 6 fit quality of the log trend
    clamp(slopeAllDays, -0.1, 0.25), // 7 log-growth, all days
    r2All, // 8 fit quality, all days
    log10(firstNz + 1), // 9 launch-day level
    spike, // 10 spike ratio
    clamp(curve, -0.05, 0.05), // 11 curvature
    log10(last7 + 1), // 12 level, 7-day
    log10(g.visits + 1), // 13 total level
    Math.min(3, (g.visits + last3 * 30) / 100000), // 14 flat reach
    nz, // 15 young: nonzero days
    log10(last1 + 1), // 16 young: last-day level
    young * slopeNz, // 17 young x raw slope (unclipped, may be negative)
    young * spike, // 18 young x spike
    young * log10(last3 + 1), // 19 young x 3-day level
    baby * log10(last1 + 1), // 20 baby x last-day level
    last1 / Math.max(1, mx), // 21 decay: last / peak
    (n - 1 - maxDay) / denom, // 22 decay: days since peak
    last3 / Math.max(1, mx), // 23 decay: 3-day / peak
    maxDay / denom, // 24 decay: peak day
    greach, // 25 growth reach (strongest signal)
  ];
}

// The 2 week features (spec §3.3).
export function weekFeatures(games: Game[]): { medLgAll: number; slopeAll: number } {
  const n = games.length > 0 ? games[0].daily_visits.length : 14;
  // Median log-growth per game (nonzero-only OLS, >= 4 nonzero days).
  const slopes: number[] = [];
  for (const g of games) {
    const nzIdx: number[] = [];
    for (let i = 0; i < g.daily_visits.length; i++) {
      if (g.daily_visits[i] > 0) nzIdx.push(i);
    }
    if (nzIdx.length >= 4) {
      slopes.push(olsSlope(nzIdx, nzIdx.map((i) => Math.log(g.daily_visits[i]))));
    }
  }
  const medLgAll = median(slopes);
  // Robust platform slope: median of the last 3 daily totals minus median of
  // the first 3, per day over (n - 3), as a fraction of the mean daily total.
  const totals: number[] = new Array(n).fill(0);
  for (const g of games) {
    for (let i = 0; i < n; i++) totals[i] += g.daily_visits[i] ?? 0;
  }
  const meanTotal = mean(totals);
  const slopeAll =
    meanTotal === 0
      ? 0
      : (median(totals.slice(-3)) - median(totals.slice(0, 3))) / (n - 3) / meanTotal;
  return { medLgAll, slopeAll };
}

function breakoutProbability(f25: number[], medLgAll: number, slopeAll: number): number {
  const f = [...f25, medLgAll, slopeAll];
  let z = B;
  for (let i = 0; i < 27; i++) z += W[i] * ((f[i] - MU[i]) / SD[i]);
  return 1 / (1 + Math.exp(-z));
}

// Rank one snapshot: the ranked list of game ids, at most 10.
export function rankSnapshot(snap: Snapshot): string[] {
  const { medLgAll, slopeAll } = weekFeatures(snap.games);
  // Empty-week gate (spec §3.4): an empty list is the only way to score 1
  // on a week where nothing broke out.
  if (medLgAll < -0.015 && slopeAll < 0.01) return [];

  const eligible = snap.games.filter((g) => g.visits < ELIGIBLE_MAX_VISITS);
  const scored = eligible.map((g) => ({
    id: g.id,
    p: breakoutProbability(gameFeatures(g), medLgAll, slopeAll),
  }));
  const tHat = scored.reduce((a, s) => a + s.p, 0);
  if (tHat < 0.5) return [];

  scored.sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const denomBase = Math.min(MAX_PICKS, Math.max(1, Math.round(tHat)));
  const w = (i: number) => 1 / Math.log2(i + 1); // i is 1-based rank
  let bestL = 0;
  let bestE = 0;
  let num = 0;
  const maxL = Math.min(MAX_PICKS, scored.length);
  for (let L = 1; L <= maxL; L++) {
    num += scored[L - 1].p * w(L);
    const den = Math.max(L, denomBase);
    const e = num / den;
    if (e > bestE) {
      bestE = e;
      bestL = L;
    }
  }
  return scored.slice(0, bestL).map((s) => s.id);
}

export function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const files = readdirSync(inDir)
    .filter((f) => f.endsWith('.in'))
    .sort();
  if (files.length === 0) throw new Error(`no .in file in ${inDir}`);
  const inFile = files[0];
  const id = basename(inFile, '.in');
  const snap: Snapshot = JSON.parse(readFileSync(join(inDir, inFile), 'utf8'));
  const ranked = rankSnapshot(snap);
  mkdirSync(outDir, { recursive: true });
  const outPath = join(outDir, id + '.out');
  writeFileSync(outPath, JSON.stringify({ ranked }) + '\n', 'utf8');
  chmodSync(outPath, 0o644);
}

// Run main() only when executed directly (not when imported by tests).
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
