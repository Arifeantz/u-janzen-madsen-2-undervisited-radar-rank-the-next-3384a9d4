// Undervisited Radar: Rank the Next Roblox Breakout
//
// A breakout forecaster. Each game gets 18 signals from its 14-day history
// (trend slope, smoothness of the log-fit, how often daily visits rise,
// week-over-week growth, recent level, favorites share, session length,
// how much growth it still needs, and how many days of history it has).
// Two small models fitted offline on the 12 public practice snapshots
// (logistic regression on breakout, ridge regression on log 30-day gain)
// are combined by rank-sum, so neither model can dominate on its own.
//
// The week itself is classified first from platform-wide drift (median
// week-over-week growth of large established games, median slope of
// eligible games): a week with no signal at all gets an empty list, a
// quiet week gets 4 picks, a normal week 7, a viral week 10. Listing
// extra games only dilutes the DCG score, so the list length adapts.
//
// Deterministic: fixed weights, no randomness, ties broken by id.
// Fast: one pass over ~340 games, far under the 2 s cap.
//
// I/O: reads the single *.in snapshot from $MAKEFUN_INPUT_DIR (/input)
// and writes {"ranked":[...]} to $MAKEFUN_OUTPUT_DIR/<id>.out.
// argv[2]/argv[3] may name the input/output files instead (local tests).

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// --- fitted weights (offline, 12 practice snapshots) ---------------------
// Feature order: slope, resid, ups, grow, logw2, loglast3, loglast1, spike,
// fav, sess, logv, logdays, logneed, nnz, accel, mad, loglast1w2, loglvlfit
const LOG_W = [0.525315, -0.472782, 0.424478, 0.139687, 0.113998, 0.151871, 0.215796, 0.108054, 0.288331, 0.203786, 0.094036, -0.064608, -0.098307, 0.072211, -0.160923, -0.091178, 0.274725, 0.365943];
const LOG_B = -4.322473;
const RID_W = [0.292266, -0.522229, 0.172021, 0.009454, 0.067777, 0.127179, 0.167319, 0.124238, 0.058706, 0.059812, -0.065789, -0.025261, -0.129031, 0.135951, -0.166103, 0.121695, 0.216875, 1.041619];
const RID_B = 8.008203;
const MU = [0.012748, 0.238756, 0.46579, 0.261048, 4.624823, 4.712229, 4.727516, 0.205903, 0.052467, 13.89871, 8.059432, 3.572775, 3.452491, 11.931613, 0.103953, 0.240791, 0.103397, 4.692058];
const SD = [0.093089, 0.20304, 0.145945, 0.708051, 1.50224, 1.546112, 1.571009, 0.183199, 0.029847, 7.748136, 1.316321, 1.581743, 1.584297, 4.02776, 0.674939, 0.115033, 0.602565, 1.577005];

const log = Math.log;
const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

function features(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  // log-linear fit over the days with visits (oldest first)
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) { xs.push(i); ys.push(log(d[i])); }
  let slope = 0;
  let resid = 0;
  let intercept = ys.length ? ys[0] : 0;
  if (xs.length >= 3) {
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let den = 0, num = 0;
    for (let i = 0; i < xs.length; i++) { den += (xs[i] - mx) ** 2; num += (xs[i] - mx) * (ys[i] - my); }
    slope = den > 0 ? num / den : 0;
    intercept = my - slope * mx;
    let se = 0;
    for (let i = 0; i < xs.length; i++) se += (ys[i] - (slope * xs[i] + intercept)) ** 2;
    resid = Math.sqrt(se / xs.length);
  } else if (xs.length === 2) {
    slope = (ys[1] - ys[0]) / (xs[1] - xs[0]);
    intercept = ys[0] - slope * xs[0];
  }
  const lvlFit = xs.length >= 2 ? Math.exp(slope * (n - 1) + intercept) : d[n - 1];
  // consistency over the span since first nonzero day
  const first = xs.length ? xs[0] : n - 1;
  const span = d.slice(first);
  let ups = 0;
  const diffs: number[] = [];
  for (let i = 1; i < span.length; i++) {
    if (span[i] > span[i - 1]) ups++;
    if (span[i] > 0 && span[i - 1] > 0) diffs.push(Math.abs(log(span[i]) - log(span[i - 1])));
  }
  ups = span.length > 1 ? ups / (span.length - 1) : 0;
  const mad = diffs.length ? diffs.reduce((a, b) => a + b, 0) / diffs.length : 0;
  const last7 = d.slice(-7).reduce((a, b) => a + b, 0);
  const prev7 = n >= 14 ? d.slice(-14, -7).reduce((a, b) => a + b, 0) : 0;
  const w2 = last7 / 7;
  const w1 = prev7 / 7;
  const grow = w1 > 0 ? log(Math.max(w2, 1) / Math.max(w1, 1)) : 0;
  const last3 = d.slice(-3).reduce((a, b) => a + b, 0) / Math.min(3, n);
  const last1 = d[n - 1];
  const prev4 = n >= 7 ? d.slice(-7, -3).reduce((a, b) => a + b, 0) / 4 : 0;
  const accel = prev4 > 0 ? log(Math.max(last3, 1) / Math.max(prev4, 1)) : 0;
  const total = d.reduce((a, b) => a + b, 0);
  const spike = total > 0 ? Math.max(...d) / total : 0;
  const need = (100000 - g.visits) / 30;
  const nnz = xs.length;
  // Games with under 4 days of history look artificially perfect (a 2-day
  // rise has zero residual and 100% up-days); neutralise those three
  // signals for them instead of trusting the tiny sample.
  if (nnz < 4) { resid = 0.25; ups = 0.5; slope = Math.min(slope, 0.1); }
  return [
    slope, resid, ups, grow,
    log(w2 + 1), log(last3 + 1), log(last1 + 1),
    spike, g.favorites / Math.max(g.visits, 1), g.avg_session_min,
    log(Math.max(g.visits, 1)), log(Math.max(g.days_since_release, 1)),
    log(need / Math.max(w2, 1)), nnz, accel, mad,
    log(Math.max(last1, 1) / Math.max(w2, 1)), log(Math.max(lvlFit, 1)),
  ];
}

function dot(w: number[], z: number[]): number {
  let s = 0;
  for (let i = 0; i < w.length; i++) s += w[i] * z[i];
  return s;
}

function scoreGame(g: Game): { p: number; r: number } {
  const f = features(g);
  const z = f.map((v, i) => (v - MU[i]) / SD[i]);
  const p = 1 / (1 + Math.exp(-(dot(LOG_W, z) + LOG_B)));
  const r = dot(RID_W, z) + RID_B;
  return { p, r };
}

// Plain OLS slope of log(max(v,1)) over the whole window, for week stats.
function plainSlope(d: number[]): number {
  const n = d.length;
  const ys = d.map((v) => log(Math.max(v, 1)));
  const mx = (n - 1) / 2;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let den = 0, num = 0;
  for (let i = 0; i < n; i++) { den += (i - mx) ** 2; num += (i - mx) * (ys[i] - my); }
  return den > 0 ? num / den : 0;
}

function median(sorted: number[]): number {
  if (!sorted.length) return 0;
  const m = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2;
}

function weekKind(games: Game[]): "none" | "quiet" | "normal" | "viral" {
  const n = games[0]?.daily_visits.length ?? 14;
  const tot: number[] = new Array(n).fill(0);
  for (const g of games) for (let t = 0; t < n; t++) tot[t] += g.daily_visits[t] ?? 0;
  const drift = (tot[n - 1] - tot[0]) / Math.max(tot[0], 1);
  const grows: number[] = [];
  for (const g of games) {
    if (g.visits < 25000 || g.days_since_release < 60) continue;
    const a = g.daily_visits.slice(-7).reduce((x, y) => x + y, 0);
    const b = g.daily_visits.length >= 14 ? g.daily_visits.slice(-14, -7).reduce((x, y) => x + y, 0) : 0;
    if (b > 0) grows.push(a / b);
  }
  grows.sort((a, b) => a - b);
  const bigMed = grows.length ? median(grows) : 1;
  const slopes = games
    .filter((g) => g.visits < 25000 && g.days_since_release >= 14)
    .map((g) => plainSlope(g.daily_visits))
    .sort((a, b) => a - b);
  const medSlope = median(slopes);
  const frac10 = slopes.length ? slopes.filter((s) => s > 0.1).length / slopes.length : 0;
  // A no-breakout week is slower and weaker still: big games drift down
  // and almost no eligible game is rising. On the 12 practice weeks this
  // gate separates all 3 no-breakout weeks from all 9 breakout weeks.
  if (bigMed < 0.9 && medSlope < -0.012) return "none";
  if (bigMed >= 1.1 || drift >= 0.7 || frac10 >= 0.28) return "viral";
  if (bigMed <= 1.0 && drift < 0.3 && frac10 < 0.15) return "quiet";
  return "normal";
}

function rank(games: Game[]): string[] {
  const elig = games.filter((g) => g.visits < 25000);
  if (!elig.length) return [];
  const kind = weekKind(games);
  const k = kind === "none" ? 0 : kind === "quiet" ? 4 : kind === "normal" ? 7 : 10;
  if (k === 0) return [];
  const scored = elig.map((g) => ({ id: g.id, ...scoreGame(g) }));
  const byP = [...scored].sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  const byR = [...scored].sort((a, b) => b.r - a.r || (a.id < b.id ? -1 : 1));
  const rankP = new Map(byP.map((s, i) => [s.id, i]));
  const rankR = new Map(byR.map((s, i) => [s.id, i]));
  scored.sort((a, b) =>
    (rankP.get(a.id)! + rankR.get(a.id)!) - (rankP.get(b.id)! + rankR.get(b.id)!) ||
    b.p - a.p || (a.id < b.id ? -1 : 1));
  return scored.slice(0, k).map((s) => s.id);
}

function main(): void {
  let inPath = process.argv[2] ?? "";
  let outPath = process.argv[3] ?? "";
  let caseId = "";
  if (!inPath) {
    const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
    const files = existsSync(inDir) ? readdirSync(inDir).filter((f) => f.endsWith(".in")).sort() : [];
    if (files.length) { inPath = join(inDir, files[0]); caseId = basename(files[0]).replace(/\.in$/, ""); }
  }
  if (!caseId && inPath) caseId = basename(inPath).replace(/\.in$/, "");
  let ranked: string[] = [];
  try {
    const raw = inPath ? readFileSync(inPath, "utf8") : readFileSync(0, "utf8");
    const text = raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw;
    const snap = JSON.parse(text) as { games: Game[] };
    const games = (Array.isArray(snap.games) ? snap.games : []).map((g) => ({
      id: String(g.id ?? ""),
      visits: Number(g.visits ?? 0) || 0,
      favorites: Number(g.favorites ?? 0) || 0,
      avg_session_min: Number(g.avg_session_min ?? 0) || 0,
      days_since_release: Number(g.days_since_release ?? 1) || 1,
      daily_visits: (Array.isArray(g.daily_visits) ? g.daily_visits : []).map((v) => Number(v) || 0),
    })).filter((g) => g.id && g.daily_visits.length > 0);
    ranked = rank(games);
  } catch {
    ranked = []; // never crash without an answer file
  }
  const out = JSON.stringify({ ranked }) + "\n";
  if (!outPath) {
    const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
    mkdirSync(outDir, { recursive: true });
    outPath = join(outDir, `${caseId || "out"}.out`);
  }
  writeFileSync(outPath, out);
}

main();
