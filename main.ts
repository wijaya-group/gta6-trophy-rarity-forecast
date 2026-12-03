// gta6-trophy-rarity-forecast-01 entry (Node 22, standard library only): a counts-based
// forecaster. It forecasts, for every trophy, its earn rate on Exophase at the case's
// target, as five quantiles (5/25/50/75/95%) in percent, scored by pinball loss on the
// logit scale. It reads every <id>.in in the input directory and writes <id>.out to the
// output directory: {"trophies":[{"id":1,"q":[q05,q25,q50,q75,q95]}, ...]}.
//
// The model, in brief (see README.md for the full reasoning):
//   - Work in COUNTS, not rates. A rate is earned-count / players-tracked, and the two
//     move for different reasons: earned counts only grow as players progress, while
//     the tracked-player denominator grows as Exophase finds more players. A rate can
//     therefore FALL while more players earn the trophy. Extrapolating the rate itself
//     misses that; modelling the two counts separately does not.
//   - Per trophy, fit log(earned) linearly in time over the recent reads (recency
//     weights, shrinkage of each slope to the global mean), and fit log(players
//     tracked) the same way. The rate's median then moves in logit space by its
//     EXCESS slope (earned growth minus denominator growth) over a damped horizon:
//     the logit form is what keeps a fast-rising rate from blowing past 100% — it
//     approaches 1 asymptotically, as an adoption curve should — and a rate falls
//     exactly when the denominator outgrows the earns.
//   - Enforce the story chain (Gone Fishing >= Chapter 1 >= ... >= final mission,
//     platinum <= every trophy) on the forecast counts.
//   - Exophase refreshes in jumps: reads can sit identical for hours while the true
//     counts move underneath. When the last read has been unchanged for >= 2 hours the
//     page is stale: add the hidden launch-surge growth (the surge integrated over
//     the window from the plateau's start to the target, decaying with time since
//     release) and widen the spread for the refresh risk. This is what the flat
//     practice histories need: their answers are the first refreshed read, with
//     several times more players tracked.
//   - Spread (logit SD) combines a random-walk floor, the fits' residual noise and,
//     when stale, half the hidden jump. It widens with the horizon, as it should.
// Everything is deterministic and offline: no network, no randomness, no clock.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** The quantile levels the contest scores, in the order each row lists them. */
const LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95];
/** The standard normal's quantile at each level. */
const Z = [-1.645, -0.674, 0, 0.674, 1.645];

const DAY_MS = 86_400_000;

interface Trophy {
  id: number;
  name: string;
  description: string;
  tier: string;
  points: number;
  secret: boolean;
}
interface Read {
  slot: string;
  at: string;
  players_tracked: number;
  trophies_earned: number;
  rates: Array<number | null>;
}
interface Case {
  schema: string;
  id: string;
  at: string;
  horizon_minutes: number;
  target: string;
  levels: number[];
  game?: { name?: string; platform?: string; release_date?: string; source?: string };
  trophies: Trophy[];
  history: Read[];
  notes?: unknown;
}

const clamp = (x: number): number => Math.min(99.99, Math.max(0.01, x));
const logit = (pct: number): number => Math.log(clamp(pct) / (100 - clamp(pct)));
const invLogit = (l: number): number => 100 / (1 + Math.exp(-l));
/** x rounded to 4 decimals. */
const round4 = (x: number): number => Math.round(x * 10_000) / 10_000;
const clamp01 = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x));

/** One distinct read: consecutive identical reads collapsed into a plateau. */
interface Point {
  /** End of the plateau (the last read carrying these values), ms since epoch. */
  tEnd: number;
  /** Start of the plateau (the first read carrying these values), ms since epoch. */
  tStart: number;
  n: number;
  rates: Array<number | null>;
}

function distinctReads(history: Read[]): Point[] {
  const pts: Point[] = [];
  for (const r of history) {
    const t = Date.parse(r.at);
    if (!Number.isFinite(t)) continue;
    const n = typeof r.players_tracked === 'number' ? r.players_tracked : NaN;
    const last = pts[pts.length - 1];
    if (
      last !== undefined &&
      last.n === n &&
      last.rates.length === r.rates.length &&
      last.rates.every((v, i) => v === r.rates[i])
    ) {
      last.tEnd = t; // same values: extend the plateau
    } else {
      pts.push({ tEnd: t, tStart: t, n, rates: r.rates.slice() });
    }
  }
  return pts;
}

interface Fit {
  /** Intercept: fitted log value at x = 0 (the first point's time). */
  a: number;
  /** Slope: log units per day. */
  b: number;
  /** Weighted residual SD in log units (0 when the fit is exact). */
  resid: number;
  /** Number of points the fit used. */
  n: number;
}

/**
 * Weighted least squares of y on x (x in days). Weights decay with a half-life
 * of 18 hours from the last point, so the recent regime dominates. Returns a flat
 * line at the weighted mean when x has no spread.
 */
function wls(xs: number[], ys: number[], ws: number[]): Fit {
  const n = xs.length;
  if (n === 0) return { a: 0, b: 0, resid: 0, n: 0 };
  let sw = 0;
  for (const w of ws) sw += w;
  if (sw <= 0) return { a: ys[0] ?? 0, b: 0, resid: 0, n };
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += (ws[i] as number) * (xs[i] as number);
    my += (ws[i] as number) * (ys[i] as number);
  }
  mx /= sw;
  my /= sw;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = (xs[i] as number) - mx;
    sxx += (ws[i] as number) * dx * dx;
    sxy += (ws[i] as number) * dx * ((ys[i] as number) - my);
  }
  const b = sxx > 1e-12 ? sxy / sxx : 0;
  const a = my - b * mx;
  let se = 0;
  for (let i = 0; i < n; i++) {
    const r = (ys[i] as number) - (a + b * (xs[i] as number));
    se += (ws[i] as number) * r * r;
  }
  const resid = Math.sqrt(se / sw);
  return { a, b, resid, n };
}

/** Indices of the story chain, in play order, found from the case's own text. */
function storyChain(trophies: Trophy[]): number[] {
  const idx = (re: RegExp): number => trophies.findIndex((t) => re.test(t.description));
  const chain: number[] = [];
  const push = (i: number): void => {
    if (i >= 0 && !chain.includes(i)) chain.push(i);
  };
  push(idx(/^complete gone fishing\.?$/i));
  for (let ch = 1; ch <= 9; ch++) push(idx(new RegExp(`^complete chapter ${ch}\\.?$`, 'i')));
  push(idx(/^complete the final mission\.?$/i));
  return chain;
}

/** Forecast one case. */
function forecastCase(c: Case): { trophies: Array<{ id: number; q: number[] }> } {
  if (c.levels.length !== LEVELS.length || c.levels.some((t, j) => t !== LEVELS[j])) {
    throw new Error(`${c.id} asks for levels ${JSON.stringify(c.levels)}, not ${JSON.stringify(LEVELS)}`);
  }
  const horizonDays = c.horizon_minutes / 1440;
  const pts = distinctReads(c.history);
  if (pts.length === 0) throw new Error(`${c.id} has no history`);
  const last = pts[pts.length - 1] as Point;
  const tLast = last.tEnd;
  const t0 = pts[0]?.tStart ?? tLast;

  // --- Fit window: the last 36 hours of distinct reads when that leaves >= 3
  // points, else all of them. The launch regime is not the recent regime.
  const winStart = tLast - 36 * 3600 * 1000;
  let fitPts = pts.filter((p) => p.tEnd >= winStart);
  if (fitPts.length < 3) fitPts = pts;
  const xs = fitPts.map((p) => (p.tEnd - t0) / DAY_MS);
  const halfLifeDays = 0.75;
  const ws = fitPts.map((p) => Math.pow(0.5, (tLast - p.tEnd) / (halfLifeDays * DAY_MS)));

  // --- Denominator: log(players tracked) fit.
  const nFit = wls(
    xs,
    fitPts.map((p) => Math.log(Math.max(1, p.n))),
    ws,
  );
  // Earned counts are derived: E = rate * N / 100 (the case gives only the total).
  const earned = (p: Point, i: number): number | null => {
    const r = p.rates[i];
    return r === null || r === undefined ? null : (r / 100) * p.n;
  };

  // --- Per-trophy log(earned + 0.5) fits, then shrink each slope to the global
  // mean slope (empirical-Bayes, 3 pseudo-points). A trophy with no movement
  // borrows the average pace; a trophy with a clear curve keeps its own.
  const fits: Fit[] = [];
  let gSum = 0;
  let gW = 0;
  for (let i = 0; i < c.trophies.length; i++) {
    const px: number[] = [];
    const py: number[] = [];
    const pw: number[] = [];
    for (let k = 0; k < fitPts.length; k++) {
      const e = earned(fitPts[k] as Point, i);
      if (e === null) continue;
      px.push(xs[k] as number);
      py.push(Math.log(e + 0.5));
      pw.push(ws[k] as number);
    }
    const f = wls(px, py, pw);
    fits.push(f);
    const w = Math.min(f.n, 6);
    gSum += w * f.b;
    gW += w;
  }
  const gMean = gW > 0 ? gSum / gW : 0;
  const K_SHRINK = 3;
  const slopes = fits.map((f) => {
    const w = Math.min(f.n, 6);
    return (w * f.b + K_SHRINK * gMean) / (w + K_SHRINK);
  });
  const residMed = (() => {
    const rs = fits.map((f) => f.resid).sort((a, b) => a - b);
    return rs.length > 0 ? (rs[Math.floor(rs.length / 2)] as number) : 0;
  })();

  // --- Staleness: the last plateau's span. A page unchanged for hours at launch
  // is not a quiet game, it is a page Exophase has not refreshed yet; the next
  // read jumps. The hidden growth is the launch surge integrated over the window
  // from the plateau's start to the target: the surge runs ~9 log units a day at
  // release and decays with a 1-day time constant, so the same window means a
  // several-fold jump on launch night and a modest one days later.
  const staleDays = (tLast - last.tStart) / DAY_MS;
  const isStale = staleDays >= 2 / 24;
  let hidden = 0; // hidden log growth of the denominator over the stale window
  if (isStale) {
    const tTarget = Date.parse(c.target);
    const rel = c.game?.release_date;
    const tRel0 = typeof rel === 'string' ? Date.parse(rel.length <= 10 ? `${rel}T00:00:00Z` : rel) : NaN;
    if (Number.isFinite(tRel0) && Number.isFinite(tTarget)) {
      const wStart = Math.max(last.tStart, tRel0);
      const wEnd = Math.max(tTarget, wStart);
      hidden = 9 * 1.0 * (Math.exp(-(wStart - tRel0) / DAY_MS) - Math.exp(-(wEnd - tRel0) / DAY_MS));
    } else {
      hidden = Math.min(1.0, 0.5 * (staleDays + horizonDays));
    }
    hidden = Math.max(0, hidden);
  }

  // --- Median, in logit space. A rate's logit moves by its EXCESS slope (earned
  // growth minus denominator growth) over a damped horizon: the logit form is
  // what keeps a fast-rising rate from blowing past 100% — it approaches 1
  // asymptotically instead, as an adoption curve should. The excess slope is the
  // fitted earned slope (shrunk to the global mean) minus the fitted denominator
  // slope, so a rate falls exactly when the denominator outgrows the earns.
  // When the page is stale, the rate also takes the refresh term: the denominator
  // jumps by the hidden growth while a trophy's earns move only by a fraction
  // phi of it (a trophy everyone has grows with the denominator; a rare one
  // barely moves), so the rate's logit falls by (1 - phi) * hidden.
  const TAU_LOGIT = 1.25; // days: the excess slope itself decays over the horizon
  const hLogit = TAU_LOGIT * (1 - Math.exp(-horizonDays / TAU_LOGIT));
  const nLast = Math.max(1, last.n);
  const eLast: number[] = c.trophies.map((_, i) => {
    const e = earned(last, i);
    return e === null ? 0 : e;
  });
  const medians: number[] = c.trophies.map((_, i) => {
    const pLast = clamp((eLast[i] as number) / nLast * 100);
    let l = logit(pLast) + ((slopes[i] as number) - nFit.b) * hLogit;
    if (isStale) {
      const phi = Math.sqrt(clamp01((eLast[i] as number) / nLast, 0, 1));
      l -= (1 - phi) * hidden;
    }
    return clamp(invLogit(l));
  });

  // --- Story-chain constraints, applied to the forecast counts implied by the
  // medians and the forecast denominator (earned counts never fall along the
  // chain, and platinum needs every other trophy; no trophy can be earned by
  // more players than are tracked).
  const TAU_DAMP = 2.5; // days, for the denominator's own extrapolation
  const hEff = TAU_DAMP * (1 - Math.exp(-horizonDays / TAU_DAMP));
  const nPred = isStale
    ? nLast * Math.exp(hidden)
    : Math.max(nLast, nLast * Math.exp(nFit.b * hEff));
  const ePred: number[] = medians.map((m) => (m / 100) * nPred);
  const chain = storyChain(c.trophies);
  for (let k = 1; k < chain.length; k++) {
    const prev = chain[k - 1] as number;
    const cur = chain[k] as number;
    if ((ePred[cur] as number) > (ePred[prev] as number)) ePred[cur] = ePred[prev] as number;
  }
  const platIdx = c.trophies.findIndex((t) => t.tier === 'platinum');
  if (platIdx >= 0) {
    let minOther = Infinity;
    for (let i = 0; i < ePred.length; i++) {
      if (i !== platIdx) minOther = Math.min(minOther, ePred[i] as number);
    }
    if (Number.isFinite(minOther)) ePred[platIdx] = Math.min(ePred[platIdx] as number, minOther);
  }
  for (let i = 0; i < ePred.length; i++) {
    ePred[i] = Math.min(ePred[i] as number, 0.999 * nPred);
    medians[i] = clamp(100 * ((ePred[i] as number) / nPred));
  }

  // --- Spread (logit SD): random-walk floor + fit noise + stale refresh risk.
  const sBase = 0.3 * Math.sqrt(horizonDays);
  const sStale = isStale ? Math.min(1.5, 0.45 * hidden) : 0;
  const rows = c.trophies.map((t, i) => {
    const median = medians[i] as number;
    const resid = Math.max(0.1, Math.min(0.8, fits[i]?.resid ?? residMed));
    const sTrend = resid * Math.sqrt(Math.max(hLogit, 0.25));
    const spread = clamp01(Math.sqrt(sBase * sBase + sTrend * sTrend + sStale * sStale), 0.15, 2.5);
    const l = logit(median);
    const q = Z.map((z) => round4(invLogit(l + z * spread)));
    // Rounding can only keep the order (spread >= 0); enforce it anyway.
    for (let k = 1; k < q.length; k++) {
      if ((q[k] as number) < (q[k - 1] as number)) q[k] = q[k - 1] as number;
    }
    return { id: t.id, q };
  });
  return { trophies: rows };
}

mkdirSync(OUTPUT_DIR, { recursive: true });
// Every case file, in name order, so two runs write the same bytes.
const inputs = readdirSync(INPUT_DIR).filter((f) => f.endsWith('.in')).sort();
for (const file of inputs) {
  const c = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8')) as Case;
  const out = forecastCase(c);
  const bytes = `${JSON.stringify({ trophies: out.trophies })}\n`;
  if (Buffer.byteLength(bytes, 'utf8') > 65_536) throw new Error(`${file}: output over 65,536 bytes`);
  writeFileSync(join(OUTPUT_DIR, `${file.slice(0, -'.in'.length)}.out`), bytes);
}
