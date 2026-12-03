// Nonogram solver: generalised arc consistency on every row and column (a line DP that counts
// placements, so each cell is forced when no placement fills it or every placement does), then a
// depth-first search that branches on the cell a line's placements most nearly decide.
//
// Work is metered in DP cells, not seconds, so two runs answer byte for byte the same on any
// machine. Each puzzle gets a share of one pool; puzzles are taken smallest first.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2;
// One pool for the whole set, in DP cells (a 60-cell line with 18 blocks costs ~1100).
const POOL = 400_000_000;
const MIN_SHARE = 2_000_000;

function parse(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

function cluesOf(cells) {
  const out = [];
  let run = 0;
  for (const v of cells) {
    if (v === F) run++;
    else if (run) { out.push(run); run = 0; }
  }
  if (run) out.push(run);
  return out;
}

function same(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function solver(p) {
  const { w, h } = p;
  const maxN = Math.max(w, h);
  const maxK = Math.max(1, ...p.rows.map((c) => c.length), ...p.cols.map((c) => c.length));
  const stride = maxK + 2;
  const space = (maxN + 1) * stride;
  const fwd = new Float64Array(space), bwd = new Float64Array(space);
  const fill = new Float64Array(maxN);
  const lineBuf = new Uint8Array(maxN);
  const eAt = new Int32Array(maxN + 1);
  const queue = [];
  const queued = new Uint8Array(w + h);
  // Per-line best branch: the unknown cell its placements most nearly agree on.
  const lineScore = new Float64Array(w + h), lineAt = new Int32Array(w + h), lineVal = new Uint8Array(w + h);
  let head = 0, total = 0, ops = 0;

  // Force what one line's clue allows. Returns -1 contradiction, 1 changed, 0 stable.
  function line(c, a) {
    const n = a.length, k = c.length, used = (n + 1) * stride;
    ops += (n + 1) * (k + 1) + n;
    fwd.fill(0, 0, used), bwd.fill(0, 0, used), fill.fill(0, 0, n);
    eAt[0] = 0;
    for (let t = 0; t < n; t++) eAt[t + 1] = eAt[t] + (a[t] === E ? 1 : 0);
    bwd[n * stride + k] = 1;
    for (let i = n; i >= 0; i--) {
      for (let j = k; j >= 0; j--) {
        if (i === n && j === k) continue;
        const at = i * stride + j;
        let v = 0;
        if (i < n && a[i] !== F) v += bwd[(i + 1) * stride + j];
        if (j < k && i + c[j] <= n) {
          const end = i + c[j];
          if (eAt[end] === eAt[i] && (end === n || a[end] !== F)) {
            const next = end === n ? n : end + 1;
            v += bwd[next * stride + j + 1];
          }
        }
        bwd[at] = v;
      }
    }
    total = bwd[0];
    if (!total) return -1;
    fwd[0] = 1;
    for (let i = 0; i <= n; i++) {
      for (let j = 0; j <= k; j++) {
        const ways = fwd[i * stride + j];
        if (!ways) continue;
        if (i < n && a[i] !== F) fwd[(i + 1) * stride + j] += ways;
        if (j < k && i + c[j] <= n) {
          const end = i + c[j];
          if (eAt[end] === eAt[i] && (end === n || a[end] !== F)) {
            const next = end === n ? n : end + 1;
            const rest = bwd[next * stride + j + 1];
            if (rest) {
              const add = ways * rest;
              for (let t = i; t < end; t++) fill[t] += add;
              fwd[next * stride + j + 1] += ways;
            }
          }
        }
      }
    }
    let changed = 0;
    for (let i = 0; i < n; i++) {
      if (a[i] === F && fill[i] === 0) return -1;
      if (a[i] === E && fill[i] === total) return -1;
      if (a[i] === U) {
        if (fill[i] === 0) { a[i] = E; changed = 1; }
        else if (fill[i] === total) { a[i] = F; changed = 1; }
      }
    }
    return changed;
  }

  function noteBias(index, n) {
    let score = -1, at = -1, val = F;
    for (let t = 0; t < n; t++) {
      if (lineBuf[t] !== U) continue;
      const s = Math.abs(fill[t] / total - 0.5);
      if (s > score) { score = s; at = t; val = fill[t] / total > 0.5 ? F : E; }
    }
    lineScore[index] = score;
    lineAt[index] = at;
    lineVal[index] = val;
  }

  function enqueue(index) {
    if (queued[index]) return;
    queued[index] = 1;
    queue.push(index);
  }

  function resetQueue() {
    head = 0;
    queue.length = 0;
    queued.fill(0);
  }

  function runQueue(g) {
    for (; head < queue.length; head++) {
      const index = queue[head];
      queued[index] = 0;
      const isCol = index < w, at = isCol ? index : index - w, n = isCol ? h : w;
      for (let t = 0; t < n; t++) lineBuf[t] = g[isCol ? t * w + at : at * w + t];
      const r = line(isCol ? p.cols[at] : p.rows[at], lineBuf.subarray(0, n));
      if (r < 0) return false;
      noteBias(index, n);
      if (r > 0) {
        for (let t = 0; t < n; t++) {
          const at2 = isCol ? t * w + at : at * w + t;
          if (g[at2] === lineBuf[t]) continue;
          g[at2] = lineBuf[t];
          enqueue(isCol ? w + t : t);
        }
      }
    }
    return true;
  }

  function cellOf(index, t) {
    return index < w ? t * w + index : (index - w) * w + t;
  }

  function bestBias(g) {
    let best = -1, bestScore = -1, bestVal = F;
    for (let i = 0; i < w + h; i++) {
      const at = lineAt[i];
      if (at < 0 || lineScore[i] <= bestScore) continue;
      if (g[cellOf(i, at)] !== U) continue;
      bestScore = lineScore[i];
      best = cellOf(i, at);
      bestVal = lineVal[i];
    }
    return { at: best, val: bestVal };
  }

  function dfs(g, budget, depth) {
    const b = bestBias(g);
    if (b.at < 0) return true;
    if (ops >= budget.ops) return false;
    const saveScore = lineScore.slice(), saveAt = lineAt.slice(), saveVal = lineVal.slice();
    const x = b.at % w, y = (b.at - x) / w;
    for (const v of [b.val, 3 - b.val]) {
      const copy = g.slice();
      copy[b.at] = v;
      resetQueue();
      enqueue(w + y);
      enqueue(x);
      if (runQueue(copy)) {
        if (dfs(copy, budget, depth + 1)) { g.set(copy); return true; }
      }
      if (ops >= budget.ops) return false;
      lineScore.set(saveScore);
      lineAt.set(saveAt);
      lineVal.set(saveVal);
    }
    return false;
  }

  // Returns { grid, solved, ops }.
  function solve(g, budget) {
    ops = 0;
    resetQueue();
    for (let y = 0; y < h; y++) enqueue(w + y);
    for (let x = 0; x < w; x++) enqueue(x);
    if (!runQueue(g)) return { solved: false, ops };
    const solved = dfs(g, budget, 0);
    return { solved, ops };
  }

  return { solve, ops: () => ops };
}

const ids = readdirSync(IN).sort();
const jobs = ids.map((id) => {
  const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
  const p = parse(text);
  return { id, p };
});
// Smallest first: their answers are cheap and leave the pool to the big ones.
jobs.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h || (a.id < b.id ? -1 : 1));

let pool = POOL;
for (let i = 0; i < jobs.length; i++) {
  const { id, p } = jobs[i];
  const share = Math.max(MIN_SHARE, Math.floor(pool / (jobs.length - i)));
  const s = solver(p);
  const g = new Uint8Array(p.w * p.h);
  const budget = { ops: Math.min(pool, share) };
  const { ops } = s.solve(g, budget);
  pool = Math.max(0, pool - ops);

  const rows = [];
  for (let y = 0; y < p.h; y++) {
    let text = '';
    for (let x = 0; x < p.w; x++) text += g[y * p.w + x] === F ? '#' : '.';
    rows.push(text);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), rows.join('\n') + '\n');
}
