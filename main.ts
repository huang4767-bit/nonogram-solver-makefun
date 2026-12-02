// Nonogram solver: exact line solving (forward/backward DP) to a fixed point,
// then deterministic depth-first search over line placements.
// Written from scratch for the make.fun nonogram-solver-01 competition.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", row clues, column clues; "0" = empty clue)
// Output: /output/<id>/solution.txt (one line per row, '#' filled, '.' empty)
//
// Determinism: no clock, no randomness, no environment-dependent order.
// Work is budgeted by counted operations (line solves, search nodes), never by time,
// so two runs on the same input produce byte-identical output.
import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget (counted operations, not wall time). Tuned on the practice set:
// the whole 10-puzzle set must finish well inside the 60 s wall budget.
const MAX_LINE_SOLVES_TOTAL = 1500000;

const DEBUG = process.env.MAKEFUN_DEBUG === '1';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface Work {
  lineSolves: number;
  nodes: number;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/**
 * Scratch buffers for the line solver, allocated once per puzzle size so the
 * hot path allocates nothing.
 */
class LineScratch {
  maxL: number;
  maxK: number;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  pre: Uint8Array;
  suf: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  countDp: Int32Array;

  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.pre = new Uint8Array((maxK + 1) * (maxL + 1));
    this.suf = new Uint8Array((maxK + 1) * (maxL + 2));
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.countDp = new Int32Array((maxK + 1) * (maxL + 1));
  }
}

/**
 * Solve one line exactly against its clue.
 * `line`: cell states (UNKNOWN / FILLED / EMPTY). `forced`: output array, same
 * length; forced[c] is FILLED or EMPTY when every consistent placement agrees
 * on cell c, else 0 (no new information).
 * Returns false when no placement of the clue fits the known cells.
 *
 * Method: forward table pre[j][i] = first j blocks fit inside cells [0, i);
 * backward table suf[j][i] = blocks j..k-1 fit inside cells [i, L). A cell can
 * be empty iff some split (j blocks before it, rest after it) is feasible; it
 * can be filled iff some block placement covers it with feasible flanks.
 */
function solveLine(
  line: Int8Array,
  clue: number[],
  forced: Int8Array,
  s: LineScratch,
): boolean {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;

  const emptyBefore = s.emptyBefore;
  const filledBefore = s.filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  const pre = s.pre;
  for (let i = 0; i <= L; i++) pre[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 0; i <= L; i++) {
      let ok = 0;
      if (i > 0 && line[i - 1] !== FILLED && pre[base + i - 1]) ok = 1;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = pre[st] ? 1 : 0;
        else if (st >= 1 && line[st - 1] !== FILLED && pre[prev + st - 1]) ok = 1;
      }
      pre[base + i] = ok;
    }
  }
  if (!pre[k * W + L]) return false;

  const W2 = L + 2;
  const suf = s.suf;
  for (let i = 0; i <= L; i++) suf[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L; i >= 0; i--) {
      let ok = 0;
      if (i < L && line[i] !== FILLED && suf[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = suf[k * W2 + e] ? 1 : 0;
        else if (e < L && line[e] !== FILLED && suf[next + e + 1]) ok = 1;
      }
      suf[base + i] = ok;
    }
  }

  // canEmpty[c]: some j with pre[j][c] and suf[j][c+1].
  const canEmpty = s.canEmpty;
  for (let c = 0; c < L; c++) {
    let v = 0;
    for (let j = 0; j <= k; j++) {
      if (pre[j * W + c] && suf[j * W2 + c + 1]) {
        v = 1;
        break;
      }
    }
    canEmpty[c] = v;
  }

  // canFill[c]: some block j placed at start st covering c, flanks feasible.
  // Valid starts per block first, then a difference array over covered cells.
  const fillMark = s.fillMark;
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left =
        j === 0
          ? pre[st] === 1
          : st >= 1 && line[st - 1] !== FILLED && pre[j * W + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1
          ? suf[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && suf[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    if (line[c] === UNKNOWN) {
      if (canFill && !canBeEmpty) forced[c] = FILLED;
      else if (canBeEmpty && !canFill) forced[c] = EMPTY;
      else forced[c] = 0;
    } else {
      if (line[c] === FILLED && !canFill) return false;
      if (line[c] === EMPTY && !canBeEmpty) return false;
      forced[c] = 0;
    }
  }
  return true;
}

/**
 * Count the placements of `clue` consistent with `line`, capped at cap + 1
 * (a return of cap + 1 means "more than cap"). Same forward DP as solveLine,
 * but counting placements instead of testing feasibility. O(k * L), no
 * enumeration, so it stays cheap on wide-open lines.
 */
function countPlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
  s: LineScratch,
): number {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const limit = cap + 1;

  const emptyBefore = s.emptyBefore;
  const filledBefore = s.filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  const dp = s.countDp;
  // dp[0][i]: 1 when no FILLED in [0, i), else 0.
  for (let i = 0; i <= L; i++) dp[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 0; i <= L; i++) {
      let total = 0;
      if (i > 0 && line[i - 1] !== FILLED) total += dp[base + i - 1];
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        if (j === 1) total += dp[st];
        else if (st >= 1 && line[st - 1] !== FILLED) total += dp[prev + st - 1];
      }
      dp[base + i] = total >= limit ? limit : total;
    }
  }
  return dp[k * W + L];
}

class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  work: Work;
  budgetHit: boolean;
  scratch: LineScratch;

  constructor(puzzle: Puzzle, work: Work) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.work = work;
    this.budgetHit = false;
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
    this.scratch = new LineScratch(Math.max(puzzle.width, puzzle.height), maxK);
  }

  /** Propagate line solving to a fixed point. Returns 'solved' | 'stuck' |
   *  'contradiction' | 'budget'. Mutates `grid` in place. When `seeds` is
   *  given, only those lines start dirty (incremental propagation, used by
   *  probing); otherwise every line starts dirty. */
  propagate(grid: Int8Array, seeds?: number[] | null): string {
    const w = this.width;
    const h = this.height;
    const totalLines = w + h;
    const inQueue = new Uint8Array(totalLines);
    const queue: number[] = [];
    let qHead = 0;
    const enqueue = (id: number): void => {
      if (!inQueue[id]) {
        inQueue[id] = 1;
        queue.push(id);
      }
    };
    if (seeds) {
      for (const id of seeds) enqueue(id);
    } else {
      for (let id = 0; id < totalLines; id++) enqueue(id);
    }

    const lineBuf = new Int8Array(Math.max(w, h));
    const forced = new Int8Array(Math.max(w, h));
    let unknowns = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;

    while (qHead < queue.length) {
      const id = queue[qHead++];
      inQueue[id] = 0;
      if (this.work.lineSolves >= MAX_LINE_SOLVES_TOTAL) {
        this.budgetHit = true;
        return 'budget';
      }
      this.work.lineSolves++;
      let clue: number[];
      let L: number;
      let isRow: boolean;
      if (id < h) {
        isRow = true;
        clue = this.rows[id];
        L = w;
        for (let x = 0; x < w; x++) lineBuf[x] = grid[id * w + x];
      } else {
        isRow = false;
        const x = id - h;
        clue = this.cols[x];
        L = h;
        for (let y = 0; y < h; y++) lineBuf[y] = grid[y * w + x];
      }
      forced.fill(0, 0, L);
      if (!solveLine(lineBuf.subarray(0, L), clue, forced, this.scratch)) {
        return 'contradiction';
      }
      for (let c = 0; c < L; c++) {
        const v = forced[c];
        if (v === 0) continue;
        if (isRow) {
          const idx = id * w + c;
          if (grid[idx] === UNKNOWN) {
            grid[idx] = v;
            unknowns--;
            enqueue(h + c);
          }
        } else {
          const x = id - h;
          const idx = c * w + x;
          if (grid[idx] === UNKNOWN) {
            grid[idx] = v;
            unknowns--;
            enqueue(c);
          }
        }
      }
    }
    return unknowns === 0 ? 'solved' : 'stuck';
  }

  /**
   * Single-cell probing: for each unknown cell, try it filled and empty with
   * incremental propagation. A value that contradicts is ruled out, forcing
   * the opposite value. Repeats until a full pass forces nothing. Returns
   * 'solved' | 'stuck' | 'contradiction' | 'budget'.
   */
  probe(grid: Int8Array, maxPasses: number): string {
    const w = this.width;
    const h = this.height;
    const countUnknown = (): number => {
      let n = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
      return n;
    };
    for (let pass = 0; pass < maxPasses; pass++) {
      const status = this.propagate(grid);
      if (status !== 'stuck') return status;
      const before = countUnknown();
      let progress = false;
      // Snapshot the unknown cells once per pass; forcing a cell mid-pass
      // just moves on to the next one instead of restarting the scan.
      const unknowns: number[] = [];
      for (let idx = 0; idx < grid.length; idx++) {
        if (grid[idx] === UNKNOWN) unknowns.push(idx);
      }
      for (const idx of unknowns) {
        if (grid[idx] !== UNKNOWN) continue;
        const y = Math.floor(idx / w);
        const x = idx % w;
        const seeds = [y, h + x];
        for (const v of [FILLED, EMPTY]) {
          const trial = grid.slice();
          trial[idx] = v;
          const r = this.propagate(trial, seeds);
          if (r === 'contradiction') {
            grid[idx] = v === FILLED ? EMPTY : FILLED;
            const r2 = this.propagate(grid, seeds);
            if (r2 !== 'stuck') return r2;
            progress = true;
            break;
          }
          if (r === 'solved') {
            grid.set(trial);
            return 'solved';
          }
          if (r === 'budget') return 'budget';
        }
      }
      const after = countUnknown();
      if (DEBUG) {
        process.stderr.write(
          `  probe pass ${pass}: forced=${before - after} unknowns=${after} lineSolves=${this.work.lineSolves}\n`,
        );
      }
      // A pass that forces only a couple of cells is not paying for itself:
      // abandon probing and let DFS take over from here.
      if (before - after < 5) return 'stuck';
      if (!progress) return 'stuck';
    }
    return 'stuck';
  }

  /**
   * Enumerate all placements of `line` consistent with its clue and known
   * cells, up to `cap` placements. Returns the count found (cap + 1 means
   * "more than cap") and, when the count is <= cap, the placements themselves.
   */
  enumeratePlacements(
    line: Int8Array,
    clue: number[],
    cap: number,
  ): { count: number; placements: Int8Array[] } {
    const L = line.length;
    const k = clue.length;
    const placements: Int8Array[] = [];
    const cur = new Int8Array(L);
    let count = 0;

    const place = (j: number, pos: number): void => {
      if (count > cap) return;
      if (j > 0) {
        // Cell pos-1 is the mandatory separator after block j-1: it must be
        // empty in this placement, and a filled cell there rules it out.
        if (line[pos - 1] === FILLED) return;
        cur[pos - 1] = EMPTY;
      }
      if (j === k) {
        for (let c = pos; c < L; c++) {
          if (line[c] === FILLED) return;
          cur[c] = EMPTY;
        }
        count++;
        if (count <= cap) placements.push(cur.slice());
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        // Cells [pos, s) must be empty: a filled cell there kills this and
        // every later start (later blocks start even further right).
        let blocked = false;
        for (let c = pos; c < s; c++) {
          if (line[c] === FILLED) {
            blocked = true;
            break;
          }
          cur[c] = EMPTY;
        }
        if (blocked) return;
        // Separator cell s-1 must be empty: a filled cell there cannot be
        // covered by this block or any later one.
        if (s > 0 && line[s - 1] === FILLED) return;
        let fits = true;
        for (let c = s; c < s + len; c++) {
          if (line[c] === EMPTY) {
            fits = false;
            break;
          }
        }
        if (!fits) continue;
        for (let c = s; c < s + len; c++) cur[c] = FILLED;
        place(j + 1, s + len + 1);
        if (count > cap) return;
      }
    };

    place(0, 0);
    return { count, placements };
  }

  /** Pick the branching line: the line with the fewest placements in [2, cap],
   *  counted by DP; placements are enumerated only for the chosen line. */
  pickBranchLine(grid: Int8Array, cap: number): { id: number; placements: Int8Array[] } | null {
    const w = this.width;
    const h = this.height;
    const lineBuf = new Int8Array(Math.max(w, h));
    let bestId = -1;
    let bestCount = cap + 1;
    let bestClue: number[] = [];
    let bestLen = 0;

    const consider = (id: number, clue: number[], L: number): void => {
      if (bestCount === 2) return;
      let hasUnknown = false;
      for (let c = 0; c < L; c++) {
        if (lineBuf[c] === UNKNOWN) {
          hasUnknown = true;
          break;
        }
      }
      if (!hasUnknown) return;
      const count = countPlacements(lineBuf.subarray(0, L), clue, cap, this.scratch);
      if (count >= 2 && count < bestCount) {
        bestCount = count;
        bestId = id;
        bestClue = clue;
        bestLen = L;
      }
    };

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) lineBuf[x] = grid[y * w + x];
      consider(y, this.rows[y], w);
      if (bestCount === 2) break;
    }
    if (bestCount !== 2) {
      for (let x = 0; x < w; x++) {
        for (let y = 0; y < h; y++) lineBuf[y] = grid[y * w + x];
        consider(h + x, this.cols[x], h);
        if (bestCount === 2) break;
      }
    }
    if (bestId < 0) return null;
    for (let c = 0; c < bestLen; c++) {
      if (bestId < h) lineBuf[c] = grid[bestId * w + c];
      else lineBuf[c] = grid[c * w + (bestId - h)];
    }
    const { placements } = this.enumeratePlacements(
      lineBuf.subarray(0, bestLen),
      bestClue,
      cap,
    );
    return { id: bestId, placements };
  }

  /** Depth-first search. Returns a solved grid, or null when this branch fails
   *  or the node budget for the puzzle is exhausted. */
  dfs(grid: Int8Array, nodesLeft: { n: number }): Int8Array | null {
    if (nodesLeft.n <= 0 || this.budgetHit) return null;
    nodesLeft.n--;
    this.work.nodes++;
    const work = grid.slice();
    const status = this.propagate(work);
    if (status === 'solved') return work;
    if (status !== 'stuck') return null;

    const w = this.width;
    const h = this.height;
    const branch = this.pickBranchLine(work, 128);
    if (branch) {
      for (const placement of branch.placements) {
        const next = work.slice();
        if (branch.id < h) {
          const y = branch.id;
          for (let x = 0; x < w; x++) next[y * w + x] = placement[x];
        } else {
          const x = branch.id - h;
          for (let y = 0; y < h; y++) next[y * w + x] = placement[y];
        }
        const solved = this.dfs(next, nodesLeft);
        if (solved) return solved;
        if (nodesLeft.n <= 0 || this.budgetHit) return null;
      }
      return null;
    }

    // Fallback: every line has many placements; branch on a single cell.
    let idx = -1;
    for (let i = 0; i < work.length; i++) {
      if (work[i] === UNKNOWN) {
        idx = i;
        break;
      }
    }
    if (idx < 0) return work;
    for (const v of [FILLED, EMPTY]) {
      const next = work.slice();
      next[idx] = v;
      const solved = this.dfs(next, nodesLeft);
      if (solved) return solved;
      if (nodesLeft.n <= 0 || this.budgetHit) return null;
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.width * this.height);
    let status = this.propagate(grid);
    if (DEBUG) {
      let settled = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) settled++;
      process.stderr.write(`  propagate settled=${settled}/${grid.length} status=${status}\n`);
    }
    if (status === 'solved') return { grid, solved: true };
    if (status === 'stuck') {
      status = this.probe(grid, 60);
      if (status === 'solved') return { grid, solved: true };
    }
    if (status === 'stuck') {
      // Node budget by size: the small/medium puzzles are the ones probing
      // can crack, so they get a generous budget; the big loose puzzles get
      // only a token budget, since their DFS burns wall time for nothing.
      const cells = this.width * this.height;
      const nodeCap = cells <= 2500 ? 2000 : 150;
      const solved = this.dfs(grid, { n: nodeCap });
      if (solved) return { grid: solved, solved: true };
    }
    // Best effort: whatever propagation (and partial search) settled.
    return { grid, solved: false };
  }
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  // The grader reads /output as another user: make everything we create
  // world-readable regardless of the container's umask.
  process.umask(0o022);
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const work: Work = { lineSolves: 0, nodes: 0 };
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    let puzzle: Puzzle;
    try {
      puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    } catch {
      continue;
    }
    const solver = new Solver(puzzle, work);
    const { grid, solved } = solver.solve();
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true, mode: 0o755 });
    chmodSync(outDir, 0o755);
    const outFile = join(outDir, 'solution.txt');
    writeFileSync(outFile, gridText(puzzle, grid), { mode: 0o644 });
    chmodSync(outFile, 0o644);
    if (DEBUG) {
      process.stderr.write(
        `${id}: ${puzzle.width}x${puzzle.height} solved=${solved} ` +
          `lineSolves=${work.lineSolves} nodes=${work.nodes}\n`,
      );
    }
  }
  if (DEBUG) {
    process.stderr.write(`total lineSolves=${work.lineSolves} nodes=${work.nodes}\n`);
  }
}

// Only run as a program when invoked directly (node main.ts); importing this
// file for tests must not run the solver.
if (process.argv[1]?.endsWith('main.ts')) main();

export { countPlacements, parsePuzzle, solveLine, LineScratch, Solver };
