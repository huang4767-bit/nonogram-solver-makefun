# Nonogram solver — make.fun nonogram-solver-01

Exact nonogram solver in a single `main.ts` (Node 22, no dependencies, no
network). Written for the make.fun `nonogram-solver-01-run-20261202`
competition.

## Method

1. **Exact line solving.** Each row/column is solved exactly against its
   clue with a forward/backward dynamic program: a cell is forced when every
   placement of the clue's blocks consistent with the known cells agrees on
   it. Lines are propagated to a fixed point with a work queue.
2. **Single-cell probing.** When line solving stalls, each unknown cell is
   tried both ways with incremental propagation; a value that contradicts is
   ruled out, forcing the opposite value. Passes repeat while they keep
   forcing cells, and probing is abandoned early when a pass forces almost
   nothing.
3. **Depth-first search.** If the grid is still unsolved, the search branches
   on the line with the fewest consistent placements (counted by DP,
   enumerated only for the chosen line), trying placements in deterministic
   order with backtracking; a single-cell branch is the fallback when every
   line has many placements.

## Determinism and budget

No clock, no randomness, no environment-dependent order. Work is budgeted by
counted operations (line solves, search nodes), never by wall time, so two
runs on the same input produce byte-identical output. Practice set
(10 puzzles): 600,000 / 1,000,000 points in ~19 s wall (limit 60 s).

## Layout

- `main.ts` — the whole solver; reads `/input/<id>/puzzle.txt`, writes
  `/output/<id>/solution.txt` (`#` filled, `.` empty).
- `LICENSE` — MIT.
- `.makefun/owner.json` — the wallet that owns this entry.
