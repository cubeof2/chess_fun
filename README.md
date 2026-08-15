# Engine-Guided Weak Chess Solver

A Python 3.11+ high-performance asymmetric AND/OR proof-tree solver that attempts to find a **forced winning strategy for White** in any given chess position, using Stockfish 18 as its evaluation oracle and Syzygy endgame tablebases as perfect-play terminators.

---

## Architecture

```
main.py                  CLI entry point (argparse + Rich live display)
├── solver.py            Core AND/OR recursive proof-tree search
├── engine_oracle.py     Async Stockfish pool (python-chess UCI)
├── tablebase_manager.py Syzygy local files + Lichess API fallback
└── transposition_table.py Zobrist/EPD-keyed DAG cache (memory | SQLite)
```

### Algorithm

```
OR-node  (White's turn)
  ├── Get candidate moves via Stockfish (filtered: eval > MIN_EVAL)
  ├── Sort descending by eval (best first)
  └── For each candidate:
        push move → AND-node
        if AND-node = WIN → proven WIN, stop

AND-node (Black's turn)
  ├── Evaluate ALL legal Black responses in parallel via EnginePool
  ├── Sort ascending by White-eval (hardest defenses first)
  └── For each Black move:
        if eval <= 0 → prune immediately (Black holds)
        push move → OR-node
        if OR-node ≠ WIN → Black found a hold → FAILED
  └── All responses refuted → WIN for White
```

**Pruning layers** (in order):
1. Native checkmate / stalemate / 50-move / repetition
2. Syzygy tablebases (≤7 pieces) — local or Lichess API
3. Transposition table (EPD-keyed, states: WIN/DRAW/LOSS/FAILED/IN_PROGRESS)
4. Stockfish eval filter (skip White moves ≤ threshold; prune Black branches ≤ 0)

---

## Requirements

- Python 3.11+
- Stockfish 18 binary (**not included** — see below)
- Internet access for Lichess Syzygy API fallback, **or** local Syzygy tablebase files (**not included** — see below)

```bash
pip install -r requirements.txt
```

### Stockfish

The Stockfish binary is gitignored and must be downloaded separately.

1. Download Stockfish 18 from **https://stockfishchess.org/download/**
2. Extract the archive into the repo root so the folder looks like:
   ```
   stockfish-windows-x86-64-avx2/
   └── stockfish/
       └── stockfish-windows-x86-64-avx2.exe
   ```
3. The solver auto-detects this path — no `--stockfish` flag needed unless you place it elsewhere.

### Syzygy Endgame Tablebases (optional but recommended)

Without local files the solver falls back to the **Lichess Syzygy API** (requires internet, adds ~100–500 ms per probe).  For offline or high-throughput use, download the tablebase files locally:

| Size | Coverage | Download |
|---|---|---|
| ~1 GB | 3–5 piece | https://syzygy-tables.info |
| ~149 GB | 6 piece | https://syzygy-tables.info |
| ~18 TB | 7 piece | https://syzygy-tables.info |

After downloading, point the solver at the directory:
```bash
python main.py --fen "<FEN>" --syzygy /path/to/syzygy/files
```
Tablebase files (`*.rtbw`, `*.rtbz`) are also gitignored.

---

## Usage

```bash
# Quickest demo — K+Q vs K checkmate in 1
python main.py --preset kq_vs_k

# K+R vs K (hits Syzygy API)
python main.py --preset kr_vs_k --max-depth 8

# Custom FEN
python main.py --fen "8/8/8/8/8/3K4/8/3kQ3 w - - 0 1" \
               --max-depth 10 --workers 4 --sf-depth 14

# With local Syzygy tablebases (much faster for ≤7 piece positions)
python main.py --fen "<FEN>" --syzygy /path/to/syzygy

# Persistent transposition table across restarts
python main.py --fen "<FEN>" --backend sqlite --db-path solver_cache.db
```

### All Options

| Flag | Default | Description |
|---|---|---|
| `--fen FEN` | kq_vs_k | Starting position FEN |
| `--preset NAME` | — | Built-in test position |
| `--stockfish PATH` | auto-detected | Path to Stockfish binary |
| `--syzygy PATH` | None | Local Syzygy tablebase directory |
| `--max-depth N` | 10 | Maximum proof-tree depth (plies) |
| `--workers N` | 3 | Stockfish engine pool size |
| `--sf-depth N` | 12 | Search depth for White candidate moves (OR-nodes) |
| `--and-depth N` | 10 | Search depth for Black pruning (AND-nodes) |
| `--min-eval F` | 0.05 | Min eval (pawns) for White candidates |
| `--max-candidates N` | 0 | Max White candidates per OR-node (0=unlimited) |
| `--backend` | memory | Transposition table: `memory` or `sqlite` |
| `--db-path PATH` | solver_cache.db | SQLite file path |
| `--output PATH` | proof_tree.json | Proof tree JSON export path |
| `--log-file PATH` | solver.log | Log file path |
| `--log-level` | INFO | Console verbosity: DEBUG/INFO/WARNING/ERROR |
| `--hash-mb N` | 64 | Hash table per engine (MiB) |
| `--threads-per-engine N` | 1 | CPU threads per Stockfish process |

### Built-in Presets

| Name | FEN |
|---|---|
| `kq_vs_k` | `8/8/8/8/8/3K4/8/3kQ3 w - - 0 1` |
| `kr_vs_k` | `8/8/8/8/8/3K4/8/3kR3 w - - 0 1` |
| `start` | Standard starting position |
| `italian` | Italian Game after 3.Bc4 |
| `fried_liver` | Fried Liver Attack setup |

---

## Output

### Console
Rich live panel showing nodes/sec, TT hits, TB hits, eval-pruned branches, and elapsed time.

### `proof_tree.json`
Recursive JSON tree of the proven winning line:

```json
{
  "fen": "8/8/8/8/8/3K4/8/3kQ3 w - - 0 1",
  "move_uci": "e1d2",
  "move_san": "Qd2#",
  "eval_white": 999.0,
  "result": "WIN",
  "node_type": "OR",
  "depth": 0,
  "children": [
    {
      "fen": "8/8/8/8/8/3K4/3Q4/3k4 b - - 1 1",
      "result": "LOSS",
      "node_type": "TERMINAL",
      ...
    }
  ]
}
```

### `solver.log`
Full DEBUG-level structured log of every node expansion, eval, and pruning decision.

---

## Exit Codes

| Code | Meaning |
|---|---|
| 0 | Forced win proven — `proof_tree.json` written |
| 1 | No forced win found at given depth |
| 2 | Fatal error (bad FEN, missing binary, etc.) |