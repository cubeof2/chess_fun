"""
main.py
=======
CLI entry point for the Engine-Guided Weak Chess Solver.

Usage
-----
    python main.py [OPTIONS]

Examples
--------
    # Simple endgame test (K+Q vs K) — should prove WIN quickly
    python main.py --fen "8/8/8/8/8/3K4/8/3kQ3 w - - 0 1" \\
                   --stockfish stockfish-windows-x86-64-avx2/stockfish/stockfish-windows-x86-64-avx2.exe \\
                   --max-depth 8 --workers 3

    # More complex position with SQLite persistence
    python main.py --fen "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3" \\
                   --stockfish /usr/games/stockfish \\
                   --max-depth 10 --backend sqlite --db-path cache.db

Exit codes
----------
  0 — forced win found and proof tree exported
  1 — search exhausted with no proven win
  2 — fatal error (bad FEN, missing binary, etc.)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

import chess
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from engine_oracle import EnginePool
from solver import SolverConfig, WeakSolver, SearchMetrics, export_proof_tree
from tablebase_manager import TablebaseManager
from transposition_table import TranspositionTable

import io
console = Console(file=io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace") if hasattr(sys.stdout, 'buffer') else sys.stdout)

# Default Stockfish path relative to this file
_DEFAULT_SF = str(
    Path(__file__).parent
    / "stockfish-windows-x86-64-avx2"
    / "stockfish"
    / "stockfish-windows-x86-64-avx2.exe"
)

# Well-known test positions
_TEST_POSITIONS = {
    "kq_vs_k":    "8/8/8/8/8/3K4/8/3kQ3 w - - 0 1",
    "kr_vs_k":    "8/8/8/8/8/3K4/8/3kR3 w - - 0 1",
    "start":      chess.STARTING_FEN,
    "italian":    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "fried_liver": "r1bqkb1r/ppp2ppp/2n5/3np3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 1 5",
}


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chess_weak_solver",
        description="Engine-Guided Weak Solver for Chess — find forced wins using Stockfish + Syzygy.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"  {k:15s}  {v}" for k, v in _TEST_POSITIONS.items()
        ),
    )

    pos_group = parser.add_mutually_exclusive_group()
    pos_group.add_argument(
        "--fen",
        metavar="FEN",
        default=None,
        help="Starting position FEN string.",
    )
    pos_group.add_argument(
        "--preset",
        choices=list(_TEST_POSITIONS.keys()),
        default=None,
        help="Use a built-in test position.",
    )

    parser.add_argument(
        "--stockfish",
        metavar="PATH",
        default=_DEFAULT_SF,
        help=f"Path to Stockfish binary. (default: {_DEFAULT_SF})",
    )
    parser.add_argument(
        "--syzygy",
        metavar="PATH",
        default=None,
        help="Path to local Syzygy tablebase directory (optional).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=10,
        metavar="N",
        help="Maximum proof-tree depth in plies. (default: 10)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        metavar="N",
        help="Number of parallel Stockfish engine instances. (default: 3)",
    )
    parser.add_argument(
        "--sf-depth",
        type=int,
        default=12,
        metavar="N",
        help="Stockfish search depth for OR-node candidates. (default: 12)",
    )
    parser.add_argument(
        "--and-depth",
        type=int,
        default=10,
        metavar="N",
        help="Stockfish search depth for AND-node pruning. (default: 10)",
    )
    parser.add_argument(
        "--min-eval",
        type=float,
        default=0.05,
        metavar="F",
        help="Min evaluation threshold (pawns) for White candidates. (default: 0.05)",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        metavar="N",
        help="Max White candidate moves per OR-node (0 = unlimited). (default: 0)",
    )
    parser.add_argument(
        "--backend",
        choices=["memory", "sqlite"],
        default="memory",
        help="Transposition table storage backend. (default: memory)",
    )
    parser.add_argument(
        "--db-path",
        metavar="PATH",
        default="solver_cache.db",
        help="SQLite database path (used only when --backend=sqlite). (default: solver_cache.db)",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        default="proof_tree.json",
        help="Output path for the JSON proof tree. (default: proof_tree.json)",
    )
    parser.add_argument(
        "--log-file",
        metavar="PATH",
        default="solver.log",
        help="Log file path. (default: solver.log)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Console log verbosity. (default: INFO)",
    )
    parser.add_argument(
        "--hash-mb",
        type=int,
        default=64,
        metavar="N",
        help="Hash table size per Stockfish engine in MiB. (default: 64)",
    )
    parser.add_argument(
        "--threads-per-engine",
        type=int,
        default=1,
        metavar="N",
        help="CPU threads per Stockfish engine. (default: 1)",
    )
    return parser


# ---------------------------------------------------------------------------
# Rich live display helpers
# ---------------------------------------------------------------------------

def _make_config_panel(args: argparse.Namespace, fen: str) -> Panel:
    """Render a summary of solver configuration."""
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", justify="right")
    table.add_column(style="white")

    rows = [
        ("FEN",             fen),
        ("Stockfish",       args.stockfish),
        ("Syzygy",          args.syzygy or "Lichess API fallback"),
        ("Max depth",       str(args.max_depth)),
        ("Workers",         str(args.workers)),
        ("SF depth (OR)",   str(args.sf_depth)),
        ("SF depth (AND)",  str(args.and_depth)),
        ("Min eval",        f"{args.min_eval:+.3f} pawns"),
        ("TT backend",      args.backend),
        ("Output",          args.output),
    ]
    for label, value in rows:
        table.add_row(label, value)

    return Panel(
        table,
        title="[bold green]>> Engine-Guided Weak Chess Solver[/bold green]",
        border_style="green",
        padding=(1, 2),
    )


def _make_stats_table(metrics: SearchMetrics, tt: TranspositionTable) -> Table:
    table = Table.grid(padding=(0, 3))
    table.add_column(style="bold yellow", justify="right")
    table.add_column(style="white")
    table.add_row("Nodes expanded",  f"{metrics.nodes_expanded:>10,}")
    table.add_row("TT hits",         f"{metrics.tt_hits:>10,}")
    table.add_row("TB hits",         f"{metrics.tb_hits:>10,}")
    table.add_row("Pruned (eval)",   f"{metrics.pruned_by_eval:>10,}")
    table.add_row("TT size",         f"{tt.size():>10,}")
    table.add_row("Nodes/sec",       f"{metrics.nps():>10,.0f}")
    table.add_row("Elapsed",         f"{metrics.elapsed():>9.1f}s")
    return table


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str, log_level: str) -> None:
    """Configure file + console logging."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    # File handler: always DEBUG
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)-8s] %(name)s: %(message)s")
    )

    # Console handler: respects --log-level (but we'll use Rich for most output)
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(logging.Formatter("[%(levelname)-8s] %(name)s: %(message)s"))

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(console_handler)


# ---------------------------------------------------------------------------
# Async main
# ---------------------------------------------------------------------------

async def async_main(args: argparse.Namespace) -> int:
    """Async entry point. Returns an exit code."""

    # --- Resolve FEN ---
    if args.preset:
        fen = _TEST_POSITIONS[args.preset]
    elif args.fen:
        fen = args.fen
    else:
        fen = _TEST_POSITIONS["kq_vs_k"]  # safe default for a quick demo

    try:
        board = chess.Board(fen)
    except ValueError as exc:
        console.print(f"[bold red]Invalid FEN:[/bold red] {exc}")
        return 2

    if board.turn != chess.WHITE:
        console.print(
            "[bold yellow]Warning:[/bold yellow] FEN indicates it is Black's turn. "
            "The solver searches for a White forced win — consider swapping colours."
        )

    # --- Display config ---
    console.print(_make_config_panel(args, fen))

    # --- Validate Stockfish path ---
    if not Path(args.stockfish).exists():
        console.print(
            f"[bold red]Stockfish binary not found:[/bold red] {args.stockfish}\n"
            "Provide the correct path via [bold]--stockfish[/bold]."
        )
        return 2

    # --- Build configuration ---
    cfg = SolverConfig(
        or_depth=args.sf_depth,
        and_depth=args.and_depth,
        min_eval=args.min_eval,
        max_depth=args.max_depth,
        max_candidates=args.max_candidates,
    )

    # --- Wire up components ---
    tt = TranspositionTable(
        backend=args.backend,
        db_path=args.db_path if args.backend == "sqlite" else None,
    )

    # --- Progress display ---
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        TextColumn("[green]{task.fields[nodes]:>10,} nodes"),
        TimeElapsedColumn(),
        console=console,
        refresh_per_second=4,
    )
    task_id = progress.add_task("Searching…", total=None, nodes=0)

    # Shared metrics reference updated by the callback
    _last_metrics: list[SearchMetrics] = [SearchMetrics()]

    async def progress_cb(m: SearchMetrics) -> None:
        _last_metrics[0] = m
        progress.update(task_id, description=f"Depth ?? | {m.nodes_expanded:,} nodes", nodes=m.nodes_expanded)

    result_code = 1
    proof_root = None

    async with TablebaseManager(
        local_path=args.syzygy,
        use_api_fallback=True,
    ) as tb:
        async with EnginePool(
            sf_path=args.stockfish,
            pool_size=args.workers,
            threads_per_engine=args.threads_per_engine,
            hash_mb=args.hash_mb,
        ) as pool:
            solver = WeakSolver(
                engine_pool=pool,
                tablebase=tb,
                tt=tt,
                config=cfg,
                progress_callback=progress_cb,
            )

            start = time.monotonic()
            with Live(console=console, refresh_per_second=4):
                with progress:
                    proved, proof_root = await solver.run(board)

            elapsed = time.monotonic() - start
            metrics = solver.metrics

    # --- Final report ---
    console.rule("[bold]Search Complete[/bold]")
    console.print(_make_stats_table(metrics, tt))

    if proved and proof_root is not None:
        console.print(
            f"[bold green]FORCED WIN PROVEN[/bold green] in {elapsed:.2f}s "
            f"({metrics.nodes_expanded:,} nodes)"
        )
        console.print(f"  Best move: [bold cyan]{proof_root.move_san}[/bold cyan] "
                      f"(eval: [yellow]{proof_root.eval_white:+.2f}[/yellow])")
        export_proof_tree(proof_root, args.output)
        console.print(f"  Proof tree exported -> {Path(args.output).resolve()}")
        result_code = 0
    else:
        console.print(
            f"[bold red]NO FORCED WIN FOUND[/bold red] at depth <= {args.max_depth} "
            f"({elapsed:.2f}s, {metrics.nodes_expanded:,} nodes)"
        )
        console.print(
            "  Try increasing [bold]--max-depth[/bold] or lowering [bold]--min-eval[/bold]."
        )
        result_code = 1

    tt.close()
    return result_code


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging(args.log_file, args.log_level)

    try:
        code = asyncio.run(async_main(args))
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Interrupted by user.[/bold yellow]")
        code = 2
    except Exception as exc:
        console.print(f"[bold red]Fatal error:[/bold red] {exc}")
        logging.exception("Unhandled exception in main")
        code = 2

    sys.exit(code)


if __name__ == "__main__":
    main()
