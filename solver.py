"""
solver.py
=========
Core AND/OR proof-tree search for the Engine-Guided Weak Chess Solver.

Algorithm overview
------------------
The solver attempts to *weakly solve* a position for White — i.e., find a
forced winning strategy regardless of how Black plays.

  OR-node  (White's turn)
    Iterate candidate White moves in descending eval order.
    White only needs ONE move that wins against ALL Black responses.
    ⟹ returns WIN if any child AND-node returns WIN.

  AND-node  (Black's turn)
    Iterate ALL legal Black moves in ascending eval order (hardest first).
    Black wins if it can find even ONE holding move.
    ⟹ returns WIN (for White) only if every child OR-node returns WIN.

Pruning layers
--------------
  Level 0 – Native terminal detection (checkmate / stalemate / draws).
  Level 1 – Syzygy tablebases for ≤7-piece positions.
  Level 2 – Transposition table cache (WIN / DRAW / LOSS / FAILED).
  Level 3 – Stockfish filter:
               OR-node:  skip White moves whose eval ≤ MIN_EVAL.
               AND-node: short-circuit if Black's best response gives
                         eval ≤ 0 for White (draw / Black wins → prune).

Iterative deepening
-------------------
The outer driver ``WeakSolver.run()`` loops from depth 2 → max_depth in
steps of 2, reusing transposition table results across iterations.

JSON proof tree export
----------------------
A compact JSON tree of the proven winning line is written to ``output``
on success.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import chess

from engine_oracle import EnginePool, ScoredMove, MATE_SCORE
from tablebase_manager import TablebaseManager, NodeResult
from transposition_table import TranspositionTable, NodeState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SolverConfig:
    """Tunable parameters for the weak solver."""

    # Stockfish search depth for candidate-move generation (White OR-nodes)
    or_depth: int = 14
    # Stockfish search depth for quick Black-response pruning (AND-nodes)
    and_depth: int = 10
    # Minimum evaluation (pawns, White POV) for a White candidate move
    min_eval: float = 0.05
    # Maximum proof-tree depth (half-moves / plies)
    max_depth: int = 12
    # Number of White candidate moves to consider per OR-node (0 = unlimited)
    max_candidates: int = 0


# ---------------------------------------------------------------------------
# Proof tree node (for JSON export)
# ---------------------------------------------------------------------------

@dataclass
class ProofNode:
    """A node in the exported proof tree."""

    fen: str
    move_uci: Optional[str]        # move that led to this position
    move_san: Optional[str]        # same move in SAN notation
    eval_white: Optional[float]    # Stockfish eval at this node (White POV)
    result: str                    # WIN / DRAW / LOSS / FAILED / TERMINAL
    node_type: str                 # OR / AND / TERMINAL
    depth: int
    children: list["ProofNode"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["children"] = [c.to_dict() for c in self.children]
        return d


# ---------------------------------------------------------------------------
# Search metrics
# ---------------------------------------------------------------------------

@dataclass
class SearchMetrics:
    """Live counters updated during search."""

    nodes_expanded: int = 0
    tt_hits: int = 0
    tb_hits: int = 0
    pruned_by_eval: int = 0
    start_time: float = field(default_factory=time.monotonic)

    def elapsed(self) -> float:
        return time.monotonic() - self.start_time

    def nps(self) -> float:
        elapsed = self.elapsed()
        return self.nodes_expanded / elapsed if elapsed > 0 else 0.0


# ---------------------------------------------------------------------------
# Core solver class
# ---------------------------------------------------------------------------

class WeakSolver:
    """
    Engine-guided AND/OR proof-tree weak solver.

    Parameters
    ----------
    engine_pool:
        Pre-opened ``EnginePool`` to use for evaluations.
    tablebase:
        Pre-opened ``TablebaseManager`` for endgame lookups.
    tt:
        ``TranspositionTable`` instance for caching.
    config:
        ``SolverConfig`` with search parameters.
    progress_callback:
        Optional async callable ``(metrics: SearchMetrics) -> None`` called
        after each node expansion (for live progress display).
    """

    def __init__(
        self,
        engine_pool: EnginePool,
        tablebase: TablebaseManager,
        tt: TranspositionTable,
        config: SolverConfig,
        progress_callback: Optional[Any] = None,
    ) -> None:
        self._pool = engine_pool
        self._tb = tablebase
        self._tt = tt
        self._cfg = config
        self._progress_cb = progress_callback
        self._metrics = SearchMetrics()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self, board: chess.Board) -> tuple[bool, Optional[ProofNode]]:
        """
        Attempt to weakly solve ``board`` for White using iterative deepening.

        Returns
        -------
        (proved, proof_tree)
            ``proved`` is True if a forced win for White was found.
            ``proof_tree`` is the root ``ProofNode`` (or None if not proved).
        """
        self._metrics = SearchMetrics()
        root_fen = board.fen()

        for depth in range(2, self._cfg.max_depth + 1, 2):
            logger.info("=== Iterative deepening: depth %d ===", depth)
            board_copy = chess.Board(root_fen)
            proved, proof_node = await self._solve_or(board_copy, depth, depth)
            if proved and proof_node is not None:
                logger.info(
                    "✓ Forced win proven at depth %d | nodes=%d | elapsed=%.1fs",
                    depth,
                    self._metrics.nodes_expanded,
                    self._metrics.elapsed(),
                )
                return True, proof_node
            else:
                logger.info(
                    "✗ No forced win at depth %d | nodes=%d | elapsed=%.1fs",
                    depth,
                    self._metrics.nodes_expanded,
                    self._metrics.elapsed(),
                )

        return False, None

    # ------------------------------------------------------------------
    # Metrics accessor
    # ------------------------------------------------------------------

    @property
    def metrics(self) -> SearchMetrics:
        return self._metrics

    # ------------------------------------------------------------------
    # OR-node (White's turn — find ONE winning move)
    # ------------------------------------------------------------------

    async def _solve_or(
        self,
        board: chess.Board,
        depth: int,
        max_depth: int,
    ) -> tuple[bool, Optional[ProofNode]]:
        """
        White OR-node: return True (WIN) if White has at least one move
        that wins against ALL Black responses.
        """
        self._metrics.nodes_expanded += 1
        if self._progress_cb:
            await self._progress_cb(self._metrics)

        node_fen = board.fen()

        # ---- Level 0: terminal checks ----
        terminal = self._check_terminal(board)
        if terminal is not None:
            result_str = "WIN" if terminal == NodeResult.WIN else (
                "DRAW" if terminal == NodeResult.DRAW else "LOSS"
            )
            return terminal == NodeResult.WIN, ProofNode(
                fen=node_fen,
                move_uci=None,
                move_san=None,
                eval_white=None,
                result=result_str,
                node_type="TERMINAL",
                depth=max_depth - depth,
            )

        # ---- Level 1: Syzygy tablebases ----
        tb_result = await self._tb.probe(board)
        if tb_result is not None:
            self._metrics.tb_hits += 1
            # TB result is relative to side to move.  At an OR-node White moves.
            is_win = tb_result == NodeResult.WIN
            result_str = tb_result.name
            return is_win, ProofNode(
                fen=node_fen,
                move_uci=None,
                move_san=None,
                eval_white=None,
                result=result_str,
                node_type="TB",
                depth=max_depth - depth,
            )

        # ---- Level 2: transposition table ----
        cached = self._tt.get(board)
        if cached == NodeState.WIN:
            self._metrics.tt_hits += 1
            return True, ProofNode(
                fen=node_fen, move_uci=None, move_san=None,
                eval_white=None, result="WIN", node_type="TT_CACHE",
                depth=max_depth - depth,
            )
        if cached in (NodeState.DRAW, NodeState.LOSS, NodeState.FAILED):
            self._metrics.tt_hits += 1
            return False, None
        if cached == NodeState.IN_PROGRESS:
            # Cycle detected — treat as draw (not a forced win for White)
            return False, None

        # ---- Depth limit ----
        if depth <= 0:
            return False, None

        # ---- Mark as in-progress (cycle guard) ----
        self._tt.put(board, NodeState.IN_PROGRESS)

        # ---- Level 3: Stockfish candidate move generation ----
        candidates: list[ScoredMove] = await self._pool.get_top_moves(
            board,
            depth=self._cfg.or_depth,
            multipv=max(20, len(list(board.legal_moves))),
            min_eval=self._cfg.min_eval,
        )

        if self._cfg.max_candidates > 0:
            candidates = candidates[: self._cfg.max_candidates]

        if not candidates:
            logger.debug("OR-node: no candidates above threshold at %s", board.epd())
            self._tt.put(board, NodeState.FAILED)
            return False, None

        logger.debug(
            "OR-node depth=%d | %d candidates | top=%.2f",
            depth,
            len(candidates),
            candidates[0].eval_white,
        )

        # ---- Iterate candidates: White needs ONE winning move ----
        for sc in candidates:
            child_board = board.copy()
            try:
                san = board.san(sc.move)
            except Exception:
                san = sc.move.uci()
            child_board.push(sc.move)

            won, subtree = await self._solve_and(child_board, depth - 1, max_depth)
            if won:
                self._tt.put(board, NodeState.WIN)
                proof = ProofNode(
                    fen=node_fen,
                    move_uci=sc.move.uci(),
                    move_san=san,
                    eval_white=sc.eval_white,
                    result="WIN",
                    node_type="OR",
                    depth=max_depth - depth,
                    children=[subtree] if subtree else [],
                )
                return True, proof

        # ---- No winning move found at this depth ----
        self._tt.clear_in_progress(board)
        self._tt.put(board, NodeState.FAILED)
        return False, None

    # ------------------------------------------------------------------
    # AND-node (Black's turn — ALL Black responses must lose)
    # ------------------------------------------------------------------

    async def _solve_and(
        self,
        board: chess.Board,
        depth: int,
        max_depth: int,
    ) -> tuple[bool, Optional[ProofNode]]:
        """
        Black AND-node: return True (WIN for White) only if every legal
        Black move eventually leads to a proven White win.
        """
        self._metrics.nodes_expanded += 1
        if self._progress_cb:
            await self._progress_cb(self._metrics)

        node_fen = board.fen()

        # ---- Level 0: terminal checks ----
        terminal = self._check_terminal(board)
        if terminal is not None:
            # At an AND-node, White wins iff Black just got mated.
            # If terminal is WIN (side-to-move = Black wins), that means Black wins → False.
            # If LOSS (Black loses = White wins) → True.
            is_white_win = terminal == NodeResult.LOSS
            result_str = terminal.name
            return is_white_win, ProofNode(
                fen=node_fen,
                move_uci=None,
                move_san=None,
                eval_white=None,
                result=result_str,
                node_type="TERMINAL",
                depth=max_depth - depth,
            )

        # ---- Level 1: Syzygy tablebases ----
        tb_result = await self._tb.probe(board)
        if tb_result is not None:
            self._metrics.tb_hits += 1
            # TB result relative to side to move (Black here).
            # White wins iff Black loses.
            is_white_win = tb_result == NodeResult.LOSS
            return is_white_win, ProofNode(
                fen=node_fen, move_uci=None, move_san=None,
                eval_white=None, result=tb_result.name, node_type="TB",
                depth=max_depth - depth,
            )

        # ---- Level 2: transposition table ----
        cached = self._tt.get(board)
        if cached == NodeState.WIN:
            self._metrics.tt_hits += 1
            return True, ProofNode(
                fen=node_fen, move_uci=None, move_san=None,
                eval_white=None, result="WIN", node_type="TT_CACHE",
                depth=max_depth - depth,
            )
        if cached in (NodeState.DRAW, NodeState.LOSS, NodeState.FAILED):
            self._metrics.tt_hits += 1
            return False, None
        if cached == NodeState.IN_PROGRESS:
            return False, None

        # ---- Depth limit ----
        if depth <= 0:
            return False, None

        # ---- Collect and order Black moves ----
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            # No legal moves for Black: stalemate (already caught above, but guard)
            return False, None

        # Quick-evaluate all Black responses in parallel
        child_boards = []
        for move in legal_moves:
            cb = board.copy()
            cb.push(move)
            child_boards.append(cb)

        evals: list[float] = await self._pool.evaluate_batch(
            child_boards, depth=self._cfg.and_depth
        )

        # Pair moves with evals and sort ascending (hardest Black defenses first)
        move_evals = sorted(zip(legal_moves, evals), key=lambda x: x[1])

        logger.debug(
            "AND-node depth=%d | %d Black moves | worst_for_white=%.2f",
            depth,
            len(move_evals),
            move_evals[0][1] if move_evals else 0.0,
        )

        # ---- Iterate all Black responses ----
        self._tt.put(board, NodeState.IN_PROGRESS)
        child_proof_nodes: list[ProofNode] = []

        for move, eval_white in move_evals:
            # SF filter: if Stockfish already sees Black as holding (eval ≤ 0),
            # White's strategy fails — prune immediately.
            if eval_white <= 0.0:
                self._metrics.pruned_by_eval += 1
                logger.debug(
                    "AND-node: pruned Black move %s (eval=%.2f ≤ 0)",
                    move.uci(),
                    eval_white,
                )
                self._tt.clear_in_progress(board)
                self._tt.put(board, NodeState.FAILED)
                return False, None

            child_board = board.copy()
            try:
                san = board.san(move)
            except Exception:
                san = move.uci()
            child_board.push(move)

            won, subtree = await self._solve_or(child_board, depth - 1, max_depth)
            if not won:
                # Black found a surviving line — White's strategy fails here
                self._tt.clear_in_progress(board)
                self._tt.put(board, NodeState.FAILED)
                return False, None

            if subtree:
                child_proof_nodes.append(
                    ProofNode(
                        fen=board.fen(),
                        move_uci=move.uci(),
                        move_san=san,
                        eval_white=eval_white,
                        result="WIN",
                        node_type="AND_BRANCH",
                        depth=max_depth - depth,
                        children=[subtree],
                    )
                )

        # ---- Every Black response was refuted → White wins ----
        self._tt.put(board, NodeState.WIN)
        and_node = ProofNode(
            fen=node_fen,
            move_uci=None,
            move_san=None,
            eval_white=None,
            result="WIN",
            node_type="AND",
            depth=max_depth - depth,
            children=child_proof_nodes,
        )
        return True, and_node

    # ------------------------------------------------------------------
    # Terminal detection helper
    # ------------------------------------------------------------------

    @staticmethod
    def _check_terminal(board: chess.Board) -> Optional[NodeResult]:
        """
        Check native terminal conditions.

        Returns a ``NodeResult`` relative to the **side to move** (i.e. the
        player whose turn it is at this node).
        """
        if board.is_checkmate():
            return NodeResult.LOSS   # side to move is checkmated → loses
        if board.is_stalemate():
            return NodeResult.DRAW
        if board.is_insufficient_material():
            return NodeResult.DRAW
        if board.is_seventyfive_moves():
            return NodeResult.DRAW
        if board.is_fivefold_repetition():
            return NodeResult.DRAW
        # Claimable draws (50-move and threefold) — we treat them as draws
        if board.can_claim_fifty_moves():
            return NodeResult.DRAW
        if board.can_claim_threefold_repetition():
            return NodeResult.DRAW
        return None


# ---------------------------------------------------------------------------
# JSON export helper
# ---------------------------------------------------------------------------

def export_proof_tree(root: ProofNode, output_path: str) -> None:
    """Serialise the proof tree to a JSON file."""
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(root.to_dict(), fh, indent=2, ensure_ascii=False)
    logger.info("Proof tree exported to: %s", output_path)
