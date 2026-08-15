"""
engine_oracle.py
================
Async Stockfish wrapper providing candidate-move generation and position
evaluation for the AND/OR proof-tree search.

Design highlights
-----------------
* ``EnginePool`` maintains a fixed number of persistent ``chess.engine``
  async processes.  Each evaluation request acquires one engine from the
  pool using an ``asyncio.Queue``, runs the analysis, then returns it.
* Mate scores are normalised to ±``MATE_SCORE`` (default 999.0 pawns).
* All scores are from **White's perspective** regardless of which side is
  to move (positive = White is better).
* ``ScoredMove`` bundles a UCI move with its centipawn evaluation for easy
  move ordering in the solver.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

import chess
import chess.engine

logger = logging.getLogger(__name__)

# Numeric value used to represent a forced mate (in either direction)
MATE_SCORE: float = 999.0


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(order=True)
class ScoredMove:
    """A legal move paired with its Stockfish evaluation (from White's POV)."""

    eval_white: float = field(compare=True)  # centipawns / 100, White's POV
    move: chess.Move = field(compare=False)
    pv: list[chess.Move] = field(default_factory=list, compare=False, repr=False)

    def __repr__(self) -> str:  # pragma: no cover
        sign = "+" if self.eval_white >= 0 else ""
        return f"ScoredMove({self.move.uci()} {sign}{self.eval_white:.2f})"


# ---------------------------------------------------------------------------
# EnginePool
# ---------------------------------------------------------------------------

class EnginePool:
    """
    A pool of persistent async Stockfish engine processes.

    Parameters
    ----------
    sf_path:
        Filesystem path to the Stockfish binary.
    pool_size:
        Number of engine processes to keep alive simultaneously.
    threads_per_engine:
        UCI ``Threads`` option forwarded to each engine instance.
    hash_mb:
        UCI ``Hash`` option (transposition table size) per engine, in MiB.
    """

    def __init__(
        self,
        sf_path: str,
        pool_size: int = 4,
        threads_per_engine: int = 1,
        hash_mb: int = 64,
    ) -> None:
        self._sf_path = sf_path
        self._pool_size = pool_size
        self._threads = threads_per_engine
        self._hash_mb = hash_mb
        self._queue: asyncio.Queue[chess.engine.Protocol] = asyncio.Queue()
        self._engines: list[chess.engine.Protocol] = []
        self._opened = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def open(self) -> None:
        """Spawn all engine processes and pre-configure them."""
        if self._opened:
            return
        logger.info(
            "Opening engine pool: %d × Stockfish (%s)", self._pool_size, self._sf_path
        )
        for _ in range(self._pool_size):
            try:
                _, engine = await chess.engine.popen_uci(self._sf_path)
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"Stockfish binary not found at '{self._sf_path}'. "
                    "Please supply --stockfish with a valid path."
                ) from exc
            await engine.configure(
                {"Threads": self._threads, "Hash": self._hash_mb}
            )
            self._engines.append(engine)
            await self._queue.put(engine)
        self._opened = True
        logger.info("Engine pool ready (%d engines).", self._pool_size)

    async def close(self) -> None:
        """Gracefully quit all engine processes."""
        for engine in self._engines:
            try:
                await engine.quit()
            except Exception:
                pass
        self._engines.clear()
        self._opened = False
        logger.info("Engine pool closed.")

    async def __aenter__(self) -> "EnginePool":
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Public evaluation API
    # ------------------------------------------------------------------

    async def get_top_moves(
        self,
        board: chess.Board,
        *,
        depth: int = 12,
        multipv: int = 50,
        min_eval: float = 0.05,
    ) -> list[ScoredMove]:
        """
        Return White candidate moves that pass the evaluation threshold.

        Only legal moves for the current side are returned.  Results are
        sorted in **descending** evaluation order (best White move first).

        Parameters
        ----------
        board:
            Position to analyse.
        depth:
            Engine search depth.
        multipv:
            Maximum number of principal variations to request.
        min_eval:
            Minimum evaluation (from White's POV, in pawns) for a move to
            be included.  Moves with eval ≤ ``min_eval`` are filtered out.
        """
        engine = await self._acquire()
        try:
            # engine.analyse() with multipv returns a list of InfoDicts,
            # one per PV line, each containing "score" and "pv".
            info_list: list[chess.engine.InfoDict] = await engine.analyse(
                board,
                chess.engine.Limit(depth=depth),
                multipv=multipv,
            )
            # Normalise to list (single-PV mode returns a single dict)
            if isinstance(info_list, dict):
                info_list = [info_list]
        finally:
            await self._release(engine)

        scored: list[ScoredMove] = []
        seen_moves: set[chess.Move] = set()
        for info in info_list:
            pv = info.get("pv") or []
            if not pv:
                continue
            move = pv[0]
            if move in seen_moves:
                continue
            seen_moves.add(move)
            score = _score_to_float(info["score"], board.turn)
            if score > min_eval:
                scored.append(ScoredMove(eval_white=score, move=move, pv=list(pv)))

        scored.sort(key=lambda s: s.eval_white, reverse=True)
        return scored

    async def evaluate_position(
        self,
        board: chess.Board,
        *,
        depth: int = 10,
    ) -> float:
        """
        Return a single centipawn evaluation from **White's perspective**.

        A positive value means White is ahead; negative means Black is ahead.
        Mate scores are mapped to ±``MATE_SCORE``.
        """
        engine = await self._acquire()
        try:
            info = await engine.analyse(board, chess.engine.Limit(depth=depth))
        finally:
            await self._release(engine)
        score_obj = info.get("score")
        if score_obj is None:
            return 0.0
        return _score_to_float(score_obj, board.turn)

    async def evaluate_batch(
        self,
        boards: Sequence[chess.Board],
        *,
        depth: int = 10,
    ) -> list[float]:
        """
        Evaluate multiple positions concurrently using all available engines.

        Returns a list of floats (White's POV) in the same order as ``boards``.
        """
        tasks = [self.evaluate_position(b, depth=depth) for b in boards]
        return list(await asyncio.gather(*tasks))

    async def evaluate_move(
        self,
        board: chess.Board,
        move: chess.Move,
        *,
        depth: int = 10,
    ) -> float:
        """
        Push ``move`` on ``board`` and evaluate the resulting position from
        **White's perspective**.
        """
        child = board.copy()
        child.push(move)
        return await self.evaluate_position(child, depth=depth)

    # ------------------------------------------------------------------
    # Pool mechanics
    # ------------------------------------------------------------------

    async def _acquire(self) -> chess.engine.Protocol:
        """Block until an engine is free, then return it."""
        return await self._queue.get()

    async def _release(self, engine: chess.engine.Protocol) -> None:
        """Return an engine to the pool."""
        await self._queue.put(engine)


# ---------------------------------------------------------------------------
# Score normalisation helpers
# ---------------------------------------------------------------------------

def _score_to_float(score: chess.engine.PovScore, turn: chess.Color) -> float:
    """
    Convert a ``PovScore`` to a float from **White's perspective**.

    Parameters
    ----------
    score:
        The raw score returned by ``chess.engine.analyse``.
    turn:
        ``board.turn`` — whose turn it was when the analysis was run.
        This is used to flip the POV correctly.
    """
    # Resolve relative to White
    white_score = score.white()
    if white_score.is_mate():
        mate_in = white_score.mate()
        # Positive mate_in → White mates; negative → Black mates
        return MATE_SCORE if (mate_in is not None and mate_in > 0) else -MATE_SCORE
    cp = white_score.score()
    return (cp / 100.0) if cp is not None else 0.0
