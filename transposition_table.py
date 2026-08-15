"""
transposition_table.py
======================
Zobrist-hash / EPD-keyed DAG cache for the AND/OR proof-tree solver.

The cache stores proven states for positions so that the solver never
re-expands a subtree it has already resolved (or confirmed as failed at
the current depth).

State lifecycle
---------------
  IN_PROGRESS → set before recursion to detect cycles (draw-by-repetition
                guard at the solver level).  Cleared on backtrack.
  WIN         → proven: from this position, the side to move (White at an
                OR-node, Black at an AND-node) has a forced win.
  DRAW        → proven forced draw.
  LOSS        → proven: the side to move loses with best play.
  FAILED      → solver could not prove a win at the current search depth.
                May be retried at a greater depth (iterative deepening).

Backends
--------
  memory  (default) – plain Python dict, fastest, not persistent.
  sqlite            – SQLite database, survives process restarts.

Thread safety
-------------
  Both backends use a threading.Lock around mutations.  This is safe for
  asyncio (single-threaded event loop) and for any auxiliary threads that
  might call ``get``/``put`` concurrently.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from enum import IntEnum, auto
from pathlib import Path
from typing import Optional

import chess

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# NodeState enum
# ---------------------------------------------------------------------------

class NodeState(IntEnum):
    """Cached result for a board position."""

    IN_PROGRESS = auto()   # currently being expanded (cycle guard)
    WIN = auto()           # proven win for the side to move at this node
    DRAW = auto()          # proven draw
    LOSS = auto()          # proven loss for the side to move
    FAILED = auto()        # solver could not prove a win at the current depth


_STATE_TO_STR: dict[NodeState, str] = {
    NodeState.IN_PROGRESS: "IN_PROGRESS",
    NodeState.WIN:         "WIN",
    NodeState.DRAW:        "DRAW",
    NodeState.LOSS:        "LOSS",
    NodeState.FAILED:      "FAILED",
}

_STR_TO_STATE: dict[str, NodeState] = {v: k for k, v in _STATE_TO_STR.items()}


# ---------------------------------------------------------------------------
# Key derivation
# ---------------------------------------------------------------------------

def _board_key(board: chess.Board) -> str:
    """
    Derive a cache key from the board.

    We use ``board.epd()`` which encodes:
      - piece placement
      - side to move
      - castling rights
      - en-passant square (if applicable)

    Crucially, it *omits* the half-move clock and full-move number, so
    transpositions reached by different move sequences hash to the same key.
    """
    return board.epd()


# ---------------------------------------------------------------------------
# TranspositionTable
# ---------------------------------------------------------------------------

class TranspositionTable:
    """
    AND/OR proof-tree cache keyed by board EPD strings.

    Parameters
    ----------
    backend:
        ``'memory'`` (default) or ``'sqlite'``.
    db_path:
        Path for the SQLite file.  Required when ``backend='sqlite'``.
        If the file already exists its contents are reused, enabling
        search continuation across restarts.
    """

    def __init__(
        self,
        backend: str = "memory",
        db_path: Optional[str] = None,
    ) -> None:
        self._backend = backend
        self._lock = threading.Lock()

        if backend == "memory":
            self._store: dict[str, NodeState] = {}
            self._conn: Optional[sqlite3.Connection] = None
        elif backend == "sqlite":
            if db_path is None:
                raise ValueError("db_path is required when backend='sqlite'")
            self._store = {}          # in-memory write-through cache
            self._conn = self._init_sqlite(db_path)
            self._load_from_sqlite()
        else:
            raise ValueError(f"Unknown backend: '{backend}'. Choose 'memory' or 'sqlite'.")

        logger.info(
            "TranspositionTable initialised (backend=%s, preloaded=%d entries).",
            backend,
            len(self._store),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, board: chess.Board) -> Optional[NodeState]:
        """Return the cached state for this board, or ``None`` if unknown."""
        key = _board_key(board)
        with self._lock:
            return self._store.get(key)

    def put(self, board: chess.Board, state: NodeState) -> None:
        """
        Store a state for this board position.

        ``FAILED`` entries do **not** overwrite proven ``WIN``/``DRAW``/
        ``LOSS`` entries (a shallower search cannot un-prove a result found
        at greater depth).
        """
        key = _board_key(board)
        with self._lock:
            existing = self._store.get(key)
            if existing in (NodeState.WIN, NodeState.DRAW, NodeState.LOSS):
                # Never downgrade a proven result
                return
            self._store[key] = state
            if self._conn is not None:
                self._sqlite_upsert(key, state)

    def clear_in_progress(self, board: chess.Board) -> None:
        """
        Remove an ``IN_PROGRESS`` marker (called on backtrack).

        If the state has already been upgraded (e.g., to WIN), this is a
        no-op so the upgrade is preserved.
        """
        key = _board_key(board)
        with self._lock:
            if self._store.get(key) == NodeState.IN_PROGRESS:
                del self._store[key]
                if self._conn is not None:
                    self._sqlite_delete(key)

    def size(self) -> int:
        """Return the number of cached positions."""
        with self._lock:
            return len(self._store)

    def stats(self) -> dict[str, int]:
        """Return per-state counts."""
        with self._lock:
            counts: dict[str, int] = {s: 0 for s in _STATE_TO_STR.values()}
            for state in self._store.values():
                counts[_STATE_TO_STR[state]] += 1
            return counts

    def close(self) -> None:
        """Flush and close the SQLite connection (no-op for memory backend)."""
        if self._conn is not None:
            with self._lock:
                self._conn.commit()
                self._conn.close()
                self._conn = None

    # ------------------------------------------------------------------
    # SQLite helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _init_sqlite(db_path: str) -> sqlite3.Connection:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transpositions (
                epd   TEXT PRIMARY KEY,
                state TEXT NOT NULL
            )
            """
        )
        conn.commit()
        logger.info("SQLite transposition table opened at: %s", db_path)
        return conn

    def _load_from_sqlite(self) -> None:
        """Pre-load all persisted entries into the in-memory write-through cache."""
        assert self._conn is not None
        cursor = self._conn.execute("SELECT epd, state FROM transpositions")
        for row in cursor:
            epd, state_str = row
            state = _STR_TO_STATE.get(state_str)
            if state is not None and state not in (NodeState.IN_PROGRESS,):
                self._store[epd] = state
        logger.info("Loaded %d entries from SQLite.", len(self._store))

    def _sqlite_upsert(self, key: str, state: NodeState) -> None:
        assert self._conn is not None
        self._conn.execute(
            "INSERT OR REPLACE INTO transpositions (epd, state) VALUES (?, ?)",
            (key, _STATE_TO_STR[state]),
        )
        # Commit periodically rather than per-write for performance
        if len(self._store) % 500 == 0:
            self._conn.commit()

    def _sqlite_delete(self, key: str) -> None:
        assert self._conn is not None
        self._conn.execute("DELETE FROM transpositions WHERE epd = ?", (key,))
