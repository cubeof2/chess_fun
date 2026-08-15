"""
tablebase_manager.py
====================
Unified interface for querying Syzygy endgame tablebases.

Resolution order:
  1. Local Syzygy files via ``chess.syzygy`` (sub-millisecond, preferred)
  2. Lichess Tablebase REST API (https://tablebase.lichess.ovh/standard) as
     async HTTP fallback when no local files are available or the position
     material is not covered locally.

Returns a ``NodeResult`` for any position with ≤ 7 pieces.  Returns ``None``
for positions with more pieces (lookup deferred to the engine oracle).
"""

from __future__ import annotations

import asyncio
import logging
from enum import IntEnum
from typing import Optional

import aiohttp
import chess
import chess.syzygy

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result enum shared across all modules
# ---------------------------------------------------------------------------

class NodeResult(IntEnum):
    """Outcome of a position from the perspective of the side to move."""

    LOSS = -1   # current side is losing with best play
    DRAW = 0    # forced draw with best play from both sides
    WIN = 1     # current side wins with best play
    UNKNOWN = 2 # tablebase not available / too many pieces


# Lichess API endpoint
_LICHESS_TB_URL = "https://tablebase.lichess.ovh/standard"
_MAX_TB_PIECES = 7


class TablebaseManager:
    """
    Manages Syzygy tablebase probes, with an automatic online fallback.

    Parameters
    ----------
    local_path:
        Directory (or colon-separated list of directories) containing
        ``*.rtbw`` / ``*.rtbz`` Syzygy files.  Pass ``None`` to skip
        local probing entirely.
    use_api_fallback:
        If ``True`` (default) and local probing fails or is unavailable,
        query the Lichess API.
    request_timeout:
        Seconds to wait for a Lichess API response before giving up.
    """

    def __init__(
        self,
        local_path: Optional[str] = None,
        use_api_fallback: bool = True,
        request_timeout: float = 5.0,
    ) -> None:
        self._local_path = local_path
        self._use_api_fallback = use_api_fallback
        self._timeout = aiohttp.ClientTimeout(total=request_timeout)
        self._tablebase: Optional[chess.syzygy.Tablebase] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._api_lock = asyncio.Lock()   # rate-limit concurrent API calls
        self._stats = {"local_hits": 0, "api_hits": 0, "misses": 0}

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open local Syzygy tablebases (if a path was provided)."""
        if self._local_path:
            try:
                self._tablebase = chess.syzygy.open_tablebase(self._local_path)
                logger.info("Opened Syzygy tablebases at: %s", self._local_path)
            except Exception as exc:
                logger.warning(
                    "Could not open Syzygy tablebases at '%s': %s — falling back to API.",
                    self._local_path,
                    exc,
                )
                self._tablebase = None

    async def open_async(self) -> None:
        """Open local tablebases and create the aiohttp session."""
        self.open()
        if self._use_api_fallback:
            self._session = aiohttp.ClientSession(timeout=self._timeout)

    async def close(self) -> None:
        """Release all resources."""
        if self._tablebase:
            self._tablebase.close()
            self._tablebase = None
        if self._session:
            await self._session.close()
            self._session = None

    async def __aenter__(self) -> "TablebaseManager":
        await self.open_async()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Public probe interface
    # ------------------------------------------------------------------

    async def probe(self, board: chess.Board) -> Optional[NodeResult]:
        """
        Probe the position for an exact WDL result.

        Returns
        -------
        NodeResult | None
            ``None`` if the position has more than ``_MAX_TB_PIECES`` pieces
            or the result could not be determined.
        """
        piece_count = chess.popcount(board.occupied)
        if piece_count > _MAX_TB_PIECES:
            return None

        # --- Level 1: local Syzygy files ---
        if self._tablebase is not None:
            result = self._probe_local(board)
            if result is not None:
                self._stats["local_hits"] += 1
                return result

        # --- Level 2: Lichess API ---
        if self._use_api_fallback and self._session is not None:
            result = await self._probe_api(board)
            if result is not None:
                self._stats["api_hits"] += 1
                return result

        self._stats["misses"] += 1
        return None

    def probe_sync(self, board: chess.Board) -> Optional[NodeResult]:
        """
        Synchronous local-only probe (no API fallback).
        Useful for quick checks inside non-async code paths.
        """
        piece_count = chess.popcount(board.occupied)
        if piece_count > _MAX_TB_PIECES or self._tablebase is None:
            return None
        return self._probe_local(board)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _probe_local(self, board: chess.Board) -> Optional[NodeResult]:
        """Probe WDL from local Syzygy files; returns None on any error."""
        assert self._tablebase is not None
        try:
            # probe_wdl returns relative to the *side to move*:
            #   2 = win, 1 = maybe win, 0 = draw, -1 = maybe loss, -2 = loss
            wdl = self._tablebase.probe_wdl(board)
            return _wdl_to_result(wdl)
        except chess.syzygy.MissingTableError:
            logger.debug("Local tablebase missing for material: %s", board.epd())
            return None
        except Exception as exc:
            logger.debug("Local probe error: %s", exc)
            return None

    async def _probe_api(self, board: chess.Board) -> Optional[NodeResult]:
        """Query the Lichess Syzygy API for a WDL result."""
        fen = board.fen()
        async with self._api_lock:
            try:
                assert self._session is not None
                async with self._session.get(
                    _LICHESS_TB_URL, params={"fen": fen}
                ) as resp:
                    if resp.status != 200:
                        logger.debug("Lichess API returned %d for FEN: %s", resp.status, fen)
                        return None
                    data = await resp.json()
                    category: str = data.get("category", "unknown")
                    return _lichess_category_to_result(category)
            except asyncio.TimeoutError:
                logger.debug("Lichess API timeout for FEN: %s", fen)
                return None
            except Exception as exc:
                logger.debug("Lichess API error: %s", exc)
                return None

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, int]:
        """Return a snapshot of probe statistics."""
        return dict(self._stats)


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------

def _wdl_to_result(wdl: int) -> NodeResult:
    """
    Map a Syzygy WDL integer to a ``NodeResult``.

    Syzygy convention (relative to side to move):
      +2 → decisive win (or win even ignoring 50-move rule)
      +1 → win but maybe draw under strict 50-move rule (we still treat as WIN)
       0 → draw
      -1 → loss (maybe draw under 50-move rule, but we treat conservatively)
      -2 → decisive loss
    """
    if wdl > 0:
        return NodeResult.WIN
    elif wdl < 0:
        return NodeResult.LOSS
    else:
        return NodeResult.DRAW


def _lichess_category_to_result(category: str) -> Optional[NodeResult]:
    """
    Map a Lichess API ``category`` string to a ``NodeResult``.

    Lichess categories (relative to side to move):
      win, cursed-win  → WIN
      draw, stalemate  → DRAW
      blessed-loss, loss → LOSS
    """
    cat = category.lower()
    if cat in ("win", "cursed-win"):
        return NodeResult.WIN
    elif cat in ("draw", "stalemate", "insufficient-material"):
        return NodeResult.DRAW
    elif cat in ("loss", "blessed-loss"):
        return NodeResult.LOSS
    else:
        return None
