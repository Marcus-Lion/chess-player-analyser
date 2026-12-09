"""Versioned, stateless chess engine API."""
import random
import threading

import chess
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.games import _terminal_aware_evaluate, choose_engine_move

router = APIRouter(prefix="/api/v1", tags=["Chess API"])
_search_slot = threading.BoundedSemaphore(1)


class Position(BaseModel):
    fen: str = Field(default=chess.STARTING_FEN, max_length=256)
    moves: list[str] = Field(default_factory=list, max_length=512)


class Search(Position):
    depth: int = Field(default=3, ge=1, le=3)
    seed: int = Field(default=0, ge=0, le=2**63-1)


def board_from(position: Position) -> chess.Board:
    try:
        board = chess.Board(position.fen)
        if not board.is_valid():
            raise ValueError("Invalid chess position")
        for move in position.moves:
            board.push_uci(move)
        return board
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/position")
def position(request: Position):
    board = board_from(request)
    outcome = board.outcome()
    return {"fen": board.fen(), "turn": "white" if board.turn else "black",
            "check": board.is_check(), "result": outcome.result() if outcome else None,
            "legal_moves": [] if outcome else [
                {"uci": move.uci(), "san": board.san(move)} for move in board.legal_moves]}


@router.post("/evaluate")
def evaluate(request: Position):
    board = board_from(request)
    outcome = board.outcome()
    score = 0.0 if outcome and outcome.winner is None else _terminal_aware_evaluate(board)
    return {"fen": board.fen(), "score": score, "perspective": "white",
            "units": "engine_score"}


@router.post("/best-move")
def best_move(request: Search):
    board = board_from(request)
    if board.is_game_over():
        raise HTTPException(status_code=409, detail="Game is over")
    if not _search_slot.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Engine busy", headers={"Retry-After": "1"})
    try:
        counter = [0]
        move, score = choose_engine_move(board, rng=random.Random(request.seed),
                                         depth=request.depth, eval_counter=counter)
        san = board.san(move)
        board.push(move)
        return {"uci": move.uci(), "san": san, "score": score,
                "depth": request.depth, "evaluations": counter[0], "fen": board.fen()}
    finally:
        _search_slot.release()
