import time
from dataclasses import dataclass
from io import StringIO
from typing import List
from urllib.parse import urlparse

import chess.pgn
import requests


MAX_GAMES = 10_000


def _games(pgn_text: str):
    stream = StringIO(pgn_text)
    games = []
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        if game.errors:
            raise ValueError(f"Invalid PGN: {game.errors[0]}")
        serialized = str(game)
        identity = ("pgn", serialized)
        for header in ("Link", "Site"):
            url = game.headers.get(header, "").strip().rstrip("/")
            parsed = urlparse(url)
            if parsed.scheme in ("http", "https") and parsed.netloc and parsed.path.strip("/"):
                identity = ("url", url.lower())
                break
        date = game.headers.get("UTCDate", game.headers.get("Date", ""))
        timestamp = game.headers.get("UTCTime", game.headers.get("Time", ""))
        games.append((identity, date, timestamp, serialized))
    if pgn_text.strip() and not games:
        raise ValueError("Invalid PGN: no games found")
    return games


def _merge(games):
    unique = {}
    for game in games:
        unique.setdefault(game[0], game)
    ordered = list(unique.values())
    # Missing dates retain their original order rather than inventing a timestamp.
    if all("?" not in game[1] and game[1] for game in ordered):
        ordered.sort(key=lambda game: (game[1], game[2]))
    return ordered[-MAX_GAMES:]


def limit_pgn(pgn_text: str) -> str:
    """Deduplicate and retain at most the newest 10,000 cached games offline."""
    return "\n\n".join(game[3] for game in _merge(_games(pgn_text)))


@dataclass
class ChessComArchive:
    username: str
    archives: List[str]


class ChessComClient:
    """Small Chess.com public API client."""

    def __init__(self, user_agent: str = "MarcusLionChessAnalyser/0.1"):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

    def get_archives(self, username: str) -> ChessComArchive:
        url = f"https://api.chess.com/pub/player/{username}/games/archives"
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        payload = response.json()
        return ChessComArchive(username=username, archives=payload.get("archives", []))

    def fetch_all_pgn(self, username: str, sleep_seconds: float = 0.15, existing_pgn: str = "") -> str:
        """Fetch recent archives until the cache overlaps, then merge and cap it."""
        existing = _games(existing_pgn)
        existing_ids = {game[0] for game in existing}
        archive = self.get_archives(username)
        recent = []
        recent_ids = set()

        for archive_url in reversed(archive.archives):
            pgn_url = archive_url + "/pgn"
            response = self.session.get(pgn_url, timeout=60)
            response.raise_for_status()
            games = _games(response.text)
            recent.insert(0, games)
            recent_ids.update(game[0] for game in games)
            time.sleep(sleep_seconds)
            if len(existing_ids | recent_ids) >= MAX_GAMES and (
                not existing_ids or existing_ids.intersection(recent_ids) or len(recent_ids) >= MAX_GAMES
            ):
                break

        merged = _merge(existing + [game for chunk in recent for game in chunk])
        return "\n\n".join(game[3] for game in merged)
