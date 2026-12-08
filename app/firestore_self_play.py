"""Firestore persistence for self-play game results."""

import hashlib
import json
import os


def _client():
    from google.cloud import firestore

    options = {"project": os.getenv("GOOGLE_CLOUD_PROJECT") or None}
    database = os.getenv("FIRESTORE_DATABASE")
    if database:
        options["database"] = database
    return firestore.Client(**options)


def _key(run_id: str, index: int) -> str:
    identity = json.dumps([str(run_id), int(index)], ensure_ascii=False)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def save_self_play_games(rows: list[dict]) -> None:
    collection = _client().collection("self_play_games")
    for row in rows:
        collection.document(_key(row["run_id"], row["index"])).set(row)


def load_self_play_games(limit: int | None = 50) -> list[dict]:
    if limit is not None and limit <= 0:
        return []
    rows = [snapshot.to_dict() for snapshot in _client().collection("self_play_games").stream()]
    rows.sort(key=lambda row: (row.get("played_at") or "", str(row.get("run_id") or ""), int(row.get("index", 0))))
    return rows if limit is None else rows[-limit:]


def load_self_play_game(run_id: str, index: int) -> dict | None:
    snapshot = _client().collection("self_play_games").document(_key(run_id, index)).get()
    return snapshot.to_dict() if snapshot.exists else None