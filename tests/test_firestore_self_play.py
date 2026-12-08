import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import firestore_self_play, self_play


class Snapshot:
    def __init__(self, value):
        self.value = value
        self.exists = value is not None

    def to_dict(self):
        return dict(self.value)


class Document:
    def __init__(self, rows, key):
        self.rows, self.key = rows, key

    def set(self, value):
        self.rows[self.key] = dict(value)

    def get(self):
        return Snapshot(self.rows.get(self.key))


class Collection:
    def __init__(self):
        self.rows = {}

    def document(self, key):
        return Document(self.rows, key)

    def stream(self):
        return [Snapshot(row) for row in self.rows.values()]


class Client:
    def __init__(self):
        self.results = Collection()

    def collection(self, name):
        assert name == "self_play_games"
        return self.results


class FirestoreSelfPlayTests(unittest.TestCase):
    def test_upsert_round_trip_and_order(self):
        client = Client()
        rows = [
            {"run_id": "a/b", "index": 2, "played_at": "2025-02", "white_weights": {"x": 1}},
            {"run_id": "a/b", "index": 1, "played_at": "2025-01", "turn_durations_seconds": [1.0]},
        ]
        with patch.object(firestore_self_play, "_client", return_value=client):
            firestore_self_play.save_self_play_games(rows)
            firestore_self_play.save_self_play_games([dict(rows[0], result="1-0")])
            self.assertEqual(len(client.results.rows), 2)
            self.assertEqual(firestore_self_play.load_self_play_games(1)[0]["result"], "1-0")
            self.assertEqual(firestore_self_play.load_self_play_games(None)[0], rows[1])
            self.assertEqual(firestore_self_play.load_self_play_game("a/b", 2)["white_weights"], {"x": 1})
            self.assertIsNone(firestore_self_play.load_self_play_game("missing", 1))
            self.assertEqual(firestore_self_play.load_self_play_games(0), [])

    def test_self_play_uses_firestore_and_normalizes(self):
        client = Client()
        game = self_play.SelfPlayGame(1, "1-0", "mate", 10, "pgn", "fen", 1.0, run_id="r")
        with patch.dict(os.environ, {"FIRESTORE_ENABLED": "true", "NEO4J_ENABLED": "false"}), \
             patch.object(firestore_self_play, "_client", return_value=client):
            self_play.save_self_play_results([game])
            row = self_play.load_self_play_result("r", 1)
            self.assertEqual(row["pgn"], "pgn")
            self.assertEqual(row["plies"], 10)
            self.assertEqual(len(self_play.load_self_play_results(None)), 1)

    def test_firestore_failure_falls_back_to_local(self):
        game = self_play.SelfPlayGame(1, "1-0", "mate", 10, "pgn", "fen", 1.0, run_id="r")
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(self_play, "LOCAL_SELF_PLAY_RESULTS", Path(tmp) / "results.json"), \
             patch.dict(os.environ, {"FIRESTORE_ENABLED": "true", "NEO4J_ENABLED": "false"}), \
             patch.object(firestore_self_play, "_client", side_effect=RuntimeError("offline")):
            self_play.save_self_play_results([game])
            self.assertEqual(self_play.load_self_play_result("r", 1)["pgn"], "pgn")
            self.assertEqual(len(self_play.load_self_play_results(None)), 1)

    def test_firestore_precedes_neo4j_and_missing_result_is_authoritative(self):
        client = Client()
        with patch.dict(os.environ, {"FIRESTORE_ENABLED": "yes", "NEO4J_ENABLED": "true"}), \
             patch.object(firestore_self_play, "_client", return_value=client), \
             patch.object(self_play, "Neo4jStore") as neo4j:
            self.assertIsNone(self_play.load_self_play_result("missing", 1))
            self.assertEqual(self_play.load_self_play_results(), [])
            neo4j.assert_not_called()

    def test_disabled_firestore_preserves_neo4j(self):
        with patch.dict(os.environ, {"FIRESTORE_ENABLED": "false", "NEO4J_ENABLED": "true"}), \
             patch.object(self_play, "Neo4jStore") as neo4j, \
             patch.object(firestore_self_play, "_client") as client:
            neo4j.return_value.__enter__.return_value.load_self_play_games.return_value = [
                {"run_id": "r", "index": 1, "turns": 2}
            ]
            self.assertEqual(self_play.load_self_play_results()[0]["plies"], 2)
            client.assert_not_called()


if __name__ == "__main__":
    unittest.main()