import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from fastapi.testclient import TestClient

from app import firestore_pgn, main


class Snapshot:
    def __init__(self, value):
        self.value = value
        self.exists = value is not None

    def to_dict(self):
        return self.value


class Document:
    def __init__(self, data, path):
        self.data = data
        self.path = path

    def collection(self, name):
        return Collection(self.data, self.path + (name,))

    def get(self):
        return Snapshot(self.data.get(self.path))

    def set(self, value):
        self.data[self.path] = value


class Collection:
    def __init__(self, data, path):
        self.data = data
        self.path = path

    def document(self, key):
        return Document(self.data, self.path + (key,))


class Client:
    def __init__(self):
        self.data = {}

    def collection(self, name):
        return Collection(self.data, (name,))


class FirestorePgnTests(unittest.TestCase):
    def test_roundtrip_chunking_and_case(self):
        client = Client()
        store = firestore_pgn.FirestorePgnStore(client)
        with patch.object(firestore_pgn, "CHUNK_SIZE", 10):
            text = "[Event \"é\"]\n" + "0123456789" * 100
            store.put("Player", text)
        self.assertGreater(len(client.data), 2)
        self.assertEqual(store.get("player"), text)
        self.assertIsNone(store.get("other"))

    def test_incomplete_generation_is_rejected(self):
        client = Client()
        store = firestore_pgn.FirestorePgnStore(client)
        store.put("player", "games")
        chunk = next(key for key in client.data if len(key) == 4)
        del client.data[chunk]
        with self.assertRaises(ValueError):
            store.get("player")

    def test_disabled_does_not_import_client(self):
        with patch.dict(os.environ, {"CHESSCOM_FIRESTORE_ENABLED": "false"}):
            self.assertIsNone(firestore_pgn.get_store())


class CacheFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache_patch = patch.object(main, "CACHE_DIR", Path(self.tmp.name))
        self.cache_patch.start()
        self.addCleanup(self.cache_patch.stop)
        self.store = Mock()
        self.store.get.return_value = None
        self.store_patch = patch.object(main, "get_store", return_value=self.store)
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        self.limit_patch = patch.object(main, "limit_pgn", side_effect=lambda text: text)
        self.limit_patch.start()
        self.addCleanup(self.limit_patch.stop)
        self.client_patch = patch.object(main, "ChessComClient")
        self.client = self.client_patch.start()
        self.addCleanup(self.client_patch.stop)
        self.client.return_value.fetch_all_pgn.return_value = "fetched"

    def test_warm_archive_skips_remote_and_rechecks_modified_files(self):
        self.store.get.return_value = "durable"
        self.assertEqual(main._ensure_pgn("Player"), "durable")
        self.store.reset_mock()
        with patch.object(main, "limit_pgn", side_effect=AssertionError("reparsed")):
            self.assertEqual(main._ensure_pgn("player"), "durable")
        self.store.get.assert_not_called()
        (Path(self.tmp.name) / "player.pgn").write_text("changed")
        self.assertEqual(main._ensure_pgn("player"), "changed")
        self.store.get.assert_called_once_with("player")

    def test_report_cache_separates_timezones_and_bypasses_on_refresh(self):
        with (
            patch.object(main, "parse_pgn_to_dataframe") as parse,
            patch.object(main, "summarize"),
            patch.object(main, "_make_charts") as charts,
            patch.object(main, "_maybe_save_to_neo4j"),
            patch.object(main.templates, "TemplateResponse"),
        ):
            parse.return_value = main.pd.DataFrame({"utc_datetime": [main.pd.Timestamp.now(tz="UTC")]})
            for zone, refresh in [("UTC", False), ("UTC", False), ("America/New_York", False), ("UTC", True)]:
                main.analyse(Mock(), "player", timezone=zone, force_refresh=refresh)
            self.assertEqual(parse.call_count, 3)
            self.assertEqual(charts.call_count, 3)

    def test_analysis_refreshes_each_time_but_browsing_reuses_the_archive(self):
        pgn = '[White "player"]\n[Black "other"]\n[Result "1-0"]\n\n1. e4 1-0'
        self.store.get.return_value = pgn
        fetch = self.client.return_value.fetch_all_pgn
        fetch.return_value = pgn
        client = TestClient(main.app)
        with patch.object(main, "_maybe_save_to_neo4j"), patch.object(main, "_make_charts", return_value={}):
            for fields in [{}, {"force_refresh": "1"}]:
                response = client.post("/analyse", data={"username": "player", **fields})
                self.assertEqual(response.status_code, 200)
            self.assertEqual(client.get("/games?username=player").status_code, 200)
        self.assertEqual(fetch.call_args_list, [call("player", existing_pgn="")] * 2)
        self.store.put.assert_not_called()

    def test_restore_after_local_loss(self):
        self.store.get.return_value = "durable"
        self.assertEqual(main._ensure_pgn("Player"), "durable")
        self.assertEqual((Path(self.tmp.name) / "player.pgn").read_text(), "durable")
        self.client.assert_not_called()

    def test_existing_local_migrated_only_if_remote_missing(self):
        (Path(self.tmp.name) / "player.pgn").write_text("local")
        self.assertEqual(main._ensure_pgn("player"), "local")
        self.store.put.assert_called_once_with("player", "local")
        self.store.reset_mock()
        self.store.get.return_value = "remote"
        self.assertEqual(main._ensure_pgn("player"), "local")
        self.store.put.assert_not_called()

    def test_fetch_and_force_refresh_persist(self):
        self.assertEqual(main._ensure_pgn("player"), "fetched")
        self.store.put.assert_called_once_with("player", "fetched")
        self.store.reset_mock()
        self.client.return_value.fetch_all_pgn.reset_mock()
        self.client.return_value.fetch_all_pgn.return_value = "rebuilt"
        self.assertEqual(main._ensure_pgn("player", True), "rebuilt")
        self.store.get.assert_called_once_with("player")
        self.client.return_value.fetch_all_pgn.assert_called_once_with("player", existing_pgn="")
        self.store.put.assert_called_once_with("player", "rebuilt")
        self.assertEqual(main._ensure_pgn("player"), "rebuilt")

    def test_force_refresh_rebuilds_without_seeding_from_firestore(self):
        self.store.get.return_value = "durable"
        self.assertEqual(main._ensure_pgn("player", True), "fetched")
        self.client.return_value.fetch_all_pgn.assert_called_once_with("player", existing_pgn="")
        self.store.put.assert_called_once_with("player", "fetched")

    def test_existing_firestore_cache_is_trimmed_and_saved(self):
        self.limit_patch.stop()
        self.store.get.return_value = "\n\n".join(
            f'[Event "Game"]\n[Site "https://www.chess.com/game/live/{i}"]\n\n1. e4 e5 *'
            for i in range(10001)
        )
        result = main._ensure_pgn("player")
        self.assertEqual(result.count('[Event '), 10000)
        self.assertNotIn('/live/0"]', result)
        self.store.put.assert_called_once_with("player", result)
        self.client.assert_not_called()

    def test_remote_failure_does_not_overwrite_remote(self):
        self.store.get.side_effect = RuntimeError("unavailable")
        with self.assertLogs(main.__name__, level="ERROR"):
            self.assertEqual(main._ensure_pgn("player"), "fetched")
        self.store.put.assert_not_called()

    def test_write_failure_keeps_local(self):
        self.store.put.side_effect = RuntimeError("unavailable")
        with self.assertLogs(main.__name__, level="ERROR"):
            self.assertEqual(main._ensure_pgn("player"), "fetched")
        self.assertEqual((Path(self.tmp.name) / "player.pgn").read_text(), "fetched")
