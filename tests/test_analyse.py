import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main


class AnalysisTests(unittest.TestCase):
    def test_form_has_a_username_hint_and_no_manual_time_settings(self):
        html = TestClient(main.app).get("/").text
        username = html.split('<input id="username"', 1)[1].split(">", 1)[0]
        self.assertIn('placeholder="e.g. MagnusCarlsen"', username)
        self.assertNotIn("value=", username)
        self.assertIn('type="hidden" name="timezone"', html)
        self.assertNotIn('for="timezone"', html)
        self.assertNotIn("breakpoint", html)

    def test_manual_and_top_player_forms_refresh_without_a_checkbox(self):
        html = TestClient(main.app).get("/").text
        self.assertNotIn('for="force_refresh"', html)
        self.assertNotIn("Refresh archive", html)
        self.assertEqual(html.count('type="hidden" name="force_refresh" value="1"'), 2)
        for name, username in [
            ("Magnus Carlsen", "MagnusCarlsen"),
            ("Hikaru Nakamura", "Hikaru"),
            ("Fabiano Caruana", "FabianoCaruana"),
            ("Gukesh Dommaraju", "GukeshDommaraju"),
        ]:
            self.assertIn(f'name="username" value="{username}">{name}</button>', html)

    def test_analysis_uses_local_game_dates_and_falls_back_to_utc(self):
        pgn = "\n\n".join(
            f'[White "player"]\n[Black "other"]\n[Result "1-0"]\n'
            f'[UTCDate "{date}"]\n[UTCTime "01:30:00"]\n\n1. e4 1-0'
            for date in ["2025.01.01", "2025.07.01"]
        )
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.object(main, "CACHE_DIR", Path(cache)),
            patch.object(main, "_ensure_pgn", return_value=pgn),
            patch.object(main, "_maybe_save_to_neo4j"),
            patch.object(main, "_make_charts", return_value={}) as charts,
        ):
            client = TestClient(main.app)
            for fields, dates, hours in [
                ({"timezone": "America/Los_Angeles"}, ["2024-12-31", "2025-06-30"], [17, 18]),
                ({}, ["2025-01-01", "2025-07-01"], [1, 1]),
                ({"timezone": "Unknown/Zone"}, ["2025-01-01", "2025-07-01"], [1, 1]),
            ]:
                with self.subTest(fields=fields):
                    response = client.post("/analyse", data={"username": "player", **fields})
                    self.assertEqual(response.status_code, 200)
                    self.assertNotIn("Timezone:", response.text)
                    self.assertNotIn("breakpoint", response.text)
                    games = charts.call_args.args[0]
                    self.assertEqual(games["local_date"].tolist(), dates)
                    self.assertEqual(games["local_hour"].tolist(), hours)
