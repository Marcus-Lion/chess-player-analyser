import unittest

import pandas as pd

from app.metrics import time_day_matrix


class TimeDayMatrixTests(unittest.TestCase):
    def test_only_games_in_last_30_days_contribute(self):
        now = pd.Timestamp("2026-12-07T18:00:00Z")
        df = pd.DataFrame([
            {"utc_datetime": timestamp, "local_hour": 18, "local_day": "Monday",
             "score": score, "opponent_rating": 1200}
            for timestamp, score in [
                ("2026-11-07T17:59:59Z", 0),
                ("2026-11-07T18:00:00Z", 1),
                ("2026-12-07T18:00:00Z", 0.5),
                ("2026-12-07T18:00:01Z", 0),
                ("invalid", 0),
            ]
        ])
        result = time_day_matrix(df, now=now)
        self.assertEqual(result.iloc[0]["games"], 2)
        self.assertEqual(result.iloc[0]["performance_rating"], 1400)
        self.assertEqual(len(df), 5)

    def test_no_recent_games_returns_empty(self):
        df = pd.DataFrame([{"utc_datetime": "2020-01-01T00:00:00Z", "local_hour": 18,
                            "local_day": "Monday", "score": 1, "opponent_rating": 1200}])
        self.assertTrue(time_day_matrix(df, now=pd.Timestamp("2026-12-07T18:00:00Z")).empty)

    def test_one_hour_buckets_preserve_existing_time_range(self):
        now = pd.Timestamp("2026-12-07T18:00:00Z")
        df = pd.DataFrame([
            {"utc_datetime": now, "local_hour": hour, "local_day": "Monday",
             "score": 1, "opponent_rating": 1200}
            for hour in [17, 18, 19, 20, 21, 22, 23, 0, 1, 2]
        ])
        result = time_day_matrix(df, now=now).set_index("time_bucket")
        self.assertEqual(set(result.index), {
            "6–7 PM", "7–8 PM", "8–9 PM", "9–10 PM", "10–11 PM",
            "11 PM–Midnight", "Midnight–1 AM", "1–2 AM",
        })
        self.assertTrue((result["games"] == 1).all())


if __name__ == "__main__":
    unittest.main()