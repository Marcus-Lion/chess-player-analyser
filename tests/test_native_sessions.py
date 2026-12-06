import unittest
from unittest.mock import patch

import chess

from app import games


class NativeSessionTests(unittest.TestCase):
    def test_self_play_runs_with_session_metadata(self):
        result = games.play_self_game_native(
            chess.STARTING_FEN, 2, 1, 42, depth=1, session_id="ci-session", game_index=2,
        )
        self.assertTrue(result[3])

    def test_both_wrappers_forward_metadata(self):
        for mode, prefix in (("self", ()), ("remote", (object(),))):
            name = f"play_{mode}_game_native"
            with self.subTest(mode=mode), patch.object(games.chess_engine, name) as play:
                getattr(games, name)(
                    *prefix, chess.STARTING_FEN, 2, 1, 42,
                    forward_material_score_weight=0.7, black_forward_material_score_weight=0.3,
                    session_id="job-7", game_index=8,
                )
                play.assert_called_once()
                self.assertEqual(play.call_args.kwargs, {"session_id": "job-7", "game_index": 8})
                self.assertEqual(play.call_args.args[-2:], (0.7, 0.3))
