import unittest
from unittest.mock import Mock

from app.chesscom import ChessComClient, limit_pgn


def game(number, month=1):
    return (f'[Event "Live Chess"]\n[Site "https://www.chess.com/game/live/{number}"]\n'
            f'[UTCDate "2025.{month:02d}.{number % 28 + 1:02d}"]\n'
            f'[UTCTime "12:00:00"]\n\n1. e4 e5 1-0')


class IncrementalTests(unittest.TestCase):
    def setUp(self):
        self.client = ChessComClient()
        self.client.session.get = Mock()

    def responses(self, archives):
        def get(url, timeout):
            response = Mock()
            if url.endswith('/archives'):
                response.json.return_value = {'archives': list(archives)}
            else:
                response.text = archives[url[:-4]]
            return response
        self.client.session.get.side_effect = get

    def test_archive_lookup_uses_lowercase_handle(self):
        self.responses({})
        self.client.get_archives("MagnusCarlsen")
        self.client.session.get.assert_called_once_with(
            "https://api.chess.com/pub/player/magnuscarlsen/games/archives", timeout=30
        )

    def test_repeat_refresh_skips_completed_months_and_handles_rollover(self):
        self.responses({'jan': game(51), 'feb': game(52, 2)})
        saved = self.client.fetch_all_pgn('repeat', 0)
        self.client.session.get.reset_mock()
        self.responses({'jan': game(51), 'feb': game(52, 2) + '\n\n' + game(53, 2)})
        saved = self.client.fetch_all_pgn('repeat', 0, saved)
        self.assertEqual(self.client.session.get.call_count, 2)
        self.assertIn('/live/53"', saved)
        self.client.session.get.reset_mock()
        self.responses({'jan': game(51), 'feb': game(54, 2), 'mar': game(55, 3)})
        updated = self.client.fetch_all_pgn('repeat', 0, saved)
        self.assertEqual(self.client.session.get.call_count, 3)
        self.assertIn('/live/54"', updated)
        self.assertIn('/live/55"', updated)
        self.assertIn('/live/51"', updated)

    def test_small_cache_backfills_and_deduplicates(self):
        archives = {'old': game(1), 'middle': game(2, 2),
                    'new': game(3, 3) + '\n\n' + game(4, 3)}
        self.responses(archives)
        result = self.client.fetch_all_pgn('player', 0, existing_pgn=game(2, 2) + '\n\n' + game(3, 3))
        self.assertEqual([result.count(f'/live/{i}"]') for i in range(1, 5)], [1, 1, 1, 1])
        self.assertLess(result.index('/live/2'), result.index('/live/4'))
        self.assertEqual(self.client.session.get.call_count, 4)

    def test_full_cache_stops_at_overlap(self):
        existing = '\n\n'.join(game(i) for i in range(10000))
        self.responses({'old': game(19999), 'new': game(9999) + '\n\n' + game(10000, 2)})
        result = self.client.fetch_all_pgn('player', 0, existing_pgn=existing)
        self.assertEqual(result.count('[Event '), 10000)
        self.assertIn('/live/10000"]', result)
        self.assertEqual(self.client.session.get.call_count, 2)

    def test_empty_cache_fetches_recent_10000(self):
        self.responses({'older': game(1), 'new': '\n\n'.join(game(i, 2) for i in range(2, 10003))})
        result = self.client.fetch_all_pgn('player', 0)
        self.assertEqual(result.count('[Event '), 10000)
        self.assertNotIn('/live/1"]', result)
        self.assertEqual(self.client.session.get.call_count, 2)

    def test_limit_no_network_and_duplicate(self):
        text = '\n\n'.join(game(i) for i in range(10001)) + '\n\n' + game(10000)
        result = limit_pgn(text)
        self.assertEqual(result.count('[Event '), 10000)
        self.assertEqual(result.count('/live/10000"]'), 1)
        self.assertEqual(limit_pgn(''), '')
        self.client.session.get.assert_not_called()

    def test_failure_is_propagated(self):
        self.client.session.get.side_effect = RuntimeError('unavailable')
        with self.assertRaisesRegex(RuntimeError, 'unavailable'):
            self.client.fetch_all_pgn('player', 0, existing_pgn=game(1))

    def test_monthly_failure_is_propagated(self):
        archive_response = Mock()
        archive_response.json.return_value = {'archives': ['month']}
        failed_response = Mock()
        failed_response.raise_for_status.side_effect = RuntimeError('month unavailable')
        self.client.session.get.side_effect = [archive_response, failed_response]
        with self.assertRaisesRegex(RuntimeError, 'month unavailable'):
            self.client.fetch_all_pgn('player', 0, existing_pgn=game(1))

    def test_generic_site_uses_game_content_for_identity(self):
        first = '[Site "https://www.chess.com/"]\n\n1. e4 e5 1-0'
        second = '[Site "https://www.chess.com/"]\n\n1. d4 d5 1-0'
        result = limit_pgn(first + '\n\n' + second + '\n\n' + first)
        self.assertEqual(result.count('[Site '), 2)
        self.assertLess(result.index('e4'), result.index('d4'))

    def test_chesscom_site_and_link_identify_distinct_games(self):
        first = '[Site "Chess.com"]\n[Link "https://www.chess.com/game/live/1"]\n\n1. e4 e5 1-0'
        second = '[Site "Chess.com"]\n[Link "https://www.chess.com/game/live/2"]\n\n1. d4 d5 1-0'
        self.assertEqual(limit_pgn(first + '\n\n' + second + '\n\n' + first).count('[Site '), 2)

    def test_plain_site_without_link_uses_game_content(self):
        first = '[Site "Chess.com"]\n\n1. e4 e5 1-0'
        second = '[Site "Chess.com"]\n\n1. d4 d5 1-0'
        self.assertEqual(limit_pgn(first + '\n\n' + second).count('[Site '), 2)

    def test_refresh_repairs_truncated_cache(self):
        self.responses({'old': game(1), 'new': game(2, 2)})
        result = self.client.fetch_all_pgn('player', 0, existing_pgn=game(2, 2))
        self.assertEqual(result.count('[Event '), 2)
        self.assertEqual(self.client.session.get.call_count, 3)


if __name__ == '__main__':
    unittest.main()
