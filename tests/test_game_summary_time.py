import unittest

from jinja2 import Environment, FileSystemLoader

from app.games import load_game_summaries


class GameSummaryTimeTests(unittest.TestCase):
    def test_list_displays_time_and_preserves_missing_times(self):
        pgn = '''[UTCDate "2026.12.07"]
[UTCTime "09:04:59"]

1. e4 *

[Date "2026.12.06"]
[Time "18:03:00"]

1. d4 *

[Date "2026.12.05"]
[UTCTime "??:??:??"]

1. c4 *
'''
        games = load_game_summaries(pgn)
        self.assertEqual([game.time for game in games], ["09:04", "18:03", ""])
        template = Environment(loader=FileSystemLoader("app/templates"), autoescape=True).get_template("games.html")
        html = template.render(username="player", games=games)
        self.assertIn("2026.12.07 09:04", html)
        self.assertIn("2026.12.06 18:03", html)
        self.assertIn("<td>2026.12.05</td>", html)


if __name__ == "__main__":
    unittest.main()