import unittest
from unittest.mock import patch

import pandas as pd

from app.main import _make_charts
from app.parser import parse_pgn_to_dataframe


class PlayerChartsTests(unittest.TestCase):
    def setUp(self):
        games = [
            ('2020.01.01', 'player', 'opponent', '1-0', '1. e4 e5'),
            ('2020.01.02', 'opponent', 'player', '1/2-1/2', '1. d4 d5 2. c4'),
            ('2020.02.01', 'opponent', 'player', '1-0', '1. e4'),
        ]
        pgn = '\n\n'.join(
            f'[White "{white}"]\n[Black "{black}"]\n[WhiteElo "1200"]\n'
            f'[BlackElo "1200"]\n[UTCDate "{date}"]\n[UTCTime "12:00:00"]\n'
            f'[Result "{result}"]\n\n{moves} {result}'
            for date, white, black, result, moves in games
        )
        self.df = parse_pgn_to_dataframe(pgn, 'player', 'UTC')

    def test_result_percentages_and_game_lengths(self):
        with patch('app.main._fig_html', side_effect=lambda fig: fig):
            charts = _make_charts(self.df)
        colors = {trace.name: dict(zip(trace.x, trace.y)) for trace in charts['results_by_color'].data}
        self.assertEqual(colors, {'Win': {'White': 100}, 'Draw': {'Black': 50}, 'Loss': {'Black': 50}})
        monthly = {trace.name: dict(zip(trace.x, trace.y)) for trace in charts['monthly_results'].data}
        self.assertEqual(monthly, {'Win': {'2020-01': 50}, 'Draw': {'2020-01': 50}, 'Loss': {'2020-02': 100}})
        for key in ['results_by_color', 'monthly_results']:
            self.assertEqual(charts[key].layout.yaxis.title.text, 'Percentage (%)')
            self.assertTrue(all(trace.texttemplate == '%{y:.1f}%' for trace in charts[key].data))
        self.assertEqual(list(charts['game_length'].data[0].x), [2, 3, 1])
        self.assertEqual(charts['game_length'].layout.xaxis.title.text, 'Half-moves (plies)')

    def test_missing_game_lengths_are_omitted(self):
        self.df['moves'] = None
        with patch('app.main._fig_html', side_effect=lambda fig: fig):
            charts = _make_charts(self.df)
        self.assertNotIn('game_length', charts)
        self.assertIn('results_by_color', charts)

    def test_game_performance_bars_and_missing_rating(self):
        self.df.loc[1, 'opponent_rating'] = 0
        with patch('app.main._fig_html', side_effect=lambda fig: fig):
            chart = _make_charts(self.df)['game_performance']
        self.assertEqual(list(chart.data[0].x), [1, 3])
        self.assertEqual(list(chart.data[0].y), [1600, 800])
        self.assertEqual(chart.data[0].type, 'bar')

    def test_game_performance_omitted_without_ratings(self):
        self.df['opponent_rating'] = 0
        with patch('app.main._fig_html', side_effect=lambda fig: fig):
            charts = _make_charts(self.df)
        self.assertNotIn('game_performance', charts)

    def test_game_performance_uses_last_500_games_before_rating_filter(self):
        df = pd.concat([self.df.iloc[[0]]] * 501, ignore_index=True)
        df['game_index'] = range(1, 502)
        df.loc[1, 'opponent_rating'] = 0
        with patch('app.main._fig_html', side_effect=lambda fig: fig):
            charts = _make_charts(df)
        self.assertEqual(list(charts['game_performance'].data[0].x), list(range(3, 502)))
        self.assertEqual(sum(sum(trace.y) for trace in charts['results_by_color'].data), 100)
        self.assertEqual(charts['results_by_color'].data[0].customdata[0][0], 501)


if __name__ == '__main__':
    unittest.main()