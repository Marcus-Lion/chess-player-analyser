import unittest
import xml.etree.ElementTree as ET

from app.games import load_game_detail


PGN = '''[White "Alice"]
[Black "Bob"]
[Result "*"]

1. e4 e5 *
'''


def bottom_left_square(svg):
    root = ET.fromstring(svg)
    squares = [element for element in root.iter() if element.get('class', '').startswith('square ')]
    return next(square.get('class') for square in squares if square.get('x') == '15' and square.get('y') == '330')


class GameOrientationTests(unittest.TestCase):
    def test_user_orientation_for_all_positions_and_views(self):
        for username, square in [('ALICE', 'a1'), ('bOb', 'h8'), ('unknown', 'a1'), (None, 'a1')]:
            with self.subTest(username=username):
                detail = load_game_detail(PGN, 1, username=username)
                for position in detail.positions:
                    for svg in (position.svg, position.svg_moves):
                        self.assertIn(square, bottom_left_square(svg))


if __name__ == '__main__':
    unittest.main()