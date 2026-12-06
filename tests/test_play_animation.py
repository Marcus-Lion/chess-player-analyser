import unittest

import chess

from app.main import _play_animation_frames


class PlayAnimationTests(unittest.TestCase):
    def test_move_sequence_and_original_position(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("e7e5")
        fen = board.fen()
        frames = _play_animation_frames(board)
        self.assertEqual([frame["pieces"] for frame in frames], [[['e2', 'e4']], [['e7', 'e5']]])
        self.assertEqual(board.fen(), fen)
        self.assertEqual(len(board.move_stack), 2)
        self.assertIn('translate(195, 285)', frames[0]['svg'])
        self.assertIn('translate(195, 195)', frames[1]['svg'])

    def test_castling_and_promotion(self):
        board = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        board.push_uci('e1c1')
        self.assertEqual(_play_animation_frames(board)[0]['pieces'], [['e1', 'c1'], ['a1', 'd1']])
        board = chess.Board('7k/P7/8/8/8/8/8/7K w - - 0 1')
        board.push_uci('a7a8q')
        self.assertEqual(_play_animation_frames(board)[0]['pieces'], [['a7', 'a8']])

    def test_no_move(self):
        self.assertEqual(_play_animation_frames(chess.Board()), [])


if __name__ == '__main__':
    unittest.main()