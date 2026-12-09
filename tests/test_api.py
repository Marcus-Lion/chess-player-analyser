import unittest
from unittest.mock import patch

import chess
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import router


class ChessApiTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)

    def test_health(self):
        self.assertEqual(self.client.get("/api/v1/health").json(), {"status": "ok"})

    def test_position(self):
        response = self.client.post("/api/v1/position", json={"moves": ["e2e4"]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["turn"], "black")
        self.assertEqual(len(response.json()["legal_moves"]), 20)

    def test_validation(self):
        for body in ({"fen": "bad"}, {"moves": ["e2e5"]}, {"depth": 4}):
            self.assertEqual(self.client.post("/api/v1/best-move", json=body).status_code, 422)

    @patch("app.api.choose_engine_move")
    def test_best_move(self, choose):
        choose.return_value = (chess.Move.from_uci("e2e4"), 1.0)
        response = self.client.post("/api/v1/best-move", json={})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["san"], "e4")

    def test_terminal(self):
        body = {"moves": ["f2f3", "e7e5", "g2g4", "d8h4"]}
        self.assertEqual(self.client.post("/api/v1/best-move", json=body).status_code, 409)
