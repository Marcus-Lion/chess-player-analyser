# Chess REST API

The existing FastAPI service exposes Swagger UI at /docs, ReDoc at /redoc and OpenAPI at /openapi.json. The versioned JSON API is under /api/v1.

- GET /api/v1/health
- POST /api/v1/position: FEN, side to move, legal moves (SAN and UCI), check and result.
- POST /api/v1/evaluate: static score from White's perspective, in engine units, not centipawns.
- POST /api/v1/best-move: Rust engine search, UCI/SAN move, resulting FEN, native search score and evaluation count.

POST bodies accept an optional starting FEN and a list of UCI moves to reconstruct history. Search accepts depth 1–3 (default 3) and an optional seed. Invalid positions or illegal moves return 422; terminal searches return 409; concurrent searches within one process return 429. No persistent writes or training jobs are exposed by these endpoints. Public production deployments should apply gateway-level quotas to control compute costs.

Example:

```sh
curl -X POST http://localhost:8080/api/v1/best-move \
  -H 'Content-Type: application/json' -d '{"moves":["e2e4"],"depth":2}'
```
