from __future__ import annotations

import asyncio
from collections import OrderedDict
from hashlib import sha256
from tempfile import NamedTemporaryFile
import json
import logging
import os
import random
from dataclasses import asdict
from pathlib import Path
import threading
import pandas as pd
import chess
import chess.svg
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dotenv import load_dotenv
from app.ml_theme import install_theme, message
from fastapi import BackgroundTasks, FastAPI, Form, Request, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

load_dotenv()

from app.chesscom import ChessComClient, limit_pgn
from app.firestore_pgn import get_store
from app.games import (
    _result_summary,
    _evaluate_position,
    choose_engine_move,
    load_game_summaries,
    load_game_detail,
    render_board_svgs,
    LEGAL_MOVES_WEIGHT,
    MATERIAL_SCORE_WEIGHT,
    FORWARD_SCORE_WEIGHT,
    CHECKMATE_WEIGHT,
)
from app.parser import parse_pgn_to_dataframe
from app.self_play import (
    DEFAULT_SELF_PLAY_MAX_DEPTH,
    SelfPlayConfig,
    get_job_hub,
    load_self_play_job,
    load_current_player_roster,
    load_self_play_result,
    load_self_play_results,
    prune_old_jobs,
    terminate_orphaned_self_play_workers,
    run_self_play,
    start_self_play_job,
    SELF_PLAY_JOBS_DIR,
)
from app.self_play_metrics import (
    OUTCOME_ORDER,
    WEIGHT_DIMENSIONS,
    display_termination_label,
    final_score_by_outcome,
    outcome_counts,
    turns_by_termination,
    rolling_outcome_rates,
    summary as self_play_summary,
    termination_counts,
    to_dataframe as self_play_to_dataframe,
    export_dataframe as self_play_export_dataframe,
    estimate_side_elos,
    player_detail,
    player_overview,
    player_timeline,
    absolute_weight_scores,
    win_rate_by_weight_advantage_all,
)
from app.rl.config import RLConfig
from app.rl.presets import PRESETS as RL_PRESETS
from app.rl.service import RL_HUB
from app.metrics import (
    summarize,
    performance_rating,
    monthly_performance,
    rolling_performance,
    hourly_performance,
    day_performance,
    time_day_matrix,
    TIME_DAY_BUCKETS,
    prepost_breakpoint,
)

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Marcus Lion Chess Player Analyser", docs_url=None, redoc_url=None)
install_theme(app, "Chess Player Analyser", "/")
from app.api import router as chess_api_router
app.include_router(chess_api_router)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "app" / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))

@app.on_event("startup")
def _startup_cleanup() -> None:
    terminate_orphaned_self_play_workers()
    prune_old_jobs()


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(str(BASE_DIR / "app" / "static" / "favicon.png"))


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _self_play_elo_baseline() -> float:
    raw = (os.getenv("BASELINE_ELO") or os.getenv("ELO_BASELINE") or "1500").strip()
    try:
        return float(raw)
    except ValueError:
        return 1500.0


def _cached_paths(username: str) -> tuple[Path, Path]:
    safe = "".join(c for c in username.lower() if c.isalnum() or c in "_-")
    return CACHE_DIR / f"{safe}.pgn", CACHE_DIR / f"{safe}.games.csv"


def _maybe_save_to_neo4j(username: str, df: pd.DataFrame) -> None:
    """Export parsed games to Neo4j when NEO4J_ENABLED is truthy.

    This is fully optional: any failure is swallowed so the analytics
    engine keeps working when Neo4j is not configured or reachable.
    """
    if os.getenv("NEO4J_ENABLED", "").lower() not in ("1", "true", "yes", "on"):
        return
    try:
        from app.neo4j_store import Neo4jStore

        with Neo4jStore() as store:
            store.save_games(username, df)
    except Exception:
        # Neo4j is an optional sink; never break the request because of it.
        pass


def _fig_html(fig) -> str:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#12243a",
        plot_bgcolor="#081321",
        font=dict(color="#f1f4f8", family="system-ui, sans-serif"),
        colorway=["#d4af67", "#84c9cf", "#84b8ff", "#58d6af", "#ff9387"],
    )
    fig.update_xaxes(gridcolor="#34475d")
    fig.update_yaxes(gridcolor="#34475d")
    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"displayModeBar": False, "responsive": True})


def _self_play_csv_response(df: pd.DataFrame) -> Response:
    csv_text = df.to_csv(index=False)
    headers = {"Content-Disposition": 'attachment; filename="self_play_analysis.csv"'}
    return Response(content=csv_text, media_type="text/csv", headers=headers)


def _self_play_page_context(request: Request, notice: str | None = None) -> dict:
    results = load_self_play_results(limit=1000)
    df = self_play_to_dataframe(results)
    table_df = self_play_export_dataframe(df)
    table_rows = table_df.to_dict(orient="records")
    for row in table_rows:
        row["termination_display"] = display_termination_label(row.get("termination"))
    elo = estimate_side_elos(df)
    context = {
        "request": request,
        "results": table_rows,
        "recent_games": [],
        "config": None,
        "elo": elo,
        "lichess_token_available": bool((os.getenv("LICHESS_API_TOKEN") or os.getenv("LICHESS_TOKEN") or "").strip()),
    }
    if notice:
        context["notice"] = notice
    return context


def _rl_page_context(request: Request, notice: str | None = None) -> dict:
    status = RL_HUB.get()
    context = {
        "request": request,
        "notice": notice,
        "status": asdict(status) if status is not None else None,
        "preset_names": sorted(RL_PRESETS),
    }
    return context


def _rl_parse_optional_int(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _rl_parse_optional_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _rl_config_from_form(
    *,
    preset: str,
    episodes: str | None,
    max_turns: str | None,
    batch_size: str | None,
    replay_capacity: str | None,
    self_play_workers: str | None,
    run_name: str | None,
    learning_rate: str | None,
    policy_hidden_dim: str | None,
    value_hidden_dim: str | None,
    temperature: str | None,
    exploration: str | None,
    eval_games: str | None,
    seed: str | None,
) -> RLConfig:
    preset_defaults = RL_PRESETS[preset]
    return RLConfig(
        episodes=max(1, _rl_parse_optional_int(episodes) or int(preset_defaults["episodes"])),
        max_turns=max(2, _rl_parse_optional_int(max_turns) or int(preset_defaults["max_turns"])),
        replay_capacity=max(1, _rl_parse_optional_int(replay_capacity) or int(preset_defaults["replay_capacity"])),
        batch_size=max(1, _rl_parse_optional_int(batch_size) or int(preset_defaults["batch_size"])),
        self_play_workers=max(0, _rl_parse_optional_int(self_play_workers) or 0),
        run_name=(run_name.strip() if run_name and run_name.strip() else None),
        learning_rate=max(1e-6, _rl_parse_optional_float(learning_rate) or float(preset_defaults["learning_rate"])),
        self_play_temperature=max(0.0, _rl_parse_optional_float(temperature) or float(preset_defaults["temperature"])),
        self_play_exploration=max(0.0, _rl_parse_optional_float(exploration) or float(preset_defaults["exploration"])),
        policy_hidden_dim=max(8, _rl_parse_optional_int(policy_hidden_dim) or 128),
        value_hidden_dim=max(8, _rl_parse_optional_int(value_hidden_dim) or 64),
        eval_games=max(1, _rl_parse_optional_int(eval_games) or int(preset_defaults["eval_games"])),
        seed=_rl_parse_optional_int(seed),
    )


def _make_charts(df: pd.DataFrame) -> dict[str, str]:
    charts = {}

    now = pd.Timestamp.now(tz="UTC")
    timestamps = pd.to_datetime(df["utc_datetime"], utc=True, errors="coerce")
    recent_games = df.loc[timestamps.between(now - pd.Timedelta(days=30), now)]
    games = recent_games.loc[recent_games["score"].isin([0, 0.5, 1]) & (recent_games["opponent_rating"] > 0)].copy()
    if not games.empty:
        games["performance_rating"] = [performance_rating(rating, score)
                                       for rating, score in zip(games["opponent_rating"], games["score"])]
        daily = games.groupby("local_date", as_index=False).agg(
            performance_rating=("performance_rating", "mean"),
            games=("performance_rating", "size"),
        )
        fig = px.bar(daily, x="local_date", y="performance_rating",
                     title="Daily average estimated performance rating (last 30 days)",
                     labels={"local_date": "Date", "performance_rating": "Average performance rating",
                             "games": "Games"},
                     hover_data={"games": True, "performance_rating": ":.1f"})
        fig.update_xaxes(type="date", dtick=86400000, tickformat="%b %d", tickangle=-45)
        fig.update_traces(width=0.8 * 86400000)
        charts["game_performance"] = _fig_html(fig)

    monthly = monthly_performance(df)
    if not monthly.empty:
        fig = px.line(monthly, x="month", y=["performance_rating", "avg_opponent", "avg_user_rating"],
                      markers=True, title="Monthly performance rating", hover_data=["games"])
        charts["monthly"] = _fig_html(fig)

    rolling = rolling_performance(df)
    if not rolling.empty:
        fig = px.line(rolling, x="mid_game", y=["performance_rating", "avg_opponent", "avg_user_rating"],
                      title="Rolling 100-game performance rating", hover_data=["games"])
        charts["rolling"] = _fig_html(fig)

    hourly = hourly_performance(df)
    if not hourly.empty:
        fig = px.line(hourly, x="local_hour", y="performance_rating", markers=True,
                      title="Performance by local start hour", hover_data=["games"])
        charts["hourly"] = _fig_html(fig)

    day = day_performance(df)
    if not day.empty:
        fig = px.bar(day, x="local_day", y="performance_rating", title="Performance by day of week",
                     hover_data=["games"], text="games")
        fig.update_traces(textposition="outside")
        charts["day"] = _fig_html(fig)

    matrix = time_day_matrix(df)
    if not matrix.empty:
        pivot = matrix.pivot(index="time_bucket", columns="day_group", values="performance_rating")
        pivot = pivot.reindex(list(TIME_DAY_BUCKETS.values()))
        pivot_games = matrix.pivot(index="time_bucket", columns="day_group", values="games")
        pivot_games = pivot_games.reindex(pivot.index)
        fig = px.imshow(pivot, text_auto=".0f", aspect="auto", title="Time × day performance heatmap (last 30 days)")
        fig.update_traces(
            customdata=pivot_games.values,
            hovertemplate="Time: %{y}<br>Day: %{x}<br>Rating: %{z:.0f}<br>Games: %{customdata}<extra></extra>"
        )
        charts["time_day"] = _fig_html(fig)

    results = df.loc[df["score"].isin([0, 0.5, 1])].copy()
    if not results.empty:
        results["outcome"] = results["score"].map({1.0: "Win", 0.5: "Draw", 0.0: "Loss"})
        colors = results.groupby(["color", "outcome"]).size().reset_index(name="games")
        colors["percentage"] = 100 * colors["games"] / colors.groupby("color")["games"].transform("sum")
        fig = px.bar(colors, x="color", y="percentage", color="outcome", barmode="stack",
                     text_auto=".1f", hover_data=["games"], labels={"percentage": "Percentage (%)"},
                     title="Results by color", category_orders={"color": ["White", "Black"],
                                                                 "outcome": ["Win", "Draw", "Loss"]})
        fig.update_traces(texttemplate="%{y:.1f}%")
        charts["results_by_color"] = _fig_html(fig)

        monthly_results = results.groupby(["month", "outcome"]).size().reset_index(name="games")
        monthly_results["percentage"] = 100 * monthly_results["games"] / monthly_results.groupby("month")["games"].transform("sum")
        fig = px.bar(monthly_results, x="month", y="percentage", color="outcome", barmode="stack",
                     text_auto=".1f", hover_data=["games"], labels={"percentage": "Percentage (%)"},
                     title="Monthly game results", category_orders={"outcome": ["Win", "Draw", "Loss"]})
        fig.update_traces(texttemplate="%{y:.1f}%")
        charts["monthly_results"] = _fig_html(fig)

    if "moves" in df.columns and not df["moves"].dropna().empty:
        fig = px.histogram(df, x="moves", nbins=40, title="Game length distribution",
                           labels={"moves": "Half-moves (plies)"})
        charts["game_length"] = _fig_html(fig)

    return charts


def _make_self_play_charts(df: pd.DataFrame) -> dict[str, str]:
    charts = {}

    outcomes = outcome_counts(df)
    if not outcomes.empty:
        fig = px.bar(outcomes, x="outcome", y="games", title="Outcome mix",
                     category_orders={"outcome": OUTCOME_ORDER})
        charts["outcomes"] = _fig_html(fig)

    terminations = termination_counts(df)
    if not terminations.empty:
        fig = px.bar(terminations, x="games", y="termination", orientation="h",
                     title="Termination reasons",
                     category_orders={"termination": terminations["termination"].tolist()})
        fig.update_yaxes(autorange="reversed")
        charts["terminations"] = _fig_html(fig)

    if "turns" in df.columns and not df["turns"].dropna().empty:
        fig = px.histogram(df, x="turns", nbins=40, title="Game length distribution (turns)")
        charts["turns_hist"] = _fig_html(fig)

    avg_turns = turns_by_termination(df)
    if not avg_turns.empty:
        fig = px.bar(avg_turns, x="termination", y="avg_turns", title="Average turns by termination",
                     category_orders={"termination": avg_turns["termination"].tolist()})
        charts["avg_turns_by_termination"] = _fig_html(fig)

    rolling = rolling_outcome_rates(df)
    if not rolling.empty:
        fig = px.line(rolling, x="game_seq", y="rate", color="outcome",
                      title="Rolling outcome rate over the last 1,000 games (50-game window)",
                      category_orders={"outcome": OUTCOME_ORDER})
        fig.update_traces(mode="lines+markers")
        charts["rolling_outcomes"] = _fig_html(fig)

    weight_advantage = win_rate_by_weight_advantage_all(df)
    if not weight_advantage.empty:
        fig = px.bar(weight_advantage, x="bucket", y="white_win_rate", facet_col="weight_dim",
                     hover_data=["games"],
                     title="White win rate by (white − black) weight advantage")
        fig.update_xaxes(tickangle=45, matches=None)
        charts["weight_advantage"] = _fig_html(fig)

    score_by_outcome = final_score_by_outcome(df)
    if not score_by_outcome.empty:
        fig = px.box(score_by_outcome, x="outcome", y="final_score", title="Final score spread by outcome",
                     category_orders={"outcome": OUTCOME_ORDER})
        charts["score_by_outcome"] = _fig_html(fig)

    weight_scores = absolute_weight_scores(df)
    for dim in WEIGHT_DIMENSIONS:
        points = weight_scores[weight_scores["weight_dim"] == dim]
        if points.empty:
            continue
        label = dim.replace("_", " ")
        fig = px.scatter(points, x="white_weight", y="black_weight", color="winner",
                          category_orders={"winner": ["White", "Black", "Draw"]},
                          opacity=0.7, title=f"White vs black {label}",
                          labels={"white_weight": "White weight", "black_weight": "Black weight", "winner": "Winner"})
        charts[f"weight_scatter_{dim}"] = _fig_html(fig)

    return charts


def _make_player_weight_charts(players: list[dict]) -> dict[str, str]:
    """Build one player-performance scatter plot for each personality weight."""
    points = pd.DataFrame(players)
    if points.empty or "score_pct" not in points.columns:
        return {}

    # A player with no completed games has no meaningful performance value to
    # compare with its weights, so leave those rows out of the plots.
    points = points[points["games"].fillna(0).astype(float) > 0].copy()
    if points.empty:
        return {}

    charts = {}
    for dim in WEIGHT_DIMENSIONS:
        if dim not in points.columns:
            continue
        label = dim.replace("_weight", "").replace("_", " ").title()
        fig = px.scatter(
            points,
            x=dim,
            y="score_pct",
            size="games",
            hover_name="name",
            hover_data={
                dim: ":.3f",
                "score_pct": ":.1%",
                "games": True,
                "elo": ":.0f",
            },
            title=f"Player score vs {label} weight",
            labels={
                dim: f"{label} weight",
                "score_pct": "Score percentage",
                "games": "Games",
                "elo": "Elo",
            },
        )
        regression_points = points[[dim, "score_pct"]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(regression_points) >= 2 and regression_points[dim].nunique() >= 2:
            x_values = regression_points[dim].sort_values()
            x_min, x_max = float(x_values.iloc[0]), float(x_values.iloc[-1])
            slope = float((
                regression_points[dim].sub(regression_points[dim].mean())
                * regression_points["score_pct"].sub(regression_points["score_pct"].mean())
            ).sum() / (
                (regression_points[dim] - regression_points[dim].mean()) ** 2
            ).sum())
            intercept = float(regression_points["score_pct"].mean() - slope * regression_points[dim].mean())
            fig.add_trace(go.Scatter(
                x=[x_min, x_max],
                y=[intercept + slope * x_min, intercept + slope * x_max],
                mode="lines",
                name="Regression line",
                line={"color": "#111827", "dash": "dash", "width": 2},
                hoverinfo="skip",
            ))
        fig.update_yaxes(tickformat=".0%")
        charts[f"player_weight_{dim}"] = _fig_html(fig)
    return charts


def _make_player_timeline_chart(timeline: pd.DataFrame, player_name: str) -> str | None:
    if timeline.empty:
        return None

    batch_size = 25
    timeline = timeline.copy()
    timeline["batch"] = ((timeline["game_seq"] - 1) // batch_size) + 1
    batches = timeline.groupby("batch", sort=True).agg(
        elo=("elo", "last"),
        first_game=("game_seq", "min"),
        last_game=("game_seq", "max"),
        played_at=("played_at", "last"),
    ).reset_index()
    batches["game_range"] = batches.apply(
        lambda row: f"{int(row.first_game)}–{int(row.last_game)}", axis=1
    )
    batches["played_at_display"] = batches["played_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    elo_min = float(batches["elo"].min())
    elo_max = float(batches["elo"].max())
    if elo_min == elo_max:
        elo_min -= 1.0
        elo_max += 1.0

    fig = go.Figure(go.Bar(
        x=batches["game_range"],
        y=batches["elo"],
        name="Elo",
        marker_color="#2563eb",
        customdata=batches[["played_at_display", "first_game", "last_game", "elo"]],
        hovertemplate=(
            "Games %{customdata[1]}–%{customdata[2]}"
            "<br>Ending date: %{customdata[0]}"
            "<br>Elo: %{customdata[3]:.0f}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=f"{player_name} — Elo over time",
        height=480,
        margin=dict(l=40, r=20, t=70, b=80),
        bargap=0.2,
        showlegend=False,
    )
    fig.update_yaxes(
        title_text="Elo",
        range=[elo_min, elo_max],
        autorange=False,
        rangemode="normal",
    )
    fig.update_xaxes(title_text="Games", tickangle=-45)
    return _fig_html(fig)


def _self_play_termination_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "termination" not in df.columns:
        return pd.DataFrame(columns=["termination", "termination_display", "games", "avg_turns", "white_win_pct", "draw_pct", "black_win_pct"])

    grouped = df.groupby("termination", dropna=False).agg(
        games=("termination", "size"),
        avg_turns=("turns", "mean"),
        white_win_pct=("white_won", "mean"),
        draw_pct=("is_draw", "mean"),
        black_win_pct=("black_won", "mean"),
    ).reset_index()
    grouped["termination_display"] = grouped["termination"].map(display_termination_label)
    return grouped.sort_values(["games", "termination"], ascending=[False, True]).reset_index(drop=True)


# Bound per-instance memory. Keep only digests for normalized archives.
_archive_locks = [threading.RLock() for _ in range(32)]
_cache_lock = threading.Lock()
_normalized = OrderedDict()
_reports = OrderedDict()
_summaries = OrderedDict()


def _digest(text):
    return sha256(text.encode("utf-8")).digest()


def _remember(cache, key, value, capacity=2):
    with _cache_lock:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > capacity:
            cache.popitem(last=False)


def _cached_summaries(pgn_text, username):
    key = (username.lower(), _digest(pgn_text))
    with _cache_lock:
        result = _summaries.get(key)
    if result is None:
        result = load_game_summaries(pgn_text, username=username)
        _remember(_summaries, key, result)
    return result


def _ensure_pgn(username: str, force_refresh: bool = False) -> str:
    path, _ = _cached_paths(username)
    with _archive_locks[hash(path) % len(_archive_locks)]:
        return _read_archive(username, force_refresh)


def _read_archive(username: str, force_refresh: bool = False) -> str:
    """Return the cached PGN for ``username``, fetching it if needed."""
    pgn_path, _ = _cached_paths(username)
    local = pgn_path.read_text(encoding="utf-8") if pgn_path.exists() else None
    if local is not None and not force_refresh:
        digest = _digest(local)
        with _cache_lock:
            if _normalized.get(pgn_path) == digest:
                return local

    store = None
    cache_available = True
    remote_checked = False
    remote = None
    try:
        store = get_store()
        if store:
            remote = store.get(username)
            remote_checked = True
    except Exception:
        cache_available = False
        logging.getLogger(__name__).exception("Unable to read Firestore PGN cache")

    existing = local if local is not None else remote
    if force_refresh or existing is None:
        pgn_text = ChessComClient().fetch_all_pgn(username, existing_pgn="" if force_refresh else (existing or ""))
    else:
        pgn_text = limit_pgn(existing)

    if local != pgn_text:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=pgn_path.parent, delete=False) as tmp:
            tmp.write(pgn_text)
        Path(tmp.name).replace(pgn_path)
    if store and remote_checked and (remote is None or (pgn_text != existing or force_refresh)):
        try:
            store.put(username, pgn_text)
        except Exception:
            logging.getLogger(__name__).exception("Unable to write Firestore PGN cache")
            return pgn_text
    if cache_available:
        _remember(_normalized, pgn_path, _digest(pgn_text), 128)
    return pgn_text


def _normalize_human_color(value: str | None) -> str:
    return "White" if (value or "").strip().lower().startswith("w") else "Black"


def _parse_history(raw: str | None) -> list[dict]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def _play_labels(human_color: str) -> tuple[str, str]:
    if human_color == "White":
        return "Human (White)", "Engine (Black)"
    return "Engine (White)", "Human (Black)"


def _legal_move_options(board: chess.Board) -> list[str]:
    return [board.san(move) for move in board.legal_moves]


def _play_animation_frames(board: chess.Board) -> list[dict]:
    position = board.copy()
    moves = []
    while position.move_stack:
        moves.append(position.pop())
    frames = []
    for move in reversed(moves):
        pieces = [[chess.square_name(move.from_square), chess.square_name(move.to_square)]]
        if position.is_castling(move):
            rank = chess.square_rank(move.from_square)
            kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
            pieces.append([
                chess.square_name(chess.square(7 if kingside else 0, rank)),
                chess.square_name(chess.square(5 if kingside else 3, rank)),
            ])
        frames.append({"svg": chess.svg.board(position, size=420), "pieces": pieces})
        position.push(move)
    return frames


def _append_history(history: list[dict], board: chess.Board, move: chess.Move) -> None:
    san = board.san(move)
    board.push(move)
    try:
        # Keep the displayed score tied to the resulting position.  The
        # native evaluator reports a white-perspective score, so the same
        # meaning is retained for human and engine moves.
        score = _evaluate_position(board)
    finally:
        board.pop()

    history.append({
        "ply": len(history) + 1,
        "move_number": board.fullmove_number,
        "side": "White" if board.turn == chess.WHITE else "Black",
        "san": san,
        "score": score,
    })


def _advance_engine(board: chess.Board, history: list[dict], human_is_white: bool, rng: random.Random, top_k: int) -> chess.Move | None:
    last_move: chess.Move | None = None
    while not board.is_game_over(claim_draw=False) and board.turn != human_is_white:
        move, _ = choose_engine_move(board, rng, top_k)

        _append_history(history, board, move)
        board.push(move)
        last_move = move
    return last_move


def _play_context(
    board: chess.Board,
    history: list[dict],
    human_color: str,
    top_k: int,
    seed: int | None,
    last_move: chess.Move | None,
    message: str = "",
    error: str = "",
) -> dict:
    human_label, engine_label = _play_labels(human_color)
    human_is_white = human_color == "White"
    can_move = board.turn == human_is_white and not board.is_game_over(claim_draw=False)
    legal_move_options = _legal_move_options(board) if can_move else []
    result_summary = None
    if board.is_game_over(claim_draw=False):
        white_label = human_label if human_color == "White" else engine_label
        black_label = engine_label if human_color == "White" else human_label
        result_summary = _result_summary(board.result(claim_draw=False), white=white_label, black=black_label)

    svg, svg_moves = render_board_svgs(board, lastmove=last_move)

    return {
        "board_svg": svg,
        "board_svg_moves": svg_moves,
        "animation_frames": _play_animation_frames(board),
        "legal_move_options": legal_move_options,
        "history": history,
        "history_json": json.dumps(history, ensure_ascii=False),
        "current_fen": board.fen(),
        "human_color": human_color,
        "human_label": human_label,
        "engine_label": engine_label,
        "can_move": can_move,
        "side_to_move": "White" if board.turn == chess.WHITE else "Black",
        "top_k": top_k,
        "seed": seed,
        "message": message,
        "error": error,
        "result_summary": result_summary,
        "game_over": board.is_game_over(claim_draw=False),
    }


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


def _markdown_files() -> list[Path]:
    files = []
    for path in [BASE_DIR / "README.md", BASE_DIR / "engine" / "README.md", BASE_DIR / "docs"]:
        if path.is_file() and path.suffix.lower() == ".md":
            files.append(path)
        elif path.is_dir():
            files.extend(item for item in path.rglob("*.md") if item.is_file())
    return sorted(files, key=lambda item: item.relative_to(BASE_DIR).as_posix().lower())


def _markdown_title(path: Path) -> str:
    relative = path.relative_to(BASE_DIR).as_posix()
    if relative == "engine/README.md":
        return "Engine README"
    if relative == "docs/RL.md":
        return "Re-enforcement Learning"
    return path.stem.replace("_", " ").title()


@app.get("/documentation", response_class=HTMLResponse)
def documentation_index(request: Request):
    documents = [
        {"path": path.relative_to(BASE_DIR).as_posix(), "title": _markdown_title(path)}
        for path in _markdown_files()
    ]
    return templates.TemplateResponse("documentation.html", {
        "request": request,
        "documents": documents,
    })


@app.get("/documentation/{doc_path:path}", response_class=HTMLResponse)
def documentation_page(request: Request, doc_path: str):
    requested = (BASE_DIR / doc_path).resolve()
    allowed = {path.resolve() for path in _markdown_files()}
    if requested not in allowed:
        raise HTTPException(status_code=404, detail="Document not found")
    return templates.TemplateResponse("documentation.html", {
        "request": request,
        "documents": [
            {"path": path.relative_to(BASE_DIR).as_posix(), "title": _markdown_title(path)}
            for path in _markdown_files()
        ],
        "document": {
            "path": requested.relative_to(BASE_DIR).as_posix(),
            "title": _markdown_title(requested),
            "content": requested.read_text(encoding="utf-8"),
        },
    })


def _terminate_current_instance() -> None:
    """Terminate this worker after the reboot response has been sent."""
    os._exit(0)


@app.post("/reboot", response_class=HTMLResponse)
def reboot(background_tasks: BackgroundTasks):
    """Restart the current app instance; Cloud Run replaces it automatically."""
    background_tasks.add_task(_terminate_current_instance)
    return message("Chess Player Analyser", "Restarting application…")


@app.get("/play", response_class=HTMLResponse)
def play(request: Request, human_color: str = "white", top_k: int = 1, seed: str | None = None):
    human_color_n = _normalize_human_color(human_color)
    seed_value = int(seed) if seed and seed.strip().isdigit() else None
    rng = random.Random(seed_value)
    board = chess.Board()
    history: list[dict] = []
    last_move = _advance_engine(board, history, human_color_n == "White", rng, max(1, top_k))
    message = "Engine moved first." if last_move is not None else "New game ready."
    context = _play_context(board, history, human_color_n, max(1, top_k), seed_value, last_move, message=message)
    return templates.TemplateResponse("play.html", {"request": request, **context})


@app.post("/play", response_class=HTMLResponse)
def play_move(
    request: Request,
    current_fen: str = Form(...),
    human_color: str = Form("white"),
    top_k: int = Form(1),
    seed: str | None = Form(None),
    history_json: str | None = Form(None),
    move_uci: str | None = Form(None),
    move_san: str | None = Form(None),
):
    human_color_n = _normalize_human_color(human_color)
    seed_value = int(seed) if seed and seed.strip().isdigit() else None
    rng = random.Random(seed_value)
    board = chess.Board(current_fen)
    history = _parse_history(history_json)
    error = ""
    message = ""
    last_move: chess.Move | None = None

    if move_san or move_uci:
        try:
            if board.turn != (human_color_n == "White"):
                raise ValueError("It is not your turn.")
            if move_uci:
                move = chess.Move.from_uci(move_uci)
                if move not in board.legal_moves:
                    raise ValueError("Illegal move.")
            else:
                move = board.parse_san(move_san)
            san_text = board.san(move)
            _append_history(history, board, move)
            board.push(move)
            last_move = move
            message = f"You played {san_text}."
        except Exception as exc:
            error = str(exc)

    if not error:
        engine_move = _advance_engine(board, history, human_color_n == "White", rng, max(1, top_k))
        if engine_move is not None:
            last_move = engine_move
            message = f"{message} Engine replied." if message else "Engine moved."

    context = _play_context(board, history, human_color_n, max(1, top_k), seed_value, last_move, message=message, error=error)
    return templates.TemplateResponse("play.html", {"request": request, **context})


@app.get("/self-play", response_class=HTMLResponse)
def self_play_page(request: Request):
    return templates.TemplateResponse("self_play.html", _self_play_page_context(request))


@app.post("/self-play", response_class=HTMLResponse)
def self_play_run(
    request: Request,
    games: int = Form(3),
    max_turns: int = Form(100),
    top_k: int = Form(1),
    top_k_score_threshold: str | None = Form("3"),
    forward_material_score_weight: str | None = Form("1.0"),
    max_depth: str | None = Form(None),
    workers: str | None = Form(None),
    seed: str | None = Form(None),
    run_name: str | None = Form(None),
    fen: str | None = Form(None),
    white_legal_moves_weight: str | None = Form(None),
    white_material_score_weight: str | None = Form(None),
    white_forward_score_weight: str | None = Form(None),
    black_legal_moves_weight: str | None = Form(None),
    black_material_score_weight: str | None = Form(None),
    black_forward_score_weight: str | None = Form(None),
):
    fen = fen.strip() if fen and fen.strip() else None
    try:
        workers_value = int(workers) if workers and workers.strip() else None
    except ValueError:
        workers_value = None
    try:
        seed_value = int(seed) if seed and seed.strip() else None
    except ValueError:
        seed_value = None
    top_k_threshold_value = _parse_optional_float(top_k_score_threshold)
    forward_material_weight_value = _parse_optional_float(forward_material_score_weight)
    try:
        max_depth_value = int(max_depth) if max_depth and max_depth.strip() else DEFAULT_SELF_PLAY_MAX_DEPTH
    except ValueError:
        max_depth_value = DEFAULT_SELF_PLAY_MAX_DEPTH
    config = SelfPlayConfig(
        games=max(1, games),
        max_turns=max(2, max_turns),
        top_k=max(1, top_k),
        top_k_score_threshold=(
            max(0.0, top_k_threshold_value)
            if top_k_threshold_value is not None
            else None
        ),
        forward_material_score_weight=(forward_material_weight_value if forward_material_weight_value is not None else 1.0),
        max_depth=max(1, max_depth_value),
        workers=(max(1, workers_value) if workers_value else None),
        seed=seed_value,
        run_name=run_name.strip() if run_name and run_name.strip() else None,
        fen=fen,
        white_legal_moves_weight=_parse_optional_float(white_legal_moves_weight),
        white_material_score_weight=_parse_optional_float(white_material_score_weight),
        white_forward_score_weight=_parse_optional_float(white_forward_score_weight),
        black_legal_moves_weight=_parse_optional_float(black_legal_moves_weight),
        black_material_score_weight=_parse_optional_float(black_material_score_weight),
        black_forward_score_weight=_parse_optional_float(black_forward_score_weight),
    )
    recent_games = run_self_play(config)
    for game in recent_games:
        game.termination_display = display_termination_label(game.termination)
    page_context = _self_play_page_context(request)
    page_context["recent_games"] = recent_games
    page_context["config"] = config
    return templates.TemplateResponse("self_play.html", page_context)


@app.post("/self-play/delete-all", response_class=HTMLResponse)
def self_play_delete_all(request: Request):
    deleted = 0
    try:
        from app.neo4j_store import Neo4jStore

        with Neo4jStore() as store:
            deleted = store.delete_self_play_games()
    except Exception as exc:
        return templates.TemplateResponse("self_play.html", {
            **_self_play_page_context(request, notice=f"Delete failed: {exc}"),
            "delete_error": str(exc),
        }, status_code=500)

    notice = f"Deleted {deleted} saved self-play game(s)."
    return templates.TemplateResponse("self_play.html", _self_play_page_context(request, notice=notice))


@app.post("/self-play/players/delete-all", response_class=HTMLResponse)
def self_play_players_delete_all(request: Request):
    deleted = 0
    try:
        from app.neo4j_store import Neo4jStore

        with Neo4jStore() as store:
            deleted = store.delete_self_play_players()
    except Exception as exc:
        rows = load_self_play_results(limit=None)
        df = self_play_to_dataframe(rows)
        roster = load_current_player_roster()
        stats = player_overview(df)
        stats_by_id = {row.player_id: row for row in stats.itertuples(index=False)}
        players = []
        for player in roster:
            row = stats_by_id.get(player.player_id)
            players.append({
                "player_id": player.player_id,
                "name": player.name,
                "description": player.description,
                "legal_moves_weight": player.legal_moves_weight,
                "material_score_weight": player.material_score_weight,
                "forward_score_weight": player.forward_score_weight,
                "games": int(getattr(row, "games", 0) or 0),
                "wins": int(getattr(row, "wins", 0) or 0),
                "draws": int(getattr(row, "draws", 0) or 0),
                "losses": int(getattr(row, "losses", 0) or 0),
                "score_pct": float(getattr(row, "score_pct", 0.0) or 0.0),
                "white_games": int(getattr(row, "white_games", 0) or 0),
                "black_games": int(getattr(row, "black_games", 0) or 0),
                "elo": float(getattr(row, "elo", _self_play_elo_baseline()) or _self_play_elo_baseline()),
            })
        return templates.TemplateResponse("self_play_players.html", {
            "request": request,
            "players": players,
            "notice": f"Delete failed: {exc}",
        }, status_code=500)

    rows = load_self_play_results(limit=None)
    df = self_play_to_dataframe(rows)
    roster = load_current_player_roster()
    stats = player_overview(df)
    stats_by_id = {row.player_id: row for row in stats.itertuples(index=False)}
    players = []
    for player in roster:
        row = stats_by_id.get(player.player_id)
        players.append({
            "player_id": player.player_id,
            "name": player.name,
            "description": player.description,
            "legal_moves_weight": player.legal_moves_weight,
            "material_score_weight": player.material_score_weight,
            "forward_score_weight": player.forward_score_weight,
            "games": int(getattr(row, "games", 0) or 0),
            "wins": int(getattr(row, "wins", 0) or 0),
            "draws": int(getattr(row, "draws", 0) or 0),
            "losses": int(getattr(row, "losses", 0) or 0),
            "score_pct": float(getattr(row, "score_pct", 0.0) or 0.0),
            "white_games": int(getattr(row, "white_games", 0) or 0),
            "black_games": int(getattr(row, "black_games", 0) or 0),
            "elo": float(getattr(row, "elo", _self_play_elo_baseline()) or _self_play_elo_baseline()),
        })

    notice = f"Deleted {deleted} saved self-play player(s)."
    return templates.TemplateResponse("self_play_players.html", {
        "request": request,
        "players": players,
        "notice": notice,
    })


@app.post("/self-play/start")
def self_play_start(
    games: int = Form(3),
    max_turns: int = Form(100),
    top_k: int = Form(1),
    top_k_score_threshold: str | None = Form("3"),
    forward_material_score_weight: str | None = Form("1.0"),
    max_depth: str | None = Form(None),
    workers: str | None = Form(None),
    seed: str | None = Form(None),
    run_name: str | None = Form(None),
    fen: str | None = Form(None),
    white_legal_moves_weight: str | None = Form(None),
    white_material_score_weight: str | None = Form(None),
    white_forward_score_weight: str | None = Form(None),
    black_legal_moves_weight: str | None = Form(None),
    black_material_score_weight: str | None = Form(None),
    black_forward_score_weight: str | None = Form(None),
    opponent_mode: str = Form("native"),
    lichess_ai_level: int = Form(5),
    lichess_clock_limit: int = Form(180),
    lichess_clock_increment: int = Form(2),
    lichess_play_as_white: str | None = Form("random"),
    lichess_api_token: str | None = Form(None),
):
    fen = fen.strip() if fen and fen.strip() else None
    try:
        workers_value = int(workers) if workers and workers.strip() else None
    except ValueError:
        workers_value = None
    try:
        seed_value = int(seed) if seed and seed.strip() else None
    except ValueError:
        seed_value = None
    top_k_threshold_value = _parse_optional_float(top_k_score_threshold)
    forward_material_weight_value = _parse_optional_float(forward_material_score_weight)
    try:
        max_depth_value = int(max_depth) if max_depth and max_depth.strip() else DEFAULT_SELF_PLAY_MAX_DEPTH
    except ValueError:
        max_depth_value = DEFAULT_SELF_PLAY_MAX_DEPTH
    mode = opponent_mode.strip().lower() if opponent_mode else "native"
    if mode not in {"native", "lichess"}:
        raise HTTPException(status_code=400, detail="Unsupported self-play opponent mode.")
    submitted_token = lichess_api_token.strip() if lichess_api_token and lichess_api_token.strip() else None
    if mode == "lichess" and not (os.getenv("LICHESS_API_TOKEN") or os.getenv("LICHESS_TOKEN") or submitted_token):
        raise HTTPException(status_code=400, detail="LICHESS_API_TOKEN is required for Lichess AI self-play.")
    play_as_white_raw = str(lichess_play_as_white).strip().lower() if lichess_play_as_white is not None else "random"
    if play_as_white_raw in {"", "random", "auto"}:
        play_as_white: bool | None = None
    elif play_as_white_raw in {"1", "true", "yes", "on", "white"}:
        play_as_white = True
    elif play_as_white_raw in {"0", "false", "no", "off", "black"}:
        play_as_white = False
    else:
        raise HTTPException(status_code=400, detail="Unsupported Lichess color selection.")
    config = SelfPlayConfig(
        games=max(1, games),
        max_turns=max(2, max_turns),
        top_k=max(1, top_k),
        top_k_score_threshold=(
            max(0.0, top_k_threshold_value)
            if top_k_threshold_value is not None
            else None
        ),
        forward_material_score_weight=(forward_material_weight_value if forward_material_weight_value is not None else 1.0),
        max_depth=max(1, max_depth_value),
        workers=(max(1, workers_value) if workers_value else None),
        seed=seed_value,
        run_name=run_name.strip() if run_name and run_name.strip() else None,
        fen=fen,
        white_legal_moves_weight=_parse_optional_float(white_legal_moves_weight),
        white_material_score_weight=_parse_optional_float(white_material_score_weight),
        white_forward_score_weight=_parse_optional_float(white_forward_score_weight),
        black_legal_moves_weight=_parse_optional_float(black_legal_moves_weight),
        black_material_score_weight=_parse_optional_float(black_material_score_weight),
        black_forward_score_weight=_parse_optional_float(black_forward_score_weight),
        opponent_mode=mode,
        lichess_ai_level=min(8, max(1, lichess_ai_level)),
        lichess_clock_limit=max(1, lichess_clock_limit),
        lichess_clock_increment=max(0, lichess_clock_increment),
        lichess_play_as_white=play_as_white,
        lichess_api_token=submitted_token,
    )
    return JSONResponse(start_self_play_job(config))


@app.get("/rl", response_class=HTMLResponse)
def rl_page(request: Request):
    return templates.TemplateResponse("rl.html", _rl_page_context(request))


@app.post("/rl/start", response_class=HTMLResponse)
def rl_start(
    request: Request,
    preset: str = Form("standard"),
    episodes: str | None = Form(None),
    max_turns: str | None = Form(None),
    batch_size: str | None = Form(None),
    replay_capacity: str | None = Form(None),
    self_play_workers: str | None = Form(None),
    run_name: str | None = Form(None),
    learning_rate: str | None = Form(None),
    policy_hidden_dim: str | None = Form(None),
    value_hidden_dim: str | None = Form(None),
    temperature: str | None = Form(None),
    exploration: str | None = Form(None),
    eval_games: str | None = Form(None),
    seed: str | None = Form(None),
    save_path: str | None = Form(None),
    samples_path: str | None = Form(None),
    load_path: str | None = Form(None),
):
    preset_name = preset if preset in RL_PRESETS else "standard"
    config = _rl_config_from_form(
        preset=preset_name,
        episodes=episodes,
        max_turns=max_turns,
        batch_size=batch_size,
        replay_capacity=replay_capacity,
        self_play_workers=self_play_workers,
        run_name=run_name,
        learning_rate=learning_rate,
        policy_hidden_dim=policy_hidden_dim,
        value_hidden_dim=value_hidden_dim,
        temperature=temperature,
        exploration=exploration,
        eval_games=eval_games,
        seed=seed,
    )
    status = RL_HUB.start(
        config,
        preset=preset_name,
        save_path=(Path(save_path) if save_path and save_path.strip() else None),
        samples_path=(Path(samples_path) if samples_path and samples_path.strip() else None),
        load_path=(Path(load_path) if load_path and load_path.strip() else None),
    )
    notice = f"RL run {status.job_id[:8]} started in {status.state} state."
    return templates.TemplateResponse("rl.html", _rl_page_context(request, notice=notice))


@app.get("/rl/status")
def rl_status():
    status = RL_HUB.get()
    return JSONResponse(asdict(status) if status is not None else {"state": "idle"})


@app.get("/self-play/log/{job_id}")
def self_play_log(job_id: str):
    log_path = SELF_PLAY_JOBS_DIR / f"{job_id}.log"
    if not log_path.exists():
        return message("Chess Player Analyser", "Log not found", 404)
    return FileResponse(log_path, media_type="text/plain")


@app.get("/self-play/status/{job_id}")
def self_play_status(job_id: str):
    headers = {"Cache-Control": "no-store"}
    prune_old_jobs()
    job = load_self_play_job(job_id)
    if job is None:
        return JSONResponse(
            {"job_id": job_id, "state": "missing"}, status_code=404, headers=headers
        )
    return JSONResponse(job, headers=headers)


@app.websocket("/self-play/ws/{job_id}")
async def self_play_ws(websocket: WebSocket, job_id: str) -> None:
    """Push job status the instant a worker reports it, instead of the
    browser polling /self-play/status on a timer -- we already have a live
    socket connection carrying every update into the job hub."""
    await websocket.accept()
    hub = get_job_hub()
    loop = asyncio.get_event_loop()

    job, version = hub.get_job_version(job_id)
    if job is None:
        await websocket.send_json({"job_id": job_id, "state": "missing"})
        await websocket.close()
        return

    try:
        await websocket.send_json(job)
        while job.get("state") not in ("completed", "failed"):
            job, new_version = await loop.run_in_executor(
                None, hub.wait_for_update, job_id, version, 30.0
            )
            if job is None:
                await websocket.send_json({"job_id": job_id, "state": "missing"})
                break
            if new_version == version:
                continue  # wait_for_update timed out with no change; keep waiting
            version = new_version
            await websocket.send_json(job)
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await websocket.close()
        except RuntimeError:
            pass


@app.get("/self-play/analysis", response_class=HTMLResponse)
def self_play_analysis(request: Request):
    rows = load_self_play_results(limit=None)
    df = self_play_to_dataframe(rows)
    elo = estimate_side_elos(df)
    summary = self_play_summary(df)
    summary["black_win_pct"] = max(0.0, 1.0 - summary["white_win_pct"] - summary["draw_pct"])
    return templates.TemplateResponse("self_play_analysis.html", {
        "request": request,
        "summary": summary,
        "elo": elo,
        "charts": _make_self_play_charts(df) if not df.empty else {},
    })


@app.get("/self-play/terminations", response_class=HTMLResponse)
def self_play_terminations(request: Request):
    rows = load_self_play_results(limit=None)
    df = self_play_to_dataframe(rows)
    terminations = _self_play_termination_table(df)
    summary = self_play_summary(df)
    summary["black_win_pct"] = max(0.0, 1.0 - summary["white_win_pct"] - summary["draw_pct"])
    return templates.TemplateResponse("self_play_terminations.html", {
        "request": request,
        "summary": summary,
        "terminations": terminations.to_dict(orient="records"),
    })


@app.get("/self-play/terminations/{termination_key}", response_class=HTMLResponse)
def self_play_termination(request: Request, termination_key: str):
    rows = load_self_play_results(limit=None)
    df = self_play_to_dataframe(rows)
    if df.empty:
        raise HTTPException(status_code=404, detail="No self-play results available")

    term_df = df[df["termination"] == termination_key].copy()
    if term_df.empty:
        raise HTTPException(status_code=404, detail="Termination not found")

    overview = {
        "termination": termination_key,
        "termination_display": display_termination_label(termination_key),
        "games": int(len(term_df)),
        "avg_turns": float(term_df["turns"].mean()),
        "white_win_pct": float(term_df["white_won"].mean()),
        "draw_pct": float(term_df["is_draw"].mean()),
        "black_win_pct": float(term_df["black_won"].mean()),
    }
    recent = term_df.sort_values("played_at", ascending=False).copy()
    recent = recent[[
        "played_at",
        "run_id",
        "index",
        "white_player_id",
        "white_player_name",
        "black_player_id",
        "black_player_name",
        "result",
        "turns",
        "final_score",
        "outcome",
    ]]
    return templates.TemplateResponse("self_play_termination.html", {
        "request": request,
        "overview": overview,
        "games": recent.to_dict(orient="records"),
    })


@app.get("/self-play/analysis.csv")
def self_play_analysis_csv():
    rows = load_self_play_results(limit=None)
    df = self_play_to_dataframe(rows)
    return _self_play_csv_response(self_play_export_dataframe(df))


@app.get("/self-play/players", response_class=HTMLResponse)
def self_play_players(request: Request):
    rows = load_self_play_results(limit=None)
    df = self_play_to_dataframe(rows)
    roster = load_current_player_roster()
    stats = player_overview(df)
    stats_by_id = {row.player_id: row for row in stats.itertuples(index=False)}
    players = []
    for player in roster:
        row = stats_by_id.get(player.player_id)
        players.append({
            "player_id": player.player_id,
            "name": player.name,
            "description": player.description,
            "legal_moves_weight": player.legal_moves_weight,
            "material_score_weight": player.material_score_weight,
            "forward_score_weight": player.forward_score_weight,
            "games": int(getattr(row, "games", 0) or 0),
            "wins": int(getattr(row, "wins", 0) or 0),
            "draws": int(getattr(row, "draws", 0) or 0),
            "losses": int(getattr(row, "losses", 0) or 0),
            "score_pct": float(getattr(row, "score_pct", 0.0) or 0.0),
            "white_games": int(getattr(row, "white_games", 0) or 0),
            "black_games": int(getattr(row, "black_games", 0) or 0),
            "elo": float(getattr(row, "elo", _self_play_elo_baseline()) or _self_play_elo_baseline()),
        })
    players.sort(key=lambda player: (player["score_pct"], player["games"], player["elo"]), reverse=True)
    return templates.TemplateResponse("self_play_players.html", {
        "request": request,
        "players": players,
        "charts": _make_player_weight_charts(players),
    })


@app.get("/self-play/players/{player_id}", response_class=HTMLResponse)
def self_play_player(request: Request, player_id: str):
    player = next((p for p in load_current_player_roster() if p.player_id == player_id), None)
    if player is None:
        raise HTTPException(status_code=404, detail="Player not found")

    rows = load_self_play_results(limit=None)
    df = self_play_to_dataframe(rows)
    detail = player_detail(df, player_id)
    timeline = player_timeline(df, player_id)
    overview = detail["overview"] or {
        "player_id": player.player_id,
        "player_name": player.name,
        "player_description": player.description,
        "games": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "score_pct": 0.0,
        "white_games": 0,
        "black_games": 0,
        "elo": _self_play_elo_baseline(),
    }
    games_df = detail["games"]
    games = games_df.to_dict(orient="records") if not games_df.empty else []
    return templates.TemplateResponse("self_play_player.html", {
        "request": request,
        "player": player,
        "overview": overview,
        "games": games,
        "timeline_chart": _make_player_timeline_chart(timeline, player.name),
    })


@app.get("/games", response_class=HTMLResponse)
def list_games(request: Request, username: str, force_refresh: str | None = None):
    username = username.strip()
    pgn_text = _ensure_pgn(username, bool(force_refresh))
    games = _cached_summaries(pgn_text, username)
    return templates.TemplateResponse("games.html", {
        "request": request,
        "username": username,
        "games": games,
    })


@app.get("/games/{username}/{index}", response_class=HTMLResponse)
def view_game(request: Request, username: str, index: int):
    username = username.strip()
    pgn_text = _ensure_pgn(username)
    detail = load_game_detail(pgn_text, index, username=username)
    summaries = _cached_summaries(pgn_text, username)
    total = len(summaries)
    positions_data = [asdict(pos) for pos in detail.positions] if detail else []
    return templates.TemplateResponse("game.html", {
        "request": request,
        "username": username,
        "index": index,
        "total": total,
        "detail": detail,
        "positions_data": positions_data,
    })


@app.get("/self-play/view/{run_id}/{index}", response_class=HTMLResponse)
def view_self_play_game(request: Request, run_id: str, index: int):
    row = load_self_play_result(run_id, index)
    if row is None:
        return templates.TemplateResponse("game.html", {
            "request": request,
            "username": "Self-play",
            "index": index,
            "total": 0,
            "detail": None,
            "positions_data": [],
            "back_url": "/self-play",
            "back_label": "Back to self-play",
        })

    detail = load_game_detail(row["pgn"], 1)
    positions_data = [asdict(pos) for pos in detail.positions] if detail else []
    turn_durations = row.get("turn_durations_seconds") or []
    for position in positions_data:
        ply = position.get("ply", 0)
        position["move_duration_seconds"] = (
            turn_durations[ply - 1]
            if ply > 0 and ply - 1 < len(turn_durations)
            else None
        )
    game_summary = {
        "status": row.get("outcome") or "",
        "winner": row.get("winner") or "",
        "loser": row.get("loser") or "",
        "termination": row.get("termination") or "",
        "termination_display": display_termination_label(row.get("termination")),
        "white_weights": row.get("white_weights"),
        "black_weights": row.get("black_weights"),
        "duration_seconds": row.get("duration_seconds"),
        "evaluations": row.get("evaluations"),
        "evaluations_per_move": row.get("evaluations_per_move"),
    }
    return templates.TemplateResponse("game.html", {
        "request": request,
        "username": f"Self-play {run_id}",
        "index": index,
        "total": 1,
        "detail": detail,
        "positions_data": positions_data,
        "back_url": "/self-play",
        "back_label": "Back to self-play",
        "game_summary": game_summary,
    })


@app.post("/analyse", response_class=HTMLResponse)
def analyse(
    request: Request,
    username: str = Form(...),
    timezone: str = Form("America/New_York"),
    breakpoint_iso: str | None = Form(None),
    force_refresh: str | None = Form(None),
):
    username = username.strip()
    _, csv_path = _cached_paths(username)
    if not username:
        raise HTTPException(status_code=400, detail="Enter a Chess.com username.")
    try:
        pgn_text = _ensure_pgn(username, bool(force_refresh))
    except Exception as exc:
        logging.getLogger(__name__).exception("Chess archive retrieval failed")
        raise HTTPException(status_code=502, detail="Unable to retrieve the Chess.com archive. Check the username and retry.") from exc

    key = (csv_path, username, timezone, breakpoint_iso, _digest(pgn_text))
    with _cache_lock:
        cached = _reports.get(key)
    now = pd.Timestamp.now(tz="UTC")
    if cached is not None and not force_refresh and now < cached[0]:
        report = cached[1]
        return templates.TemplateResponse("user.html", {"request": request, **report})

    try:
        df = parse_pgn_to_dataframe(pgn_text, username=username, tz_name=timezone)
    except Exception as exc:
        logging.getLogger(__name__).exception("Chess archive parsing failed")
        raise HTTPException(status_code=422, detail="Unable to parse the archive or timezone.") from exc
    if df.empty:
        raise HTTPException(status_code=404, detail="No completed games found in this archive. Try refreshing from Chess.com.")
    df.to_csv(csv_path, index=False)

    _maybe_save_to_neo4j(username, df)

    summary = summarize(df)
    charts = _make_charts(df)
    prepost = prepost_breakpoint(df, breakpoint_iso, label="breakpoint")
    prepost_rows = prepost.to_dict(orient="records") if not prepost.empty else []

    report = {
        "username": username,
        "timezone": timezone,
        "breakpoint_iso": breakpoint_iso,
        "summary": summary,
        "charts": charts,
        "prepost_rows": prepost_rows,
    }
    # Expire the report as soon as a game leaves the rolling 30-day charts.
    timestamps = pd.to_datetime(df["utc_datetime"], utc=True, errors="coerce")
    expiry = timestamps + pd.Timedelta(days=30)
    next_change = timestamps[timestamps > now].min()
    changes = (expiry[expiry >= now].min(), next_change)
    expires_at = min((t for t in changes if pd.notna(t)), default=now + pd.Timedelta(days=30))
    _remember(_reports, key, (expires_at, report))
    return templates.TemplateResponse("user.html", {"request": request, **report})
