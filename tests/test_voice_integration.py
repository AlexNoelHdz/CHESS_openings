"""Integration tests for the voice layer (chess adapter + Vapi webhook).

External dependencies (Stockfish engine, XGBoost model, Pygame display, and the
historical dataset) are mocked or omitted so the suite stays fast.
"""

import json
import sys
import threading
import time
from pathlib import Path

import chess
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice.chess_adapter import (
    DEFAULT_GREETING_ES,
    ChessAdapter,
    MoveInterpretationError,
    normalize_move,
    spoken_san_es,
)
from voice.vapi_server import create_app


class FakeOpenings:
    """Stand-in for OpeningsIA with no dataset and no engine."""

    def __init__(self, book_moves=None):
        self.df_hist_moves = pd.DataFrame()
        self.df_hist_moves_filter = pd.DataFrame()
        self.opening_shortname = "Test Opening"
        self.book_moves = book_moves or {}
        self.filtered_with = []
        self.restart_game = False

    def get_unique_opening_moves(self, turn, fullmove_number):
        turn_str = "0w" if turn else "1b"
        column = f"{turn_str}_{fullmove_number}"
        return self.book_moves.get(column), column

    def select_move_by_weighted_choice(self, weights):
        return weights[0][0]

    def filter_openings_by_played_move(self, column, move):
        self.filtered_with.append((column, move))


def make_adapter(board=None, human_is_white=True, openings=None):
    adapter = ChessAdapter(inline=True)
    adapter.attach(
        board=board or chess.Board(),
        openings_ia=openings or FakeOpenings(),
        human_is_white=human_is_white,
        model=None,
        engine=None,
        displayed_board=None,
    )
    return adapter


# ---------------------------------------------------------------------------
# Move normalization (SAN / UCI / English / Spanish)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spoken,expected_uci", [
    ("Nf3", "g1f3"),
    ("nf3", "g1f3"),
    ("e4", "e2e4"),
    ("e2e4", "e2e4"),
    ("Knight to f3", "g1f3"),
    ("Pawn to e4", "e2e4"),
    ("caballo a efe tres", "g1f3"),
    ("Caballo a efe tres.", "g1f3"),
    ("peon a e cuatro", "e2e4"),
    ("pe\u00f3n a e cuatro", "e2e4"),
    ("de cuatro", "d2d4"),
])
def test_normalize_move_variants(spoken, expected_uci):
    board = chess.Board()
    assert normalize_move(board, spoken) == chess.Move.from_uci(expected_uci)


def test_normalize_spanish_castling():
    board = chess.Board("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    assert normalize_move(board, "enroque corto") == board.parse_san("O-O")
    with pytest.raises(MoveInterpretationError) as exc:
        normalize_move(board, "enroque")
    assert exc.value.kind == "ambiguous"


# ---------------------------------------------------------------------------
# play_move tool
# ---------------------------------------------------------------------------

def test_valid_san_move_executes_and_opponent_responds():
    adapter = make_adapter()
    result = adapter.submit("play_move", {"move": "e4"})
    assert result["success"] is True
    assert result["player_move"] == "e4"
    assert result["player_color"] == "white"
    assert result["position_after_player_move"]["fen"].split()[1] == "b"
    assert result["opponent_move"]["san"]  # opponent answered
    assert result["turn"] == "white"  # back to the human
    assert adapter.board.ply() == 2


def test_illegal_move_rejected_and_board_preserved():
    adapter = make_adapter()
    fen_before = adapter.board.fen()
    result = adapter.submit("play_move", {"move": "Ke2"})
    assert result["success"] is False
    assert result["error_type"] == "illegal"
    assert adapter.board.fen() == fen_before


def test_ambiguous_move_rejected_and_board_preserved():
    board = chess.Board("k7/8/8/8/8/8/8/K1N1N3 w - - 0 1")  # both knights reach d3
    adapter = make_adapter(board=board)
    fen_before = board.fen()
    result = adapter.submit("play_move", {"move": "Nd3"})
    assert result["success"] is False
    assert result["error_type"] == "ambiguous"
    assert board.fen() == fen_before

    result_nl = adapter.submit("play_move", {"move": "knight to d3"})
    assert result_nl["success"] is False
    assert result_nl["error_type"] == "ambiguous"
    assert board.fen() == fen_before


def test_rejects_move_when_not_players_turn():
    adapter = make_adapter(human_is_white=False)  # white (machine) to move
    result = adapter.submit("play_move", {"move": "e5"})
    assert result["success"] is False
    assert "turn" in result["error"].lower()


def test_opponent_uses_opening_book_when_available():
    openings = FakeOpenings(book_moves={"1b_1": [("e5", 10)]})
    adapter = make_adapter(openings=openings)
    result = adapter.submit("play_move", {"move": "e4"})
    assert result["opponent_move"]["san"] == "e5"
    assert result["opponent_move"]["source"] == "opening_book"


def test_game_over_handling():
    # Fool's mate: human plays black and mates with Qh4#.
    board = chess.Board()
    for san in ("f3", "e5", "g4"):
        board.push_san(san)
    adapter = make_adapter(board=board, human_is_white=False)
    result = adapter.submit("play_move", {"move": "Qh4"})
    assert result["success"] is True
    assert result["game_over"] is True
    assert result["result"] == "0-1"
    assert result["opponent_move"] is None

    after = adapter.submit("play_move", {"move": "e4"})
    assert after["success"] is False
    assert after["game_over"] is True


# ---------------------------------------------------------------------------
# analyze_position / get_game_state / get_opening_info
# ---------------------------------------------------------------------------

def test_analyze_position_does_not_mutate_board():
    adapter = make_adapter()
    fen_before = adapter.board.fen()
    result = adapter.submit("analyze_position", {})
    assert result["success"] is True
    assert adapter.board.fen() == fen_before
    assert result["material"] == {"white": 39, "black": 39, "balance": 0}
    assert "engine_evaluation" in result["unavailable_metrics"]  # engine mocked out
    assert "prediction" in result["unavailable_metrics"]


def test_get_game_state_reports_board():
    adapter = make_adapter()
    adapter.board.push_san("e4")
    adapter.board.push_san("e5")
    state = adapter.submit("get_game_state", {})
    assert state["success"] is True
    assert state["move_history_san"] == ["e4", "e5"]
    assert state["side_to_move"] == "white"
    assert state["game_over"] is False
    assert "Nf3" in state["legal_moves_san"]


def test_get_opening_info_reports_theory_status():
    openings = FakeOpenings(book_moves={"0w_1": [("e4", 5)]})
    openings.df_hist_moves_filter = pd.DataFrame({"0w_1": ["e4", "e4", "d4"]})
    adapter = make_adapter(openings=openings)
    info = adapter.submit("get_opening_info", {})
    assert info["success"] is True
    assert info["in_opening_theory"] is True
    moves = {c["move"]: c["historical_frequency"] for c in info["common_continuations"]}
    assert moves["e4"] == pytest.approx(0.667, abs=1e-3)


# ---------------------------------------------------------------------------
# Vapi webhook
# ---------------------------------------------------------------------------

SECRET = "test-secret"


def vapi_payload(call_id, name, arguments):
    return {
        "message": {
            "type": "tool-calls",
            "toolCallList": [
                {"id": call_id, "type": "function",
                 "function": {"name": name, "arguments": arguments}}
            ],
        }
    }


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("VAPI_WEBHOOK_SECRET", SECRET)
    adapter = make_adapter()
    app = create_app(adapter)
    test_client = TestClient(app)
    test_client.adapter = adapter
    return test_client


def test_webhook_parses_request_and_serializes_response(client):
    response = client.post(
        "/vapi/webhook",
        json=vapi_payload("call-1", "play_move", {"move": "e4"}),
        headers={"x-vapi-secret": SECRET},
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert results[0]["toolCallId"] == "call-1"
    assert isinstance(results[0]["result"], str)  # Vapi requires a serialized string
    payload = json.loads(results[0]["result"])
    assert payload["success"] is True
    assert payload["player_move"] == "e4"


def test_webhook_supports_string_arguments(client):
    response = client.post(
        "/vapi/webhook",
        json=vapi_payload("call-str", "play_move", json.dumps({"move": "d4"})),
        headers={"x-vapi-secret": SECRET},
    )
    payload = json.loads(response.json()["results"][0]["result"])
    assert payload["success"] is True
    assert payload["player_move"] == "d4"


def test_webhook_rejects_invalid_tool(client):
    response = client.post(
        "/vapi/webhook",
        json=vapi_payload("call-2", "rm_dash_rf", {"cmd": "format c:"}),
        headers={"x-vapi-secret": SECRET},
    )
    assert response.status_code == 200
    entry = response.json()["results"][0]
    assert entry["toolCallId"] == "call-2"
    assert "Unsupported tool" in entry["error"]
    assert "result" not in entry


def test_webhook_deduplicates_repeated_tool_calls(client):
    payload = vapi_payload("dup-1", "play_move", {"move": "e4"})
    first = client.post("/vapi/webhook", json=payload, headers={"x-vapi-secret": SECRET})
    ply_after_first = client.adapter.board.ply()
    second = client.post("/vapi/webhook", json=payload, headers={"x-vapi-secret": SECRET})
    assert client.adapter.board.ply() == ply_after_first  # executed exactly once
    assert first.json() == second.json()


def test_webhook_rejects_unauthorized_requests(client):
    payload = vapi_payload("call-3", "get_game_state", {})
    missing = client.post("/vapi/webhook", json=payload)
    wrong = client.post("/vapi/webhook", json=payload, headers={"x-vapi-secret": "nope"})
    assert missing.status_code == 401
    assert wrong.status_code == 401


def test_webhook_ignores_non_tool_messages(client):
    response = client.post(
        "/vapi/webhook",
        json={"message": {"type": "status-update", "status": "ended"}},
        headers={"x-vapi-secret": SECRET},
    )
    assert response.status_code == 200
    assert response.json() == {"results": []}


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["game_attached"] is True


def test_web_view_and_state_endpoints(client, monkeypatch):
    page = client.get("/")
    assert page.status_code == 200
    assert "Chess Voice Coach" in page.text
    assert 'id="mic"' in page.text

    state = client.get("/state").json()
    assert state["success"] is True
    assert state["fen"].startswith("rnbqkbnr/")

    monkeypatch.setenv("VAPI_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("VAPI_ASSISTANT_ID", "asst-test")
    config = client.get("/config").json()
    assert config == {"vapi_public_key": "pk-test", "vapi_assistant_id": "asst-test"}


# ---------------------------------------------------------------------------
# New game and call context (web view)
# ---------------------------------------------------------------------------

def test_new_game_endpoint_restarts_with_requested_color(client):
    adapter = client.adapter
    old_openings = adapter.openings_ia

    def fake_main_loop():  # mirrors play_chess.py: wait for the flag, then attach a new game
        deadline = time.time() + 5
        while not old_openings.restart_game and time.time() < deadline:
            time.sleep(0.01)
        color = adapter.consume_requested_color()
        adapter.attach(board=chess.Board(), openings_ia=FakeOpenings(), human_is_white=color != "b")

    threading.Thread(target=fake_main_loop, daemon=True).start()
    adapter.board.push_san("e4")
    body = client.post("/game/new", json={"color": "black"}).json()
    assert body["success"] is True
    assert body["player_color"] == "black"
    assert body["ply"] == 0


def test_new_game_rejects_invalid_color():
    adapter = make_adapter()
    result = adapter.submit("new_game", {"color": "purple"})
    assert result["success"] is False
    assert adapter.openings_ia.restart_game is False


def test_queued_command_from_previous_game_is_not_executed():
    adapter = ChessAdapter(command_timeout=5)
    old_board = chess.Board()
    adapter.attach(board=old_board, openings_ia=FakeOpenings(), human_is_white=True)
    result = {}
    worker = threading.Thread(target=lambda: result.update(adapter.submit("play_move", {"move": "e4"})))
    worker.start()
    while adapter._queue.empty():
        time.sleep(0.01)
    new_board = chess.Board()
    adapter.attach(board=new_board, openings_ia=FakeOpenings(), human_is_white=True)  # restart
    adapter.process_pending()
    worker.join(5)
    assert result["success"] is False
    assert "restarted" in result["error"]
    assert old_board.ply() == 0 and new_board.ply() == 0


def test_call_context_greeting_matches_game_state():
    fresh = make_adapter().submit("call_context", {})
    assert fresh["firstMessage"] == DEFAULT_GREETING_ES
    assert fresh["variableValues"]["player_color"] == "blancas"

    openings = FakeOpenings(book_moves={"0w_1": [("Nf3", 10)]})
    as_black = make_adapter(human_is_white=False, openings=openings)
    as_black.ensure_opponent_opening_move()
    context = as_black.submit("call_context", {})
    assert "juegas con negras" in context["firstMessage"]
    assert "caballo a efe tres" in context["firstMessage"]
    assert context["variableValues"]["moves"] == "1. Nf3"


@pytest.mark.parametrize("san,spoken", [
    ("Nf3", "caballo a efe tres"),
    ("exd5", "peón e captura en de cinco"),
    ("O-O", "enroque corto"),
    ("Qxh7#", "dama captura en hache siete, jaque mate"),
    ("e8=Q+", "peón a e ocho, corona dama, jaque"),
])
def test_spoken_san_es(san, spoken):
    assert spoken_san_es(san) == spoken
