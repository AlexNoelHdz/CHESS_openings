import chess
import chess.engine
from chessboard import display
import os
import pickle
import sys
import time
from openings_ialex import OpeningsIA
from utils import clean_console

# Load local secrets from .env (gitignored). Falls back to process env vars.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Descargar y extraer toda la carpeta en ./stockfish
# https://stockfishchess.org/download/windows/
stockfish_path = "./stockfish/stockfish-windows-x86-64.exe"

# Determina si el juego estará generando openings random o los pedirá al usuario
RANDOM_OPENINGS = True

# Voice mode: moves arrive from the Vapi webhook instead of the console.
VOICE_MODE = "--voice" in sys.argv or os.environ.get("CHESS_VOICE_MODE", "").lower() in ("1", "true", "yes")
# In voice mode the web view (http://127.0.0.1:8000/) is the board, so the Pygame window is opt-in.
SHOW_PYGAME_BOARD = (
    not VOICE_MODE
    or "--pygame" in sys.argv
    or os.environ.get("CHESS_PYGAME_BOARD", "").lower() in ("1", "true", "yes")
)
MODEL_PATH = "./pickles/models/xgoboost_model0410.pkl"


def load_model(path=MODEL_PATH):
    try:
        with open(path, "rb") as model_file:
            return pickle.load(model_file)
    except Exception as exc:
        print(f"Warning: prediction model unavailable ({exc}). Predictions disabled.")
        return None


adapter = None
if VOICE_MODE:
    import logging

    from voice.chess_adapter import ChessAdapter
    from voice.vapi_server import start_server_in_thread

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    voice_port = int(os.environ.get("VOICE_PORT", "8000"))
    adapter = ChessAdapter()
    start_server_in_thread(
        adapter,
        host=os.environ.get("VOICE_HOST", "127.0.0.1"),
        port=voice_port,
    )

while True:
    with chess.engine.SimpleEngine.popen_uci(stockfish_path) as engine:
        if not VOICE_MODE:
            clean_console()
        
        if RANDOM_OPENINGS:
            fixed_color = adapter.consume_requested_color() if VOICE_MODE else None
            openingsIA = OpeningsIA(engine, random=True, fixed_color=fixed_color)
            if not VOICE_MODE:
                input("'z' para reiniciar. 'x' para cerrar. 'Enter' iniciar:")
        else:
            opening_shortname = input("Apertura a practicar: ")
            b_or_w_input = input("Blancas 'w' o negras 'b': ")
            openingsIA = OpeningsIA(engine, opening_shortname = opening_shortname, b_or_w_input = b_or_w_input)
        
        displayed_board = display.start() if SHOW_PYGAME_BOARD else None
        loaded_model = load_model()
        board = chess.Board()

        if VOICE_MODE:
            adapter.attach(
                board=board,
                openings_ia=openingsIA,
                human_is_white=openingsIA.b_or_w == "w",
                model=loaded_model,
                engine=engine,
                displayed_board=displayed_board,
                chess_logger=openingsIA.logger,
            )
            if openingsIA.b_or_w == "b" and displayed_board is not None:
                display.flip(displayed_board)
            print(f"Voice mode active. You play {'white' if openingsIA.b_or_w == 'w' else 'black'}.")
            print(f"Board + microphone: http://127.0.0.1:{voice_port}/ | Webhook: POST /vapi/webhook")
            # Keep answering tool calls after game over until the web view requests a new game.
            while not openingsIA.restart_game:
                if displayed_board is not None:
                    display.check_for_quit()
                adapter.ensure_opponent_opening_move()
                adapter.process_pending()
                time.sleep(0.05)
            print("New game requested.")
            continue

        while not board.is_game_over() and not openingsIA.restart_game:
            unique_opening_moves, turn_column_name = openingsIA.get_unique_opening_moves(board.turn, board.fullmove_number)

            played_move = openingsIA.play_game(board, displayed_board, unique_opening_moves)

            if openingsIA.restart_game: 
                break

            openingsIA.show_position_predictions(board, loaded_model)
            openingsIA.show_position_features(board.fen(), board.ply())
            openingsIA.filter_openings_by_played_move(turn_column_name, played_move)
            openingsIA.show_opening_reached(board, turn_column_name)

