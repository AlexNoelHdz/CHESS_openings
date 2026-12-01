"""Thread-safe adapter between the Vapi webhook and the existing chess game.

The existing application (``play_chess.py`` + ``OpeningsIA``) remains the single
source of truth for the board state. HTTP worker threads never touch the board
or Pygame directly: they enqueue commands that the Pygame main thread executes
through :meth:`ChessAdapter.process_pending`.
"""

import logging
import queue
import random
import threading
import unicodedata

import chess
import chess.engine

from extract_features import count_all_features, get_current_opening

logger = logging.getLogger("voice.chess_adapter")

# ---------------------------------------------------------------------------
# Move interpretation (SAN / UCI / natural language in English and Spanish)
# ---------------------------------------------------------------------------

_PIECE_WORDS = {
    "king": chess.KING, "rey": chess.KING,
    "queen": chess.QUEEN, "dama": chess.QUEEN, "reina": chess.QUEEN,
    "rook": chess.ROOK, "torre": chess.ROOK,
    "bishop": chess.BISHOP, "alfil": chess.BISHOP,
    "knight": chess.KNIGHT, "caballo": chess.KNIGHT,
    "pawn": chess.PAWN, "peon": chess.PAWN,
}

# Spoken file names. Spanish letters are spelled out ("efe tres" -> f3).
_FILE_WORDS = {
    "a": "a", "b": "b", "be": "b", "c": "c", "ce": "c", "d": "d", "de": "d",
    "e": "e", "f": "f", "efe": "f", "g": "g", "ge": "g",
    "h": "h", "hache": "h", "ache": "h",
}

_RANK_WORDS = {
    "1": "1", "uno": "1", "una": "1", "one": "1",
    "2": "2", "dos": "2", "two": "2",
    "3": "3", "tres": "3", "three": "3",
    "4": "4", "cuatro": "4", "four": "4",
    "5": "5", "cinco": "5", "five": "5",
    "6": "6", "seis": "6", "six": "6",
    "7": "7", "siete": "7", "seven": "7",
    "8": "8", "ocho": "8", "eight": "8",
}

_CASTLE_SHORT = {
    "o-o", "oo", "0-0", "castle kingside", "kingside castle", "short castle",
    "castle short", "castles kingside", "enroque corto", "enroque kingside",
}
_CASTLE_LONG = {
    "o-o-o", "ooo", "0-0-0", "castle queenside", "queenside castle",
    "long castle", "castle long", "castles queenside", "enroque largo",
}

_PROMOTION_WORDS = {
    "queen": chess.QUEEN, "dama": chess.QUEEN, "reina": chess.QUEEN,
    "rook": chess.ROOK, "torre": chess.ROOK,
    "bishop": chess.BISHOP, "alfil": chess.BISHOP,
    "knight": chess.KNIGHT, "caballo": chess.KNIGHT,
}


class MoveInterpretationError(ValueError):
    """Raised when spoken input cannot be resolved to exactly one legal move."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind  # "unparseable" | "illegal" | "ambiguous"


def _strip_accents(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )


def _extract_squares(tokens):
    """Return board squares spelled either directly ("f3") or as words ("efe tres")."""
    squares = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        # Direct coordinates possibly glued together: "f3", "e2e4".
        if len(token) in (2, 4) and all(
            token[j] in "abcdefgh" and token[j + 1] in "12345678"
            for j in range(0, len(token), 2)
        ):
            for j in range(0, len(token), 2):
                squares.append(token[j:j + 2])
            i += 1
            continue
        # Spoken square: a file word immediately followed by a rank word.
        if token in _FILE_WORDS and i + 1 < len(tokens) and tokens[i + 1] in _RANK_WORDS:
            squares.append(_FILE_WORDS[token] + _RANK_WORDS[tokens[i + 1]])
            i += 2
            continue
        i += 1
    return squares


def _parse_natural_language(board, normalized):
    tokens = [t.strip(".,;:!?¡¿'\"") for t in normalized.replace(",", " ").split()]
    tokens = [t for t in tokens if t]
    piece_type = None
    promotion = None
    for idx, token in enumerate(tokens):
        if token in _PIECE_WORDS and piece_type is None:
            piece_type = _PIECE_WORDS[token]
        if token in ("promote", "promotes", "promotion", "corona", "promociona"):
            for later in tokens[idx + 1:]:
                if later in _PROMOTION_WORDS:
                    promotion = _PROMOTION_WORDS[later]
                    break

    squares = _extract_squares(tokens)
    if not squares:
        raise MoveInterpretationError(
            "unparseable",
            f"Could not find a target square in '{normalized}'.",
        )

    legal = list(board.legal_moves)
    if len(squares) >= 2:
        from_square = chess.parse_square(squares[0])
        to_square = chess.parse_square(squares[1])
        candidates = [
            m for m in legal
            if m.from_square == from_square and m.to_square == to_square
            and (promotion is None or m.promotion == promotion)
        ]
        # A fully specified from/to pair may still be a promotion set.
        if len(candidates) > 1 and promotion is None:
            queen_moves = [m for m in candidates if m.promotion == chess.QUEEN]
            if queen_moves:
                candidates = queen_moves
    else:
        to_square = chess.parse_square(squares[0])
        candidates = [
            m for m in legal
            if m.to_square == to_square
            and (piece_type is None or board.piece_type_at(m.from_square) == piece_type)
            and (promotion is None or m.promotion == promotion)
        ]
        if len(candidates) > 1 and promotion is None and any(m.promotion for m in candidates):
            candidates = [m for m in candidates if m.promotion in (None, chess.QUEEN)]

    if not candidates:
        raise MoveInterpretationError(
            "illegal",
            f"'{normalized}' does not match any legal move in this position.",
        )
    if len(candidates) > 1:
        options = ", ".join(sorted(board.san(m) for m in candidates))
        raise MoveInterpretationError(
            "ambiguous",
            f"'{normalized}' is ambiguous. Possible moves: {options}. "
            "Please specify the origin square.",
        )
    return candidates[0]


def normalize_move(board, raw_text):
    """Resolve SAN, UCI, or English/Spanish natural language into one legal move.

    Never guesses: ambiguous input raises ``MoveInterpretationError`` so the
    assistant can ask the player for clarification.
    """
    text = str(raw_text).strip()
    if not text:
        raise MoveInterpretationError("unparseable", "Empty move.")
    normalized = _strip_accents(text.lower()).strip()

    if normalized in _CASTLE_SHORT or normalized in _CASTLE_LONG:
        san = "O-O" if normalized in _CASTLE_SHORT else "O-O-O"
        try:
            return board.parse_san(san)
        except chess.IllegalMoveError:
            raise MoveInterpretationError("illegal", f"Castling ({san}) is not legal here.")
    if normalized == "enroque":
        raise MoveInterpretationError(
            "ambiguous", "Castling side not specified: say 'enroque corto' or 'enroque largo'."
        )

    # 1) SAN, tolerating lowercase piece letters from transcription.
    san_candidates = [text]
    if text[:1] in "kqrbn":
        san_candidates.append(text[:1].upper() + text[1:])
    for candidate in san_candidates:
        try:
            return board.parse_san(candidate)
        except chess.AmbiguousMoveError:
            raise MoveInterpretationError(
                "ambiguous",
                f"'{text}' is ambiguous: more than one piece can play it. "
                "Please specify the origin square.",
            )
        except chess.IllegalMoveError:
            raise MoveInterpretationError("illegal", f"'{text}' is not legal in this position.")
        except chess.InvalidMoveError:
            pass

    # 2) UCI ("e2e4", "g1f3", "e7e8q").
    compact = normalized.replace(" ", "")
    if 4 <= len(compact) <= 5:
        try:
            move = chess.Move.from_uci(compact)
            if move in board.legal_moves:
                return move
            raise MoveInterpretationError("illegal", f"'{text}' is not legal in this position.")
        except chess.InvalidMoveError:
            pass

    # 3) Natural language (English or Spanish).
    return _parse_natural_language(board, normalized)


# ---------------------------------------------------------------------------
# Thread-safe command queue
# ---------------------------------------------------------------------------

class _Command:
    __slots__ = ("name", "arguments", "done", "result", "expired", "lock", "generation")

    def __init__(self, name, arguments, generation):
        self.name = name
        self.arguments = arguments
        self.done = threading.Event()
        self.result = None
        self.expired = False
        self.lock = threading.Lock()
        self.generation = generation


# ---------------------------------------------------------------------------
# Spoken Spanish rendering (for greetings read aloud by the TTS voice)
# ---------------------------------------------------------------------------

DEFAULT_GREETING_ES = (
    "Hola, soy tu entrenador de ajedrez. Jugaré contra ti y te ayudaré a comprender "
    "las ventajas y desventajas de cada posición. Dime tu primer movimiento."
)

_SPOKEN_PIECES_ES = {"K": "rey", "Q": "dama", "R": "torre", "B": "alfil", "N": "caballo"}
_SPOKEN_FILES_ES = {
    "a": "a", "b": "be", "c": "ce", "d": "de", "e": "e", "f": "efe", "g": "ge", "h": "hache",
}
_SPOKEN_RANKS_ES = {
    "1": "uno", "2": "dos", "3": "tres", "4": "cuatro",
    "5": "cinco", "6": "seis", "7": "siete", "8": "ocho",
}
_SPOKEN_RESULTS_ES = {"1-0": "ganaron las blancas", "0-1": "ganaron las negras", "1/2-1/2": "tablas"}
_COLOR_CHOICES = {"random": None, "white": "w", "black": "b"}


def spoken_san_es(san):
    """Render a SAN move the way it is said aloud in Spanish ("Nf3" -> "caballo a efe tres")."""
    suffix = ""
    if san.endswith("#"):
        san, suffix = san[:-1], ", jaque mate"
    elif san.endswith("+"):
        san, suffix = san[:-1], ", jaque"
    if san.startswith("O-O-O"):
        return "enroque largo" + suffix
    if san.startswith("O-O"):
        return "enroque corto" + suffix
    promotion = ""
    if "=" in san:
        san, promoted = san.split("=", 1)
        promotion = f", corona {_SPOKEN_PIECES_ES.get(promoted[:1], promoted)}"
    if san[:1] in _SPOKEN_PIECES_ES:
        words, san = [_SPOKEN_PIECES_ES[san[0]]], san[1:]
    else:
        words = ["peón"]
    target, origin = san[-2:], san[:-2]
    for ch in origin.replace("x", ""):  # disambiguation such as "Nbd2" or pawn file in "exd5"
        words.append(_SPOKEN_FILES_ES.get(ch) or _SPOKEN_RANKS_ES.get(ch, ch))
    words.append("captura en" if "x" in origin else "a")
    words.append(f"{_SPOKEN_FILES_ES[target[0]]} {_SPOKEN_RANKS_ES[target[1]]}")
    return " ".join(words) + promotion + suffix


_FEATURE_LABELS = {
    "ctrld_pawn": "pawn-controlled squares",
    "ctrld_knight": "knight mobility",
    "ctrld_bishop": "bishop mobility",
    "ctrld_rook": "rook mobility",
    "ctrld_queen": "queen mobility",
    "ctrld_king": "king mobility",
    "preassure_points": "pressure points (multiple attackers)",
    "ctrld_diagonals": "controlled diagonals",
    "ctrld_lines": "controlled lines",
}

_PIECE_VALUES = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9,
}


class ChessAdapter:
    """Bridges HTTP tool calls to the existing game objects on the main thread.

    With ``inline=True`` (tests) commands execute immediately in the calling
    thread, guarded by a lock. In production, HTTP threads call
    :meth:`submit` and the Pygame main loop drains the queue with
    :meth:`process_pending`.
    """

    def __init__(self, inline=False, command_timeout=30.0, engine_time_limit=0.5):
        self._queue = queue.SimpleQueue()
        self._inline = inline
        self._timeout = command_timeout
        self._engine_time_limit = engine_time_limit
        self._state_lock = threading.Lock()
        # Incremented on every attach() so commands issued for a previous game never run on a new one.
        self._generation = 0
        self._attached = threading.Condition()
        self._handlers = {
            "play_move": self._handle_play_move,
            "analyze_position": self._handle_analyze_position,
            "get_opening_info": self._handle_get_opening_info,
            "get_game_state": self._handle_get_game_state,
            # Internal commands for the local web view (never exposed as Vapi tools).
            "new_game": self._handle_new_game,
            "call_context": self._handle_call_context,
        }
        self.board = None
        self.displayed_board = None
        self.openings_ia = None
        self.model = None
        self.engine = None
        self.chess_logger = None
        self.human_is_white = True
        self.last_opening_fullname = None
        self.requested_color = None

    # -- lifecycle ----------------------------------------------------------

    def attach(self, board, openings_ia, human_is_white, model=None, engine=None,
               displayed_board=None, chess_logger=None):
        with self._state_lock:
            self.board = board
            self.openings_ia = openings_ia
            self.human_is_white = bool(human_is_white)
            self.model = model
            self.engine = engine
            self.displayed_board = displayed_board
            self.chess_logger = chess_logger
            self.last_opening_fullname = None
        with self._attached:
            self._generation += 1
            self._attached.notify_all()

    @property
    def generation(self):
        return self._generation

    def wait_for_new_game(self, previous_generation, timeout=30.0):
        """Block until the main loop attaches a game newer than ``previous_generation``."""
        with self._attached:
            return self._attached.wait_for(lambda: self._generation > previous_generation, timeout)

    def consume_requested_color(self):
        """Color ('w'/'b') requested for the next game, or None for random. Main thread only."""
        color, self.requested_color = self.requested_color, None
        return color

    @property
    def supported_tools(self):
        return set(self._handlers)

    # -- threading ----------------------------------------------------------

    def submit(self, name, arguments):
        """Called from HTTP worker threads. Blocks until the main loop answers."""
        if name not in self._handlers:
            return {"success": False, "error": f"Unsupported tool '{name}'."}
        if self.board is None:
            return {"success": False, "error": "No game attached yet. Start the chess application first."}
        if self._inline:
            with self._state_lock:
                return self._execute(name, arguments)
        command = _Command(name, arguments or {}, self._generation)
        self._queue.put(command)
        if command.done.wait(self._timeout):
            return command.result
        # Mark stale so the main loop never executes a timed-out command later.
        with command.lock:
            command.expired = True
            if command.done.is_set():
                return command.result
        return {"success": False, "error": "Command timed out before the game loop processed it."}

    def process_pending(self):
        """Drain and execute queued commands. Must run on the Pygame main thread."""
        processed = 0
        while True:
            try:
                command = self._queue.get_nowait()
            except queue.Empty:
                break
            with command.lock:
                if command.expired:
                    logger.warning("Skipping stale command '%s'.", command.name)
                    continue
                if command.generation != self._generation:
                    command.result = {
                        "success": False,
                        "error": "The game was restarted before this command ran. Call get_game_state.",
                    }
                else:
                    with self._state_lock:
                        command.result = self._execute(command.name, command.arguments)
                command.done.set()
            processed += 1
            if getattr(self.openings_ia, "restart_game", False):
                break  # remaining commands belong to the old game; the next game rejects them
        return processed

    def ensure_opponent_opening_move(self):
        """Play the machine's very first move when the human has the black pieces."""
        board = self.board
        if board is None or board.is_game_over():
            return None
        human = chess.WHITE if self.human_is_white else chess.BLACK
        if board.turn != human and board.ply() == 0:
            with self._state_lock:
                opponent = self._opponent_move()
            print(f"IA opening move: {opponent['san']}")
            return opponent
        return None

    # -- execution ----------------------------------------------------------

    def _execute(self, name, arguments):
        try:
            return self._handlers[name](arguments or {})
        except Exception as exc:  # defensive: never kill the game loop
            logger.exception("Tool '%s' failed", name)
            return {"success": False, "error": f"Internal error executing {name}: {exc}"}

    def _log(self, text):
        if self.chess_logger is not None:
            try:
                self.chess_logger.write(text)
            except Exception:
                logger.debug("Chess logger write failed", exc_info=True)

    def _update_display(self):
        if self.displayed_board is None:
            return
        try:
            from chessboard import display
            display.check_for_quit()
            display.update(self.board.fen(), self.displayed_board)
        except SystemExit:
            raise
        except Exception:
            logger.debug("Display update failed", exc_info=True)

    # -- shared helpers -----------------------------------------------------

    def _player_color_name(self):
        return "white" if self.human_is_white else "black"

    def _turn_name(self):
        return "white" if self.board.turn == chess.WHITE else "black"

    def _predict(self):
        """Victory probabilities from the existing XGBoost model, or None."""
        if self.model is None:
            return None
        try:
            features = count_all_features(self.board.fen(), self.board.ply())
            probs = self.model.predict_proba(features)[0]
            if len(probs) == 3:  # LabelEncoder order: Black, Draw, White
                return {
                    "black": round(float(probs[0]), 4),
                    "draw": round(float(probs[1]), 4),
                    "white": round(float(probs[2]), 4),
                    "source": "xgboost_historical_model",
                }
            if len(probs) == 2:
                return {
                    "black": round(float(probs[0]), 4),
                    "white": round(float(probs[1]), 4),
                    "source": "xgboost_historical_model",
                }
        except Exception:
            logger.debug("Prediction unavailable", exc_info=True)
        return None

    def _engine_eval(self, with_best_move=True):
        """Short, time-limited Stockfish evaluation from White's perspective."""
        if self.engine is None:
            return None
        try:
            info = self.engine.analyse(
                self.board, chess.engine.Limit(time=self._engine_time_limit)
            )
            score = info["score"].pov(chess.WHITE)
            result = {
                "score_cp": score.score(),
                "mate_in": score.mate(),
                "perspective": "white",
                "source": "stockfish",
            }
            pv = info.get("pv")
            if with_best_move and pv:
                result["best_continuation_san"] = self.board.san(pv[0])
            return result
        except Exception:
            logger.debug("Engine evaluation unavailable", exc_info=True)
            return None

    def _material(self):
        counts = {"white": 0, "black": 0}
        for square, piece in self.board.piece_map().items():
            value = _PIECE_VALUES.get(piece.piece_type, 0)
            counts["white" if piece.color else "black"] += value
        counts["balance"] = counts["white"] - counts["black"]
        return counts

    def _feature_comparison(self):
        """Reuse existing feature extraction to compare both sides."""
        try:
            row = count_all_features(self.board.fen(), self.board.ply()).iloc[0]
        except Exception:
            logger.debug("Feature extraction failed", exc_info=True)
            return None
        return {
            label: {"white": int(row[f"w_{key}"]), "black": int(row[f"b_{key}"])}
            for key, label in _FEATURE_LABELS.items()
        }

    def _strengths_weaknesses(self, features):
        """Derive player strengths/weaknesses from side-by-side feature counts."""
        if not features:
            return [], []
        mine, theirs = ("white", "black") if self.human_is_white else ("black", "white")
        diffs = []
        for label, values in features.items():
            diffs.append((values[mine] - values[theirs], label, values))
        diffs.sort(key=lambda item: abs(item[0]), reverse=True)
        strengths, weaknesses = [], []
        for diff, label, values in diffs:
            entry = {"feature": label, "player": values[mine], "opponent": values[theirs]}
            if diff > 0 and len(strengths) < 4:
                strengths.append(entry)
            elif diff < 0 and len(weaknesses) < 4:
                weaknesses.append(entry)
        return strengths, weaknesses

    def _opening_reached(self, turn_column_name):
        try:
            opening = get_current_opening(
                self.openings_ia.df_hist_moves, turn_column_name,
                self.board.fen(), self.board.ply(),
            )
        except Exception:
            logger.debug("Opening detection failed", exc_info=True)
            return None
        if opening:
            self.last_opening_fullname = opening
        return opening

    def _move_history_san(self, limit=12):
        temp = chess.Board()
        sans = []
        for move in self.board.move_stack:
            sans.append(temp.san(move))
            temp.push(move)
        return sans[-limit:]

    def _state_summary(self):
        board = self.board
        summary = {
            "fen": board.fen(),
            "turn": self._turn_name(),
            "check": board.is_check(),
            "game_over": board.is_game_over(),
            "fullmove_number": board.fullmove_number,
            "ply": board.ply(),
        }
        if summary["game_over"]:
            summary["result"] = board.result()
        return summary

    def _opponent_move(self):
        """Play the AI response reusing the existing opening book + Stockfish logic."""
        board = self.board
        unique_moves, turn_column_name = self.openings_ia.get_unique_opening_moves(
            board.turn, board.fullmove_number
        )
        if unique_moves:
            san = self.openings_ia.select_move_by_weighted_choice(unique_moves)
            move = board.parse_san(san)
            source = "opening_book"
        elif self.engine is not None:
            info = self.engine.analyse(board, chess.engine.Limit(time=1))
            move = info["pv"][0]
            san = board.san(move)
            source = "stockfish"
        else:
            move = random.choice(list(board.legal_moves))
            san = board.san(move)
            source = "random_fallback"
        board.push(move)
        self._update_display()
        self.openings_ia.filter_openings_by_played_move(turn_column_name, san)
        opening = self._opening_reached(turn_column_name)
        self._log(f"Voice mode - AI move: {san} ({source})")
        return {"san": san, "source": source, "fen": board.fen(), "opening_reached": opening}

    # -- tool handlers (always run with _state_lock held) --------------------

    def _handle_play_move(self, arguments):
        move_text = str(arguments.get("move", "")).strip()
        if not move_text:
            return {"success": False, "error": "Missing 'move' argument."}
        board = self.board
        if board.is_game_over():
            return {
                "success": False,
                "error": "The game is already over.",
                "game_over": True,
                "result": board.result(),
                "fen": board.fen(),
            }
        human = chess.WHITE if self.human_is_white else chess.BLACK
        if board.turn != human:
            return {
                "success": False,
                "error": "It is not the player's turn.",
                "fen": board.fen(),
                "turn": self._turn_name(),
            }
        try:
            move = normalize_move(board, move_text)
        except MoveInterpretationError as exc:
            return {
                "success": False,
                "error": str(exc),
                "error_type": exc.kind,
                "fen": board.fen(),
            }

        # Opening bookkeeping mirrors the existing console game loop.
        _, turn_column_name = self.openings_ia.get_unique_opening_moves(
            board.turn, board.fullmove_number
        )
        san = board.san(move)
        board.push(move)
        self._update_display()
        self._log(f"Voice mode - Human move: {san}")
        self.openings_ia.filter_openings_by_played_move(turn_column_name, san)

        position_after_player = {
            "fen": board.fen(),
            "check": board.is_check(),
            "prediction": self._predict(),
            "opening_reached": self._opening_reached(turn_column_name),
        }
        response = {
            "success": True,
            "player_move": san,
            "player_color": self._player_color_name(),
            "position_after_player_move": position_after_player,
        }
        if board.is_game_over():
            response.update(self._state_summary())
            response["opponent_move"] = None
            return response

        response["opponent_move"] = self._opponent_move()
        response.update(self._state_summary())
        response["prediction"] = self._predict()
        response["evaluation"] = self._engine_eval()
        features = self._feature_comparison()
        strengths, weaknesses = self._strengths_weaknesses(features)
        response["positional_strengths"] = strengths
        response["positional_weaknesses"] = weaknesses
        if self.last_opening_fullname:
            response["opening"] = self.last_opening_fullname
        return response

    def _handle_analyze_position(self, arguments):
        board = self.board
        fen_before = board.fen()
        features = self._feature_comparison()
        strengths, weaknesses = self._strengths_weaknesses(features)
        prediction = self._predict()
        evaluation = self._engine_eval()
        unavailable = [
            name for name, value in (
                ("prediction", prediction),
                ("engine_evaluation", evaluation),
                ("features", features),
            ) if value is None
        ]
        assert board.fen() == fen_before, "analyze_position must not mutate the board"
        return {
            "success": True,
            "fen": fen_before,
            "turn": self._turn_name(),
            "player_color": self._player_color_name(),
            "material": self._material(),
            "features": features,
            "positional_strengths": strengths,
            "positional_weaknesses": weaknesses,
            "prediction": prediction,
            "engine_evaluation": evaluation,
            "check": board.is_check(),
            "legal_move_count": board.legal_moves.count(),
            "unavailable_metrics": unavailable,
        }

    def _handle_get_opening_info(self, arguments):
        board = self.board
        unique_moves, turn_column_name = self.openings_ia.get_unique_opening_moves(
            board.turn, board.fullmove_number
        )
        continuations = []
        df = getattr(self.openings_ia, "df_hist_moves_filter", None)
        if df is not None and not df.empty and turn_column_name in df.columns:
            frequencies = df[turn_column_name].value_counts(normalize=True)
            legal_sans = {board.san(m) for m in board.legal_moves}
            for move_san, frequency in frequencies.items():
                continuations.append({
                    "move": move_san,
                    "historical_frequency": round(float(frequency), 3),
                    "is_legal": move_san in legal_sans,
                })
        return {
            "success": True,
            "opening": getattr(self.openings_ia, "opening_shortname", None),
            "variation": self.last_opening_fullname,
            "common_continuations": continuations,
            "in_opening_theory": bool(unique_moves),
            "fen": board.fen(),
        }

    def _handle_get_game_state(self, arguments):
        board = self.board
        state = self._state_summary()
        state.update({
            "success": True,
            "player_color": self._player_color_name(),
            "side_to_move": self._turn_name(),
            "move_history_san": self._move_history_san(),
            "legal_moves_san": sorted(board.san(m) for m in board.legal_moves),
        })
        return state

    def _handle_new_game(self, arguments):
        """Ask the main loop to start a new game, reusing the existing restart flag."""
        color = str(arguments.get("color") or "random").lower()
        if color not in _COLOR_CHOICES:
            return {"success": False, "error": "color must be 'random', 'white' or 'black'."}
        self.requested_color = _COLOR_CHOICES[color]
        self.openings_ia.restart_game = True
        self._log(f"Voice mode - new game requested (color={color})")
        return {"success": True, "restarting": True, "color": color}

    def _handle_call_context(self, arguments):
        """Greeting and game snapshot injected into the Vapi call when it starts."""
        board = self.board
        history = self._move_history_san(limit=board.ply() or 1)
        player = "blancas" if self.human_is_white else "negras"
        if board.is_game_over():
            result = _SPOKEN_RESULTS_ES.get(board.result(), board.result())
            first_message = (
                f"Hola, soy tu entrenador de ajedrez. La partida actual ya terminó: {result}. "
                "Pulsa Nueva partida para jugar otra."
            )
        elif board.ply() == 0 and self.human_is_white:
            first_message = DEFAULT_GREETING_ES
        elif board.ply() == 1 and not self.human_is_white:
            first_message = (
                "Hola, soy tu entrenador de ajedrez. En esta partida juegas con negras y yo abrí con "
                f"{spoken_san_es(history[-1])}. Te ayudaré a comprender las ventajas y desventajas "
                "de cada posición. Dime tu primer movimiento."
            )
        else:
            last = f" y la última jugada fue {spoken_san_es(history[-1])}" if history else ""
            first_message = (
                f"Hola, soy tu entrenador de ajedrez. Continuamos la partida: juegas con {player}{last}. "
                "Dime tu movimiento."
            )
        numbered = " ".join(
            f"{i // 2 + 1}. {san}" if i % 2 == 0 else san for i, san in enumerate(history)
        )
        return {
            "success": True,
            "firstMessage": first_message,
            "variableValues": {
                "player_color": player,
                "side_to_move": "blancas" if board.turn == chess.WHITE else "negras",
                "moves": numbered or "ninguna",
                "fen": board.fen(),
                "opening_practiced": getattr(self.openings_ia, "opening_shortname", "") or "",
                "game_over": "sí" if board.is_game_over() else "no",
            },
        }
