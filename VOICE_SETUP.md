# Voice Setup — Chess Voice Coach (Vapi Integration)

End-to-end setup for the voice-controlled chess coach. Architecture:

```
Microphone/Speakers → Vapi assistant → FastAPI webhook (background thread)
                → ChessAdapter (thread-safe queue) → existing game loop (Pygame main thread)
```

The existing chess application remains the single source of truth for the
board state. All commands below are PowerShell (Windows).

---

## 1. Install the additional Python dependencies

```powershell
cd "C:\path\to\CHESS_openings"
pip install fastapi uvicorn pytest httpx
```

(The core game dependencies — `chess`, `chess-board`, `pandas`, `numpy`,
`scikit-learn`, `xgboost` — must already be installed, plus the Stockfish
binary at `.\stockfish\stockfish-windows-x86-64.exe`.)

## 2. Configure the webhook secret

```powershell
Copy-Item .env.example .env   # reference only; variables are read from the environment
$env:VAPI_WEBHOOK_SECRET = "replace-with-a-long-random-secret"
```

Never commit the real secret.

## 3. Start the chess application with voice integration

```powershell
py .\play_chess.py --voice
```

Or equivalently:

```powershell
$env:CHESS_VOICE_MODE = "1"
py .\play_chess.py
```

The Pygame board opens, a random opening and color are selected, and the
webhook server starts on `http://127.0.0.1:8000` in a background thread.

## 4. Verify the health endpoint

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
# Expected: status=ok, game_attached=True
```

## 5. Expose the local server through an ngrok HTTPS tunnel

Install ngrok from https://ngrok.com/download, then:

```powershell
ngrok http 8000
```

Copy the HTTPS forwarding URL, e.g. `https://abc123.ngrok-free.app`.
Verify it works:

```powershell
Invoke-RestMethod https://abc123.ngrok-free.app/health
```

## 6. Create a Vapi assistant

1. Sign in at https://dashboard.vapi.ai
2. **Assistants → Create Assistant** (blank template). Name: `Chess Voice Coach`.
3. **Model**: OpenAI `gpt-4o` (or similar tool-capable model).
4. **Transcriber** (speech-to-text): select a provider with Spanish support —
   e.g. **Deepgram**, model `nova-2`, language `es` (or `multi` for
   bilingual ES/EN). Check the current provider list at
   https://docs.vapi.ai/customization/multilingual
5. **Voice** (text-to-speech): select a natural Mexican Spanish voice — e.g.
   **Azure** `es-MX-DaliaNeural`, or an ElevenLabs multilingual voice.
   Verify current availability in the dashboard's voice catalog.

## 7. Configure the function tools

1. In the dashboard go to **Tools → Create Tool → Function tool**.
2. Create the four tools defined in `voice\tools.json`:
   `play_move`, `analyze_position`, `get_opening_info`, `get_game_state`.
   Copy each `function` block (name, description, parameters) exactly.
3. Set each tool's **Server URL** to your ngrok URL + path:
   `https://abc123.ngrok-free.app/vapi/webhook`
4. Keep tools **synchronous** (Async Mode off) — the assistant must receive
   the chess analysis before speaking.
5. Attach all four tools to the assistant (**Assistant → Tools → Add Tool**).

## 8. Configure webhook authentication

In each tool's (or the assistant's) **Server** settings, add a custom
credential/header so Vapi sends your secret with every request:

- Header name: `x-vapi-secret`
- Value: the same string you set in `$env:VAPI_WEBHOOK_SECRET`

See https://docs.vapi.ai/server-url/server-authentication for the current
configuration flow. Requests without the correct secret receive HTTP 401.

## 9. Add the assistant system prompt and greeting

1. Open `voice\assistant_prompt.md`.
2. Paste the prompt block into the assistant's **System Prompt**.
3. Set **First Message** to exactly:

   > Hola, soy tu entrenador de ajedrez. Jugaré contra ti y te ayudaré a comprender las ventajas y desventajas de cada posición. Dime tu primer movimiento.

## 10. Start a browser-based voice conversation

**Option A — Built-in web view (recommended):** open http://127.0.0.1:8000/
while the game is running. It shows the board with file/rank coordinates,
live move list, and an interactive microphone button. To enable the mic,
set these before starting the app (values from https://dashboard.vapi.ai →
assistant ID and the *public* key under API Keys):

```powershell
$env:VAPI_PUBLIC_KEY = "your-public-key"
$env:VAPI_ASSISTANT_ID = "your-assistant-id"
py .\play_chess.py --voice
```

**Option B — Vapi dashboard:** open the assistant and click **Talk to
Assistant** (browser web call — no phone number needed). Allow microphone
access.

## 11. Test the end-to-end integration

With the game running (`py .\play_chess.py --voice`) and the web call active:

1. Say: **"Peón a e cuatro"** (or "Pawn to e4").
2. Watch the move appear on the Pygame board, followed by the AI's response.
3. Listen to the assistant explain the position in Spanish and announce the
   opponent's move.
4. Ask: **"¿Cuáles son las debilidades de mi posición?"** → `analyze_position`.
5. Ask: **"¿Cuáles son las continuaciones más comunes?"** → `get_opening_info`.
6. Try an illegal move (e.g. "rey a e cinco") → the assistant must ask you to
   correct it and the board must not change.

### Run the automated tests

```powershell
python -m pytest tests\test_voice_integration.py -v
```

### Troubleshooting

- `game_attached: false` in `/health`: the game hasn't finished starting, or
  crashed before `adapter.attach` — check the console.
- HTTP 401 from the webhook: the `x-vapi-secret` header doesn't match
  `VAPI_WEBHOOK_SECRET`.
- Tool timeouts: the Pygame window may be blocked; the game loop must be
  running to drain the command queue (timeout: 30 s).
- If you play black, the machine makes its first move automatically a moment
  after the game starts.

### Known limitations

- In voice mode, console (keyboard-typed) moves are disabled for the current
  game; the Pygame window controls (ESC/close) still work. Non-voice mode
  (`py .\play_chess.py`) is unchanged.
- Victory probabilities come from `pickles/models/xgoboost_model0410.pkl`
  (3 classes: black/draw/white). If the pickle cannot load, predictions are
  reported as unavailable instead of invented.
