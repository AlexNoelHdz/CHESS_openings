# Voice Setup — Chess Voice Coach (Vapi Integration)

End-to-end setup for the voice-controlled chess coach. Architecture:

```
Microphone/Speakers → Vapi assistant → FastAPI webhook (background thread)
                → ChessAdapter (thread-safe queue) → existing game loop (main thread)
Browser web view (http://127.0.0.1:8000/) → same FastAPI server → same ChessAdapter
```

The existing chess application remains the single source of truth for the
board state. All commands below are PowerShell (Windows).

---

## 1. Install the additional Python dependencies

```powershell
cd "C:\path\to\CHESS_openings"
pip install fastapi uvicorn pytest httpx python-dotenv
```

(The core game dependencies — `chess`, `chess-board`, `pandas`, `numpy`,
`scikit-learn`, `xgboost` — must already be installed, plus the Stockfish
binary at `.\stockfish\stockfish-windows-x86-64.exe`.)

## 2. Configure secrets in `.env`

```powershell
Copy-Item .env.example .env   # .env is gitignored and loaded automatically
notepad .env                  # set VAPI_WEBHOOK_SECRET, VAPI_PRIVATE_KEY, VAPI_PUBLIC_KEY
```

Never commit the real values.

## 3. Start the chess application with voice integration

```powershell
py .\play_chess.py --voice
```

A random opening and color are selected and the server starts on
`http://127.0.0.1:8000` in a background thread. In voice mode the browser view
at http://127.0.0.1:8000/ is the board, so the Pygame window is not opened.
To also show it (closing it stops the whole app):

```powershell
py .\play_chess.py --voice --pygame
```

Stop the app with `Ctrl+C`. After a game ends the app keeps the final position
until you press **Nueva partida** in the web view.

## 4. Verify the health endpoint

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
# Expected: status=ok, game_attached=True
```

## 5. Expose the local server through an HTTPS tunnel

Vapi's servers must reach `POST /vapi/webhook`. Either option works:

**VS Code port forwarding (no extra install):** open the **Ports** panel →
**Forward a Port** → `8000` → right-click → **Port Visibility → Public**, and
copy the forwarded address (e.g. `https://xxxx-8000.usw3.devtunnels.ms`).

**ngrok:** install from https://ngrok.com/download, then:

```powershell
ngrok config add-authtoken YOUR_AUTHTOKEN
ngrok http 8000
```

Verify the public URL:

```powershell
Invoke-RestMethod https://YOUR-PUBLIC-URL/health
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

**Automated (recommended):** with `VAPI_PRIVATE_KEY`, `VAPI_WEBHOOK_SECRET` and
`VOICE_PUBLIC_URL` (the tunnel URL from step 5) in `.env`, run:

```powershell
python voice\setup_vapi.py
```

It creates or updates the four tools and the assistant (prompt, greeting,
Spanish transcriber and voice) and prints the `VAPI_ASSISTANT_ID` to add to
`.env`. Re-run it whenever the tunnel URL or `voice\assistant_prompt.md`
changes. Steps 7–9 below describe the equivalent manual configuration.

**Manual:**

1. In the dashboard go to **Tools → Create Tool → Function tool**.
2. Create the four tools defined in `voice\tools.json`:
   `play_move`, `analyze_position`, `get_opening_info`, `get_game_state`.
   Copy each `function` block (name, description, parameters) exactly.
3. Set each tool's **Server URL** to your tunnel URL + path:
   `https://YOUR-PUBLIC-URL/vapi/webhook`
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
while the game is running. It shows the board with file/rank coordinates, the
live move list, a **Nueva partida** button with a color selector
(random/white/black), and an interactive microphone button. The mic needs
`VAPI_PUBLIC_KEY` and `VAPI_ASSISTANT_ID` in `.env`.

When the call starts, the page sends the real game state to the assistant
(`assistantOverrides.variableValues`) and a game-aware greeting: the default
greeting for a new game as white, or one that mentions your color and the
AI's last move otherwise. Pressing **Nueva partida** during a call also
informs the assistant that the game was restarted.

> Tip: open the web view in Edge/Chrome at http://127.0.0.1:8000/. While port
> 8000 is forwarded, VS Code's integrated browser rewrites that address to the
> public tunnel URL, so the page then depends on the tunnel's latency.

**Option B — Vapi dashboard:** open the assistant and click **Talk to
Assistant** (browser web call — no phone number needed). Allow microphone
access. The game snapshot variables are empty in this mode, so the assistant
calls `get_game_state` first.

## 11. Test the end-to-end integration

With the game running (`py .\play_chess.py --voice`) and the web call active:

1. Say: **"Peón a e cuatro"** (or "Pawn to e4").
2. Watch the move appear on the web board, followed by the AI's response.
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
- Tool timeouts: the game loop must be running to drain the command queue
  (timeout: 30 s). Commands issued for a game that was restarted are rejected
  instead of being applied to the new game.
- HTTP 504 or TLS errors through the tunnel while `/health` works locally: the
  tunnel relay cannot reach this machine (corporate networks may interfere).
  Re-forward the port or switch tunnel provider, then re-run
  `python voice\setup_vapi.py` with the new `VOICE_PUBLIC_URL`.
- The assistant claims a move is illegal without calling a tool: check the
  call in **Dashboard → Logs**; the prompt requires `play_move` for every
  dictated move.
- If you play black, the machine makes its first move automatically a moment
  after the game starts.

### Known limitations

- In voice mode, console (keyboard-typed) moves are disabled for the current
  game. Non-voice mode (`py .\play_chess.py`) is unchanged and still uses the
  Pygame window.
- The web view and its endpoints (`/`, `/state`, `/config`, `/call-context`,
  `/game/new`) are reachable through the public tunnel URL. Only the webhook is
  secret-protected; the tunnel URL itself should be treated as private.
- Victory probabilities come from `pickles/models/xgoboost_model0410.pkl`
  (3 classes: black/draw/white). If the pickle cannot load, predictions are
  reported as unavailable instead of invented.
