"""Create or update the Vapi assistant and its four chess tools via the Vapi API.

Reads credentials from environment variables (or a local .env):
  VAPI_PRIVATE_KEY     - required, server-side Vapi API key
  VAPI_WEBHOOK_SECRET  - sent by Vapi as the x-vapi-secret header
  VOICE_PUBLIC_URL     - public HTTPS base URL of the webhook (ngrok tunnel).
                         If unset, a placeholder is used and tools will not be
                         reachable until you re-run this script with the URL.

Idempotent: existing tools/assistant (matched by name) are updated, not duplicated.

Usage (PowerShell):
    python voice/setup_vapi.py
"""

import json
import os
import re
import sys
from pathlib import Path

import httpx

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

API = "https://api.vapi.ai"
ASSISTANT_NAME = "Chess Voice Coach"
FIRST_MESSAGE = (
    "Hola, soy tu entrenador de ajedrez. Jugaré contra ti y te ayudaré a "
    "comprender las ventajas y desventajas de cada posición. Dime tu primer movimiento."
)
TOOLS_FILE = Path(__file__).resolve().parent / "tools.json"
PROMPT_FILE = Path(__file__).resolve().parent / "assistant_prompt.md"


def load_system_prompt():
    text = PROMPT_FILE.read_text(encoding="utf-8")
    match = re.search(r"```text\n(.*?)```", text, re.DOTALL)
    if not match:
        sys.exit("Could not find the ```text``` prompt block in assistant_prompt.md")
    return match.group(1).strip()


def main():
    private_key = os.environ.get("VAPI_PRIVATE_KEY")
    if not private_key:
        sys.exit("VAPI_PRIVATE_KEY is not set (put it in .env).")
    secret = os.environ.get("VAPI_WEBHOOK_SECRET", "")
    base_url = os.environ.get("VOICE_PUBLIC_URL", "").rstrip("/")
    if base_url:
        webhook_url = f"{base_url}/vapi/webhook"
    else:
        webhook_url = "https://example.com/vapi/webhook"
        print("WARNING: VOICE_PUBLIC_URL not set - using a placeholder webhook URL.")
        print("         Tools will not work until you expose the server (e.g. ngrok)")
        print("         and re-run this script with VOICE_PUBLIC_URL set.\n")

    client = httpx.Client(
        base_url=API,
        headers={"Authorization": f"Bearer {private_key}"},
        timeout=30,
    )

    # ---- Tools (create or update by function name) -------------------------
    tool_defs = json.loads(TOOLS_FILE.read_text(encoding="utf-8"))
    existing = {
        t.get("function", {}).get("name"): t["id"]
        for t in client.get("/tool", params={"limit": 100}).raise_for_status().json()
        if t.get("type") == "function"
    }
    tool_ids = []
    for definition in tool_defs:
        name = definition["function"]["name"]
        body = {
            "function": definition["function"],
            "server": {"url": webhook_url, **({"secret": secret} if secret else {})},
            "messages": definition.get("messages", []),
            "async": False,
        }
        if name in existing:
            tool = client.patch(f"/tool/{existing[name]}", json=body).raise_for_status().json()
            print(f"Updated tool {name} ({tool['id']})")
        else:
            tool = client.post("/tool", json={"type": "function", **body}).raise_for_status().json()
            print(f"Created tool {name} ({tool['id']})")
        tool_ids.append(tool["id"])

    # ---- Assistant (create or update by name) -------------------------------
    assistant_body = {
        "name": ASSISTANT_NAME,
        "firstMessage": FIRST_MESSAGE,
        "model": {
            "provider": "openai",
            "model": "gpt-4o",
            "messages": [{"role": "system", "content": load_system_prompt()}],
            "toolIds": tool_ids,
        },
        "transcriber": {"provider": "deepgram", "model": "nova-2", "language": "multi"},
        "voice": {"provider": "azure", "voiceId": "es-MX-DaliaNeural"},
    }
    assistants = client.get("/assistant", params={"limit": 100}).raise_for_status().json()
    match = next((a for a in assistants if a.get("name") == ASSISTANT_NAME), None)
    if match:
        assistant = client.patch(f"/assistant/{match['id']}", json=assistant_body).raise_for_status().json()
        print(f"Updated assistant ({assistant['id']})")
    else:
        assistant = client.post("/assistant", json=assistant_body).raise_for_status().json()
        print(f"Created assistant ({assistant['id']})")

    print("\nSet this in your .env to enable the web microphone:")
    print(f"VAPI_ASSISTANT_ID={assistant['id']}")


if __name__ == "__main__":
    try:
        main()
    except httpx.HTTPStatusError as exc:
        sys.exit(f"Vapi API error {exc.response.status_code}: {exc.response.text}")
