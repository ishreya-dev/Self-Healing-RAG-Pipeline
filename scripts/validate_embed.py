"""
Standalone diagnostic script — NOT part of the app.
Tests the OpenRouter embeddings endpoint directly and prints the raw response,
so we can see exactly what OpenRouter returns without the openai SDK's
parser hiding the details.

Usage:
    python test_embed.py
"""
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise SystemExit("OPENROUTER_API_KEY not found in .env — check it's set and saved.")

import httpx

resp = httpx.post(
    "https://openrouter.ai/api/v1/embeddings",
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    },
    json={
        "model": "nvidia/llama-nemotron-embed-vl-1b-v2:free",
        "input": ["test sentence"],
    },
    timeout=30,
)

print("Status code:", resp.status_code)
print("Raw response body:")
print(resp.text)