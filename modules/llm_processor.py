"""
modules/llm_processor.py
Uses OpenRouter API for meeting summarization and action item extraction.
Get a free API key at: https://openrouter.ai
"""

from __future__ import annotations
import json
import re
import requests
from typing import Any


OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

# Free / cheap models available on OpenRouter:
# "meta-llama/llama-3-8b-instruct:free"
# "mistralai/mistral-7b-instruct:free"
# "google/gemma-2-9b-it:free"
# "microsoft/phi-3-mini-128k-instruct:free"
DEFAULT_MODEL = "openrouter/free"

SUMMARY_PROMPT = """You are an expert meeting analyst. Analyse the transcript below and produce a **concise structured summary** covering:

1. **Meeting Purpose / Objective**
2. **Key Discussion Points** (bullet list)
3. **Decisions Made**
4. **Challenges / Risks Mentioned**
5. **Next Steps (high level)**

Use clear Markdown formatting. Be professional and concise. Transcript:

---
{transcript}
---
"""

ACTION_ITEMS_PROMPT = """You are an expert meeting analyst. Extract ALL action items from the transcript below.

For each action item return a JSON object with these EXACT keys:
- "task"     : string — clear description of what needs to be done
- "assignee" : string — person responsible (or "Not specified")
- "deadline" : string — deadline or timeframe (or "Not mentioned")
- "priority" : string — one of "High", "Medium", or "Low"
- "category" : string — e.g. "Development", "Design", "Marketing", "HR", "Finance", "General"
- "notes"    : string — any extra context (or "")

Return ONLY a valid JSON array, no markdown, no explanation, no code fences.
If there are no action items, return an empty array: []

Transcript:
---
{transcript}
---
"""


class MeetingProcessor:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, timeout: int = 120):
        if not api_key or not api_key.strip():
            raise ValueError("OpenRouter API key is required.")
        self.api_key = api_key.strip()
        self.model   = model
        self.timeout = timeout

    # ─── Internal helper ────────────────────────────────────────────────────────
    def _call_openrouter(self, prompt: str) -> str:
        """Send a prompt to OpenRouter and return the response text."""
        headers = {
            "Authorization":  f"Bearer {self.api_key}",
            "Content-Type":   "application/json",
            "HTTP-Referer":   "https://teyzix.core",
            "X-Title":        "TEYZIX CORE Meeting AI",
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens":  2048,
        }
        try:
            resp = requests.post(
                OPENROUTER_API_URL,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data    = resp.json()
            choices = data.get("choices", [])
            if not choices:
                raise ValueError(f"OpenRouter returned no choices. Response: {data}")
            return choices[0]["message"]["content"].strip()

        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                "Cannot connect to OpenRouter. Check your internet connection."
            )
        except requests.exceptions.Timeout:
            raise TimeoutError(
                f"OpenRouter did not respond within {self.timeout}s. Try again."
            )
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response else "?"
            body   = exc.response.text        if exc.response else ""
            if status == 401:
                raise PermissionError(
                    "OpenRouter API key is invalid or expired. "
                    "Check your key at https://openrouter.ai/keys"
                )
            elif status == 429:
                raise RuntimeError(
                    "OpenRouter rate limit hit. Wait a moment and try again."
                )
            else:
                raise RuntimeError(f"OpenRouter HTTP {status}: {body}")

    # ─── Public API ─────────────────────────────────────────────────────────────
    def generate_summary(self, transcript: str) -> str:
        if not transcript.strip():
            return "_No transcript available to summarise._"
        max_chars = 12_000
        text = transcript[:max_chars]
        if len(transcript) > max_chars:
            text += "\n\n[… transcript truncated for processing …]"
        return self._call_openrouter(SUMMARY_PROMPT.format(transcript=text))

    def extract_action_items(self, transcript: str) -> list[dict[str, Any]]:
        if not transcript.strip():
            return []
        max_chars = 12_000
        text = transcript[:max_chars]
        if len(transcript) > max_chars:
            text += "\n\n[… transcript truncated for processing …]"
        raw = self._call_openrouter(ACTION_ITEMS_PROMPT.format(transcript=text))
        return self._parse_action_items(raw)

    # ─── Parser ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _parse_action_items(raw: str) -> list[dict[str, Any]]:
        cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                return _normalise_items(data)
        except json.JSONDecodeError:
            pass
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                if isinstance(data, list):
                    return _normalise_items(data)
            except json.JSONDecodeError:
                pass
        items: list[dict[str, Any]] = []
        for line in cleaned.splitlines():
            line = line.strip().lstrip("•-*0123456789. ")
            if len(line) > 15:
                items.append({
                    "task": line, "assignee": "Not specified",
                    "deadline": "Not mentioned", "priority": "Medium",
                    "category": "General", "notes": "",
                })
        return items


def _normalise_items(raw_list: list) -> list[dict[str, Any]]:
    defaults = {
        "task": "Unnamed task", "assignee": "Not specified",
        "deadline": "Not mentioned", "priority": "Medium",
        "category": "General", "notes": "",
    }
    return [
        {k: item.get(k, v) for k, v in defaults.items()}
        for item in raw_list if isinstance(item, dict)
    ]