"""Ollama client: one model, no fallback, explicit failure semantics.

A missing server or model is a *setup* failure (exit 2), not a per-resume
failure, because nothing downstream can work without it.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import requests

from .config import Config

KEEP_ALIVE = "30m"


class FatalSetupError(RuntimeError):
    """Exit code 2: the run cannot start (server/model/config)."""


@dataclass(frozen=True)
class ChatResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    model: str

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _tags(cfg: Config) -> dict:
    try:
        response = requests.get(f"{cfg.llm.base_url}/api/tags", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise FatalSetupError(
            f"Ollama is not reachable at {cfg.llm.base_url} ({exc}).\n"
            f"Start it with:  ~/.local/bin/ollama serve"
        ) from exc


def _model_present(cfg: Config, tags: dict) -> bool:
    wanted = cfg.llm.model
    names = {m.get("name") or m.get("model") for m in tags.get("models", [])}
    candidates = {wanted, f"{wanted}:latest"}
    if ":" not in wanted:
        candidates.add(f"{wanted}:latest")
    return bool(candidates & names)


def preflight(cfg: Config) -> dict:
    """Verify the server answers and the configured model is pulled."""
    if cfg.llm.provider != "ollama":
        raise FatalSetupError(f"unsupported llm.provider: {cfg.llm.provider!r}")
    tags = _tags(cfg)
    if not _model_present(cfg, tags):
        available = ", ".join(sorted(
            (m.get("name") or "?") for m in tags.get("models", []))) or "none"
        raise FatalSetupError(
            f"model {cfg.llm.model!r} is not pulled (available: {available}).\n"
            f"Pull it with:  ~/.local/bin/ollama pull {cfg.llm.model}"
        )
    return {
        "base_url": cfg.llm.base_url,
        "model": cfg.llm.model,
        "available_models": sorted(m.get("name") or "?" for m in tags.get("models", [])),
    }


class OllamaClient:
    """Thin, synchronous chat client with token accounting."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = cfg.llm.model

    def chat(self, system: str, user: str, output_schema: dict | None = None) -> ChatResult:
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": self.cfg.llm.think,
            "keep_alive": KEEP_ALIVE,
            "options": {
                "temperature": self.cfg.llm.temperature,
                "seed": self.cfg.llm.seed,
                "num_ctx": self.cfg.llm.num_ctx,
                "num_predict": self.cfg.llm.num_predict,
            },
        }
        if self.cfg.llm.format_mode == "schema" and output_schema is not None:
            payload["format"] = output_schema
        elif self.cfg.llm.format_mode == "json":
            payload["format"] = "json"

        attempts = max(1, self.cfg.llm.max_retries + 1)
        last_error: Exception | None = None
        for attempt in range(attempts):
            started = time.monotonic()
            try:
                response = requests.post(
                    f"{self.cfg.llm.base_url}/api/chat",
                    json=payload,
                    timeout=self.cfg.llm.timeout_s,
                )
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            elapsed = time.monotonic() - started
            if response.status_code == 404:
                raise FatalSetupError(
                    f"model {self.model!r} not found by Ollama "
                    f"(pull it with `ollama pull {self.model}`)"
                )
            if response.status_code >= 500:
                last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
                time.sleep(1.5 * (attempt + 1))
                continue
            if response.status_code != 200:
                raise FatalSetupError(
                    f"Ollama rejected the request ({response.status_code}): {response.text[:300]}"
                )
            data = response.json()
            message = data.get("message") or {}
            content = message.get("content") or ""
            # qwen3 may still emit a thinking channel; keep it out of the JSON.
            thinking = message.get("thinking") or ""
            if not content.strip() and thinking:
                content = thinking
            return ChatResult(
                content=content,
                prompt_tokens=int(data.get("prompt_eval_count") or 0),
                completion_tokens=int(data.get("eval_count") or 0),
                seconds=elapsed,
                model=data.get("model") or self.model,
            )

        raise RuntimeError(f"Ollama call failed after {attempts} attempt(s): {last_error}")


def extract_json(text: str) -> dict | None:
    """Best-effort JSON object extraction from a model response."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:]
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(stripped[start:end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None
