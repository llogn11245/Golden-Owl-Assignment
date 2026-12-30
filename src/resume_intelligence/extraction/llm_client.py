"""LLM client built on LangChain.

LangChain is the transport layer (chat model construction, message handling,
usage reporting); the policy lives here:

* the provider and model tag are pinned in `config.yaml`, never auto-selected;
* calls are spaced by `llm.min_interval_s`;
* 408/429/5xx are retried with exponential backoff, 401/403 means a bad key
  (exit code 2);
* DeepSeek runs in JSON mode with thinking disabled, and the schema is enforced
  by `schema_validator` after the call;
* Gemini can enforce `responseSchema`; if the API rejects it, the request is
  retried once with JSON mime type only and the degradation is recorded;
* temperature 0 + fixed seed keep runs reproducible;
* each call's tokens are priced with `llm.pricing` (peak/off-peak, cache-hit and
  cache-miss rates) so `metrics.json`/`_manifest.json` report a real USD figure.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from resume_intelligence.config import LLMSettings, PricingSettings, api_key
from resume_intelligence.errors import ConfigurationError
from resume_intelligence.utils import get_logger

LOGGER = get_logger("extraction.llm")

_RETRYABLE = {408, 429, 500, 502, 503, 504}
_RETRY_HINT = re.compile(r"\b(408|429|500|502|503|504)\b")
_DEFAULT_BASE_URL = "https://api.deepseek.com"


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cache_hit_tokens: int = 0
    seconds: float = 0.0
    cached: bool = False
    cost_usd: float | None = None
    off_peak: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens + self.thought_tokens

    @property
    def usage(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "thought_tokens": self.thought_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
        }


def is_off_peak(moment: datetime) -> bool:
    """DeepSeek bills off-peak outside 01-04 and 06-10 UTC on weekdays."""
    if moment.weekday() >= 5:                 # Saturday/Sunday all off-peak
        return True
    hour = moment.hour
    return not (1 <= hour < 4 or 6 <= hour < 10)


def estimate_cost(pricing: PricingSettings, prompt_tokens: int, output_tokens: int,
                  cache_hit_tokens: int, moment: datetime) -> float | None:
    return pricing.cost(prompt_tokens, cache_hit_tokens, output_tokens,
                        off_peak=is_off_peak(moment))


def _status_of(exc: BaseException) -> int | None:
    """Best-effort HTTP status from an OpenAI- or Google-style exception."""
    for attribute in ("status_code", "http_status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    if isinstance(code, str) and code.isdigit():
        return int(code)
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    match = _RETRY_HINT.search(str(exc))
    return int(match.group(1)) if match else None


def _read_usage(message: Any) -> tuple[int, int, int, int]:
    """(prompt, output, thought, cache-hit) tokens of one LangChain message."""
    usage = getattr(message, "usage_metadata", None) or {}
    if not isinstance(usage, dict):
        usage = {}
    prompt = int(usage.get("input_tokens") or 0)
    output = int(usage.get("output_tokens") or 0)
    details = usage.get("output_token_details") or {}
    thoughts = int(details.get("reasoning") or 0) if isinstance(details, dict) else 0
    input_details = usage.get("input_token_details") or {}
    cache_hit = int(input_details.get("cache_read") or 0) if isinstance(input_details, dict) else 0

    if not prompt:
        meta = getattr(message, "response_metadata", None) or {}
        raw = meta.get("usage_metadata") if isinstance(meta, dict) else None
        if isinstance(raw, dict):
            prompt = int(raw.get("prompt_token_count") or raw.get("promptTokenCount")
                         or raw.get("prompt_tokens") or 0)
            output = int(raw.get("candidates_token_count") or raw.get("candidatesTokenCount")
                         or raw.get("completion_tokens") or 0)
            thoughts = int(raw.get("thoughts_token_count") or raw.get("thoughtsTokenCount") or 0)
            cache_hit = int(raw.get("prompt_cache_hit_tokens") or 0)
    return prompt, output, thoughts, cache_hit


def _text_of(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in {"text", None}:
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return str(content)


class LLMClient:
    """One provider, one model tag, retries and pricing."""

    def __init__(self, settings: LLMSettings):
        self.settings = settings
        self.provider = settings.provider
        self.model = settings.model.strip()
        self.degradations: list[str] = []
        self._llm: Any = None
        self._schema_disabled = self.provider == "deepseek" or settings.response_format == "json"
        self._last_call = 0.0

    # -- construction ------------------------------------------------------ #
    def _build(self):
        if self.provider == "deepseek":
            from langchain_deepseek import ChatDeepSeek

            kwargs: dict[str, Any] = {
                "model": self.model,
                "api_key": api_key(self.settings),
                "temperature": self.settings.temperature,
                "max_tokens": self.settings.max_output_tokens,
                "timeout": self.settings.timeout_s,
                "max_retries": 0,               # retries are handled here
            }
            if self.settings.seed is not None:
                kwargs["seed"] = self.settings.seed
            if self.settings.thinking == "disabled":
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            return ChatDeepSeek(**kwargs)

        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {
            "model": self.model,
            "google_api_key": api_key(self.settings),
            "temperature": self.settings.temperature,
            "max_output_tokens": self.settings.max_output_tokens,
            "retries": 0,
            "request_timeout": self.settings.timeout_s,
        }
        if self.settings.seed is not None:
            kwargs["seed"] = self.settings.seed
        if self.settings.thinking == "disabled":
            kwargs["thinking_budget"] = 0
        if not self._schema_disabled:
            kwargs["response_mime_type"] = "application/json"
        return ChatGoogleGenerativeAI(**kwargs)

    @property
    def llm(self):
        if self._llm is None:
            self._llm = self._build()
        return self._llm

    # -- verification ------------------------------------------------------ #
    def available_models(self) -> list[str]:
        """Model tags this key can call (used to explain a bad tag)."""
        if self.provider == "deepseek":
            return self._deepseek_models()
        return self._gemini_models()

    def _deepseek_models(self) -> list[str]:
        import requests

        base = (self.settings.base_url or _DEFAULT_BASE_URL).rstrip("/")
        try:
            response = requests.get(
                f"{base}/models",
                headers={"Authorization": f"Bearer {api_key(self.settings)}"},
                timeout=30,
            )
        except OSError as exc:
            raise ConfigurationError(f"cannot reach {base}: {exc}") from exc
        if response.status_code in {401, 403}:
            raise ConfigurationError(
                f"DeepSeek rejected the API key ({response.status_code}). "
                "Check DEEPSEEK_API_KEY in .env."
            )
        if response.status_code >= 400:
            raise ConfigurationError(
                f"DeepSeek /models returned {response.status_code}: {response.text[:200]}"
            )
        payload = response.json() or {}
        names = [str(item.get("id")) for item in payload.get("data") or [] if item.get("id")]
        if not names:
            raise ConfigurationError("DeepSeek returned no model for this key")
        return sorted(set(names))

    def _gemini_models(self) -> list[str]:
        from google import genai

        client = genai.Client(api_key=api_key(self.settings))
        names: list[str] = []
        for model in client.models.list():
            actions = getattr(model, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            name = str(getattr(model, "name", "")).split("/")[-1]
            if name:
                names.append(name)
        if not names:
            raise ConfigurationError("this API key cannot see any text model")
        return sorted(set(names))

    def verify_model(self) -> str:
        available = self.available_models()
        if self.model in available:
            return self.model
        raise ConfigurationError(
            f"model {self.model!r} is not available to this key "
            f"(llm.model in config.yaml).\n"
            f"Available: {', '.join(available) if len(available) <= 30 else ', '.join(available[:30]) + ', ...'}"
        )

    # -- generation -------------------------------------------------------- #
    def _wait_for_slot(self) -> None:
        interval = self.settings.min_interval_s
        if interval <= 0:
            return
        remaining = interval - (time.monotonic() - self._last_call)
        if remaining > 0:
            time.sleep(remaining)

    def _backoff(self, attempt: int) -> float:
        return min(2 ** (attempt + 1), 60)

    def generate(self, system_instruction: str, prompt: str,
                 response_schema: dict | None = None) -> LLMResponse:
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [SystemMessage(content=system_instruction), HumanMessage(content=prompt)]
        attempts = max(1, self.settings.max_retries + 1)
        last_error: BaseException | None = None

        for attempt in range(attempts):
            self._wait_for_slot()
            llm = self._bind(response_schema)
            started = time.monotonic()
            try:
                message = llm.invoke(messages)
            except Exception as exc:  # transport, quota, schema rejection
                self._last_call = time.monotonic()
                last_error = exc
                status = _status_of(exc)
                if status is not None and status in _RETRYABLE:
                    delay = self._backoff(attempt)
                    LOGGER.warning("%s %s, retry %d/%d in %.0fs",
                                   self.provider, status, attempt + 1, attempts, delay)
                    if attempt + 1 < attempts:
                        time.sleep(delay)
                    continue
                if status == 400 and self._downgrade(str(exc)):
                    continue
                if status in {401, 403}:
                    raise ConfigurationError(
                        f"{self.provider} refused the request ({status}): {exc}\n"
                        f"Check {self.provider} API key in .env."
                    ) from exc
                raise
            self._last_call = time.monotonic()
            prompt_tokens, output_tokens, thought_tokens, cache_hit = _read_usage(message)
            moment = datetime.now(timezone.utc)
            return LLMResponse(
                text=_text_of(message),
                model=self.model,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                thought_tokens=thought_tokens,
                cache_hit_tokens=cache_hit,
                seconds=time.monotonic() - started,
                cost_usd=estimate_cost(self.settings.pricing, prompt_tokens,
                                       output_tokens, cache_hit, moment),
                off_peak=is_off_peak(moment),
            )

        raise ConfigurationError(
            f"{self.provider} call failed after {attempts} attempt(s): "
            f"{type(last_error).__name__}: {last_error}"
        )

    def _bind(self, response_schema: dict | None):
        llm = self.llm
        if self.provider == "deepseek":
            # JSON mode; the schema travels in the prompt and is enforced after.
            return llm.bind(response_format={"type": "json_object"})
        if response_schema is not None and not self._schema_disabled:
            return llm.bind(response_schema=response_schema,
                            response_mime_type="application/json")
        if not self._schema_disabled:
            return llm.bind(response_mime_type="application/json")
        return llm

    def _downgrade(self, message: str) -> bool:
        lowered = message.lower()
        if self.provider == "gemini" and (("thinking" in lowered or "thought" in lowered)
                                          and self.settings.thinking != "disabled"):
            self.degradations.append("thinking disabled by the API")
            self._llm = None
            LOGGER.warning("model rejected thinking_budget; retrying without it")
            return True
        if self.provider == "gemini" and response_schema_rejected(lowered) and not self._schema_disabled:
            self._schema_disabled = True
            self.degradations.append("response_schema rejected: JSON mime type only")
            LOGGER.warning("model rejected response_schema; retrying with JSON only")
            return True
        return False


def response_schema_rejected(message: str) -> bool:
    needle = ("response_schema", "responseschema", "response schema", "invalid json payload")
    return any(token in message for token in needle)


__all__ = [
    "LLMClient",
    "LLMResponse",
    "estimate_cost",
    "is_off_peak",
    "response_schema_rejected",
]
