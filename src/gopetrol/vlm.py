"""On-demand vision-language verification for safety alerts.

The verifier is deliberately provider-agnostic: it speaks the OpenAI-compatible
chat-completions API used by Ollama, vLLM, LM Studio, and hosted vision models.
It is never called per frame; the dashboard/API calls it on one alert crop when
an operator asks for a second opinion.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

EVIDENCE_FIELDS = ("clamp_crop", "crop", "screenshot")
CLAMP_STATES = ("connected", "disconnected", "unclear")
USER_AGENT = "gopetrol-sop/0.2"
DEFAULT_MIN_EVIDENCE_PX = 224

DEFAULT_QUESTION = (
    "You are checking one evidence crop from a fuel-tanker unloading station. "
    "Look for the grounding clamp / crocodile clip and its cable. Is the clamp "
    "visibly connected to the tanker or the grounded point? If the clamp is not "
    "visible or the image is too unclear to tell, answer unclear; do not guess. "
    'Reply with only JSON: {"clamp": "connected" | "disconnected" | "unclear", '
    '"confidence": 0.0, "reason": "short reason"}'
)


class VLMError(RuntimeError):
    """Raised when the verifier endpoint fails or returns an unusable answer."""


@dataclass(frozen=True)
class VLMVerdict:
    clamp: str
    confidence: float
    reason: str = ""
    raw: str = ""
    model: str = ""
    latency_s: float = 0.0

    @property
    def suggested_review(self) -> str:
        if self.clamp == "connected":
            return "dismissed"
        if self.clamp == "disconnected":
            return "confirmed"
        return "pending"

    def summary(self) -> str:
        return (
            f"VLM: clamp {self.clamp} "
            f"(confidence {self.confidence:.2f})"
            + (f" — {self.reason}" if self.reason else "")
        )


class VLMClient(Protocol):
    def verify(self, image_path: str | Path, question: str | None = None) -> VLMVerdict:
        ...


def _normalise_clamp(value: object) -> str:
    text = str(value or "").strip().lower()
    if text in {"connected", "attached", "yes", "true", "1"}:
        return "connected"
    if text in {
        "disconnected",
        "detached",
        "not connected",
        "not_connected",
        "no",
        "false",
        "0",
    }:
        return "disconnected"
    return "unclear"


def _normalise_confidence(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if 1.0 < number <= 100.0:
        number /= 100.0
    return max(0.0, min(1.0, number))


def parse_vlm_verdict(
    text: str,
    *,
    model: str = "",
    latency_s: float = 0.0,
) -> VLMVerdict:
    """Parse a JSON answer, tolerating markdown fences and extra prose."""
    raw = (text or "").strip()
    if not raw:
        raise VLMError("empty VLM response")

    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidate = raw[start : end + 1]
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            payload = None
    else:
        payload = None

    if isinstance(payload, dict):
        clamp = _normalise_clamp(
            payload.get("clamp")
            or payload.get("verdict")
            or payload.get("answer")
            or payload.get("state")
        )
        confidence = _normalise_confidence(
            payload.get("confidence")
            or payload.get("score")
            or payload.get("probability")
        )
        reason = str(
            payload.get("reason")
            or payload.get("explanation")
            or payload.get("note")
            or ""
        ).strip()
    else:
        lower = raw.lower()
        if "disconnected" in lower or "not connected" in lower or "detached" in lower:
            clamp = "disconnected"
        elif "connected" in lower or "attached" in lower:
            clamp = "connected"
        else:
            clamp = "unclear"
        confidence = 0.0
        reason = raw[:240]

    return VLMVerdict(
        clamp=clamp,
        confidence=confidence,
        reason=reason,
        raw=raw[:2000],
        model=model,
        latency_s=latency_s,
    )


def pick_evidence(row: dict[str, Any]) -> Path | None:
    """Return the best existing evidence image for an alert row."""
    for field in EVIDENCE_FIELDS:
        value = row.get(field)
        if isinstance(value, str) and value:
            path = Path(value)
            if path.is_file():
                return path
    return None


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - Pillow is a runtime dependency
        raise VLMError("Pillow is required for the VLM crop-size gate") from exc
    try:
        with Image.open(path) as image:
            return image.size
    except OSError as exc:
        raise VLMError(f"cannot read evidence image {path}: {exc}") from exc


class HttpVLMClient:
    """Minimal OpenAI-compatible vision client; Pillow only reads crop size."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api_key: str = "",
        timeout_s: float = 60.0,
        max_calls_per_minute: int = 10,
        min_evidence_px: int = 0,
    ) -> None:
        if not endpoint:
            raise VLMError("VLM endpoint is empty")
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.max_calls_per_minute = max(0, int(max_calls_per_minute))
        self.min_evidence_px = max(0, int(min_evidence_px))
        self._calls: deque[float] = deque()

    def _check_rate(self) -> None:
        if not self.max_calls_per_minute:
            return
        now = time.monotonic()
        while self._calls and now - self._calls[0] >= 60.0:
            self._calls.popleft()
        if len(self._calls) >= self.max_calls_per_minute:
            raise VLMError(
                f"VLM rate limit reached ({self.max_calls_per_minute}/minute)"
            )
        self._calls.append(now)

    def _payload(self, image_path: Path, question: str) -> dict[str, Any]:
        suffix = image_path.suffix.lower()
        mime = {
            ".png": "image/png",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
        }.get(suffix, "image/jpeg")
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 200,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{encoded}"},
                        },
                    ],
                }
            ],
        }

    @staticmethod
    def _content(body: str) -> tuple[str, str]:
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise VLMError(f"VLM returned non-JSON HTTP body: {body[:200]}") from exc
        model = str(data.get("model") or "")
        choices = data.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict)
                )
            if isinstance(content, str) and content.strip():
                return content, model
        response = data.get("response")
        if isinstance(response, str) and response.strip():
            return response, model
        raise VLMError(f"VLM response has no message content: {body[:200]}")

    def verify(
        self,
        image_path: str | Path,
        question: str | None = None,
    ) -> VLMVerdict:
        path = Path(image_path)
        if not path.is_file():
            raise VLMError(f"evidence image not found: {path}")
        if self.min_evidence_px:
            width, height = _image_size(path)
            if min(width, height) < self.min_evidence_px:
                return VLMVerdict(
                    clamp="unclear",
                    confidence=0.0,
                    reason=(
                        f"evidence image {width}x{height}px is smaller than the "
                        f"{self.min_evidence_px}px minimum; use a closer, "
                        "higher-resolution crop"
                    ),
                    model=self.model,
                )
        self._check_rate()

        payload = self._payload(path, question or DEFAULT_QUESTION)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise VLMError(
                f"VLM request failed: HTTP {exc.code}" + (f": {detail}" if detail else "")
            ) from exc
        except Exception as exc:  # noqa: BLE001 - surface endpoint errors to the caller
            raise VLMError(f"VLM request failed: {exc}") from exc
        latency = time.monotonic() - started

        content, response_model = self._content(body)
        return parse_vlm_verdict(
            content,
            model=response_model or self.model,
            latency_s=latency,
        )


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def build_verifier(config: dict[str, Any] | None) -> VLMClient | None:
    """Return a verifier, or None when VLM checking is disabled."""
    cfg = config or {}
    if not _as_bool(cfg.get("enabled", False)):
        return None
    provider = str(cfg.get("provider", "http")).strip().lower()
    if provider in {"none", "off", "disabled"}:
        return None
    if provider not in {
        "http",
        "local",
        "ollama",
        "openai",
        "xai",
        "grok",
        "groq",
    }:
        raise VLMError(f"unsupported VLM provider: {provider}")

    defaults = {
        "ollama": (
            "http://127.0.0.1:11434/v1/chat/completions",
            "qwen2.5vl:7b",
        ),
        "xai": ("https://api.x.ai/v1/chat/completions", "grok-4.7"),
        "grok": ("https://api.x.ai/v1/chat/completions", "grok-4.7"),
        "groq": (
            "https://api.groq.com/openai/v1/chat/completions",
            "qwen/qwen3.8-27b",
        ),
    }
    endpoint, default_model = defaults.get(provider, ("", ""))
    endpoint = str(cfg.get("endpoint") or endpoint)
    model = str(cfg.get("model") or default_model)
    if not endpoint:
        raise VLMError(f"VLM endpoint is not configured for provider {provider}")

    api_key = str(cfg.get("api_key") or "")
    key_env = str(cfg.get("api_key_env") or "").strip()
    if not api_key and key_env:
        api_key = os.environ.get(key_env, "")
    if not api_key and provider in {"xai", "grok"}:
        api_key = os.environ.get("XAI_API_KEY", "")
    if not api_key and provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY", "")

    max_calls = int(cfg.get("max_calls_per_minute", 10))
    if provider == "groq":
        # Groq's on-demand Qwen vision model allows 7k input tokens/minute;
        # two 2k-token image calls per minute is the safe default.
        max_calls = min(max_calls, 2)

    return HttpVLMClient(
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        timeout_s=float(cfg.get("timeout_s", 60)),
        max_calls_per_minute=max_calls,
        min_evidence_px=int(
            cfg.get("min_evidence_px", DEFAULT_MIN_EVIDENCE_PX) or 0
        ),
    )
