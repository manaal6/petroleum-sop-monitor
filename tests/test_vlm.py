"""Tests for the provider-agnostic VLM verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

import gopetrol.vlm as vlm


class FakeResponse:
    def __init__(self, body: str) -> None:
        self.body = body

    def read(self) -> bytes:
        return self.body.encode("utf-8")

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_parse_fenced_json_verdict() -> None:
    verdict = vlm.parse_vlm_verdict(
        '```json\n{"clamp": "connected", "confidence": 0.91, "reason": "clip on rail"}\n```',
        model="test",
        latency_s=1.2,
    )
    assert verdict.clamp == "connected"
    assert verdict.confidence == pytest.approx(0.91)
    assert verdict.reason == "clip on rail"
    assert verdict.suggested_review == "dismissed"


def test_parse_plain_text_verdict_handles_negation() -> None:
    verdict = vlm.parse_vlm_verdict("The clamp is not connected to the tanker.")
    assert verdict.clamp == "disconnected"
    assert verdict.suggested_review == "confirmed"


def test_http_client_sends_openai_style_image_request(
    tmp_path: Path, monkeypatch
) -> None:
    image = tmp_path / "crop.jpg"
    image.write_bytes(b"fake-jpeg")
    captured: dict[str, object] = {}

    def fake_urlopen(request, timeout):  # noqa: ANN001, ANN202
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse(
            json.dumps(
                {
                    "model": "vision-test",
                    "choices": [
                        {
                            "message": {
                                "content": '{"clamp":"disconnected","confidence":88,"reason":"clip hanging"}'
                            }
                        }
                    ],
                }
            )
        )

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fake_urlopen)
    client = vlm.HttpVLMClient(
        "http://vision.local/v1/chat/completions",
        "vision-test",
        api_key="secret",
        timeout_s=12,
        max_calls_per_minute=0,
    )
    verdict = client.verify(image)

    request = captured["request"]
    payload = json.loads(request.data.decode("utf-8"))
    assert request.full_url == "http://vision.local/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer secret"
    assert request.get_header("User-agent") == vlm.USER_AGENT
    assert captured["timeout"] == 12
    assert payload["model"] == "vision-test"
    content = payload["messages"][0]["content"]
    assert content[0]["type"] == "text"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert verdict.clamp == "disconnected"
    assert verdict.confidence == pytest.approx(0.88)
    assert verdict.model == "vision-test"


def test_http_client_rate_limit(tmp_path: Path, monkeypatch) -> None:
    image = tmp_path / "crop.jpg"
    image.write_bytes(b"fake-jpeg")

    def fake_urlopen(request, timeout):  # noqa: ANN001, ANN202
        return FakeResponse(
            json.dumps({"choices": [{"message": {"content": '{"clamp":"unclear"}'}}]})
        )

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fake_urlopen)
    client = vlm.HttpVLMClient(
        "http://vision.local/v1/chat/completions",
        "vision-test",
        max_calls_per_minute=1,
    )
    assert client.verify(image).clamp == "unclear"
    with pytest.raises(vlm.VLMError, match="rate limit"):
        client.verify(image)


def test_crop_size_gate_skips_tiny_evidence_without_api_call(
    tmp_path: Path, monkeypatch
) -> None:
    image = tmp_path / "tiny.png"
    Image.new("RGB", (64, 48)).save(image)
    called = {"value": False}

    def fake_urlopen(request, timeout):  # noqa: ANN001, ANN202
        called["value"] = True
        return FakeResponse(
            json.dumps({"choices": [{"message": {"content": '{"clamp":"connected"}'}}]})
        )

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fake_urlopen)
    client = vlm.HttpVLMClient(
        "http://vision.local/v1/chat/completions",
        "vision-test",
        max_calls_per_minute=1,
        min_evidence_px=224,
    )
    first = client.verify(image)
    second = client.verify(image)

    assert called["value"] is False
    assert first.clamp == "unclear"
    assert first.confidence == 0.0
    assert "64x48px" in first.reason
    assert "224px minimum" in first.reason
    assert second.clamp == "unclear"


def test_crop_size_gate_allows_evidence_at_minimum(
    tmp_path: Path, monkeypatch
) -> None:
    image = tmp_path / "ok.png"
    Image.new("RGB", (224, 224)).save(image)

    def fake_urlopen(request, timeout):  # noqa: ANN001, ANN202
        return FakeResponse(
            json.dumps({"choices": [{"message": {"content": '{"clamp":"connected"}'}}]})
        )

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fake_urlopen)
    client = vlm.HttpVLMClient(
        "http://vision.local/v1/chat/completions",
        "vision-test",
        max_calls_per_minute=0,
        min_evidence_px=224,
    )
    verdict = client.verify(image)
    assert verdict.clamp == "connected"


def test_pick_evidence_prefers_clamp_crop(tmp_path: Path) -> None:
    screenshot = tmp_path / "frame.jpg"
    context = tmp_path / "context.jpg"
    clamp = tmp_path / "clamp.jpg"
    for path in (screenshot, context, clamp):
        path.write_bytes(b"x")
    selected = vlm.pick_evidence(
        {"screenshot": str(screenshot), "crop": str(context), "clamp_crop": str(clamp)}
    )
    assert selected == clamp


def test_build_verifier_disabled() -> None:
    assert vlm.build_verifier({"enabled": False}) is None
    client = vlm.build_verifier(
        {
            "enabled": "true",
            "provider": "http",
            "endpoint": "http://vision.local/v1/chat/completions",
            "model": "vision-test",
        }
    )
    assert isinstance(client, vlm.HttpVLMClient)
    assert vlm.build_verifier({"enabled": "false"}) is None


def test_build_verifier_passes_crop_size_gate() -> None:
    client = vlm.build_verifier(
        {
            "enabled": True,
            "provider": "http",
            "endpoint": "http://vision.local/v1/chat/completions",
            "model": "vision-test",
            "min_evidence_px": 300,
        }
    )
    assert isinstance(client, vlm.HttpVLMClient)
    assert client.min_evidence_px == 300

    default_client = vlm.build_verifier(
        {
            "enabled": True,
            "provider": "http",
            "endpoint": "http://vision.local/v1/chat/completions",
            "model": "vision-test",
        }
    )
    assert isinstance(default_client, vlm.HttpVLMClient)
    assert default_client.min_evidence_px == vlm.DEFAULT_MIN_EVIDENCE_PX


def test_build_verifier_xai_uses_xai_api_key(monkeypatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-secret")
    client = vlm.build_verifier(
        {
            "enabled": True,
            "provider": "xai",
            "endpoint": "https://api.x.ai/v1/chat/completions",
            "model": "grok-4.7",
        }
    )
    assert isinstance(client, vlm.HttpVLMClient)
    assert client.api_key == "xai-secret"


def test_build_verifier_groq_defaults_and_rate_cap(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret")
    client = vlm.build_verifier({"enabled": True, "provider": "groq"})
    assert isinstance(client, vlm.HttpVLMClient)
    assert client.endpoint == "https://api.groq.com/openai/v1/chat/completions"
    assert client.model == "qwen/qwen3.8-27b"
    assert client.api_key == "groq-secret"
    assert client.max_calls_per_minute == 2
