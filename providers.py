"""AI model providers used by the PDF translator.

Each provider exposes one method, ``complete(system, user, schema) -> str``,
that returns the model's raw JSON text. Claude goes through the official
Anthropic SDK; every other provider goes through an OpenAI-compatible
Chat Completions endpoint (OpenAI, Gemini, DeepSeek, Ollama, LM Studio, ...).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class TranslationError(RuntimeError):
    """The model declined or returned something unusable."""


class OutputTooLong(TranslationError):
    """The model hit its output limit; the caller should send a smaller batch."""


class QuotaExhausted(RuntimeError):
    """The key's daily / billing quota is used up: retrying today is pointless."""


@dataclass(frozen=True)
class Preset:
    kind: str  # "anthropic" or "openai"
    model: str
    base_url: str | None = None
    key_env: tuple[str, ...] = ()
    fixed_key: str | None = None
    batch_chars: int = 4000  # how much source text to send per request


PRESETS: dict[str, Preset] = {
    "claude": Preset("anthropic", "claude-opus-5-5", key_env=("ANTHROPIC_API_KEY",)),
    "openai": Preset("openai", "gpt-5-mini", key_env=("OPENAI_API_KEY",)),
    # Free Gemini keys allow only ~20 requests per model per day: send big batches (1M-token context).
    "gemini": Preset(
        "openai",
        "gemini-3.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_env=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        batch_chars=15000,
    ),
    "deepseek": Preset(
        "openai", "deepseek-chat", base_url="https://api.deepseek.com", key_env=("DEEPSEEK_API_KEY",)
    ),
    # Local models: no key, small context windows -> smaller batches.
    "ollama": Preset(
        "openai", "qwen2.5:7b", base_url="http://localhost:11434/v1", fixed_key="ollama", batch_chars=1500
    ),
    # Any other OpenAI-compatible server (LM Studio, vLLM, Groq, OpenRouter, ...): pass base_url.
    "custom": Preset("openai", "", key_env=("OPENAI_API_KEY",)),
}

# Claude models that support the server-side refusal fallback ("default" form).
_CLAUDE_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


class ClaudeProvider:
    def __init__(self, model: str, api_key: str | None = None, effort: str | None = None):
        import anthropic

        self.model = model
        self.effort = effort
        # With no api_key the SDK reads ANTHROPIC_API_KEY (or an `ant auth login` profile).
        self.client = anthropic.Anthropic(api_key=api_key or None, max_retries=5)

    def complete(self, system: str, user: str, schema: dict) -> str:
        output_config: dict = {"format": {"type": "json_schema", "schema": schema}}
        if self.effort:
            output_config["effort"] = self.effort
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config=output_config,
        )
        if self.model in _CLAUDE_FALLBACK_MODELS:
            # If a safety classifier wrongly declines a page, the API retries it on
            # Anthropic's recommended fallback model instead of failing the job.
            response = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            response = self.client.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            raise TranslationError("Model từ chối dịch đoạn này.")
        if response.stop_reason == "max_tokens":
            raise OutputTooLong("Kết quả quá dài.")
        return "".join(block.text for block in response.content if block.type == "text")


class OpenAICompatProvider:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key, max_retries=2)  # rate limits are retried (slower) in pdf_translator._complete
        self.json_mode = True

    def complete(self, system: str, user: str, schema: dict) -> str:
        import openai

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            if self.json_mode:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, response_format={"type": "json_object"}
                )
            else:
                response = self.client.chat.completions.create(model=self.model, messages=messages)
        except openai.BadRequestError:
            # Some servers don't support JSON mode; the prompt still asks for JSON.
            if not self.json_mode:
                raise
            self.json_mode = False
            return self.complete(system, user, schema)

        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise OutputTooLong("Kết quả quá dài.")
        return choice.message.content or ""


def make_provider(
    name: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    effort: str | None = None,
):
    """Build a provider from a preset name, with optional overrides."""
    if name not in PRESETS:
        raise ValueError(f"Provider không hợp lệ: {name}. Chọn một trong: {', '.join(PRESETS)}")
    preset = PRESETS[name]
    model = model or preset.model
    if not model:
        raise ValueError("Chưa nhập tên model (ô Model, hoặc --model khi dùng dòng lệnh).")

    if not api_key:
        api_key = preset.fixed_key or next((os.environ[k] for k in preset.key_env if os.environ.get(k)), None)

    missing_key = ValueError(
        f"Chưa có API key: dán key vào ô API key (hoặc đặt {' hoặc '.join(preset.key_env) or 'API key'} trong file .env)."
    )
    if preset.kind == "anthropic":
        # Without a key the SDK can still use `ant auth login` credentials; otherwise say what's missing.
        logged_in = any(os.environ.get(k) for k in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")) or (
            Path.home() / ".config" / "anthropic"
        ).is_dir()
        if not api_key and not logged_in:
            raise missing_key
        return ClaudeProvider(model, api_key=api_key, effort=effort)

    base_url = base_url or preset.base_url
    if name == "custom" and not base_url:
        raise ValueError("Provider 'custom' cần Base URL (ví dụ http://localhost:1234/v1; dòng lệnh: --base-url).")
    if not api_key:
        raise missing_key
    return OpenAICompatProvider(model, base_url=base_url, api_key=api_key)
