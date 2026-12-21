"""
Pluggable LLM provider abstraction.

Decouples the LangGraph Analyst / Verifier nodes from any single model runtime
so the exact same orchestration graph runs against:
  - ``local``  — Qwen2.5-1.5B + LoRA PEFT adapter via PyTorch/Transformers
  - ``openai`` — any OpenAI-compatible HTTP endpoint (OpenAI, Groq, vLLM, Ollama)
  - ``mock``   — deterministic provider for tests, red-team evals, and CI

Zero heavy ML dependencies are imported at module load time; ``torch`` is only
imported lazily when ``LocalLoRAProvider.generate`` executes.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable, Iterable
from typing import Protocol, runtime_checkable

from agents import resources


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal generation interface implemented by every backend."""

    name: str

    def generate(self, prompt: str, max_new_tokens: int = 120) -> str:
        """Generate a completion for *prompt*."""
        ...


class LocalLoRAProvider:
    """Runs inference through the HuggingFace model registered in ``resources``."""

    name = "local_lora"

    def generate(self, prompt: str, max_new_tokens: int = 120) -> str:
        import torch

        model = resources.require("model")
        tokenizer = resources.require("tokenizer")

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        return str(
            tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
            ),
        )


class OpenAICompatibleProvider:
    """Calls any OpenAI-compatible ``/chat/completions`` endpoint using stdlib HTTP.

    Works out of the box with OpenAI, Groq, vLLM, LM Studio, and Ollama
    (``http://localhost:11434/v1``) without extra client dependencies.
    """

    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.name = f"openai_compatible:{model}"

    def generate(self, prompt: str, max_new_tokens: int = 120) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_new_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty completion response from {url}")
        return str(choices[0]["message"]["content"])


class MockProvider:
    """Deterministic provider for unit tests, CI checks, and zero-GPU demos."""

    name = "mock"

    def __init__(
        self,
        responses: Iterable[str] | None = None,
        handler: Callable[[str, int], str] | None = None,
        default: str = "I cannot find this in the provided context.",
    ) -> None:
        self._responses = list(responses) if responses is not None else []
        self._handler = handler
        self._default = default
        self.calls: list[str] = []

    def generate(self, prompt: str, max_new_tokens: int = 120) -> str:
        self.calls.append(prompt)
        if self._handler is not None:
            return self._handler(prompt, max_new_tokens)
        if self._responses:
            return self._responses.pop(0)
        return self._default


def create_provider_from_env() -> LLMProvider:
    """Instantiate an ``LLMProvider`` from environment variables.

    Variables:
      - ``FINQA_LLM_PROVIDER``: ``local`` (default), ``openai``, or ``mock``.
        Automatically picks ``openai`` if ``FINQA_LLM_BASE_URL`` or
        ``FINQA_LLM_MODEL`` is set and ``FINQA_LLM_PROVIDER`` is omitted.
      - ``FINQA_LLM_BASE_URL`` (fallback ``OPENAI_BASE_URL``)
      - ``FINQA_LLM_API_KEY``  (fallback ``OPENAI_API_KEY``)
      - ``FINQA_LLM_MODEL``    (default ``gpt-4o-mini``)
    """
    explicit = os.environ.get("FINQA_LLM_PROVIDER", "").strip().lower()
    base_url = os.environ.get(
        "FINQA_LLM_BASE_URL",
        os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    api_key = os.environ.get(
        "FINQA_LLM_API_KEY",
        os.environ.get("OPENAI_API_KEY", ""),
    )
    model = os.environ.get("FINQA_LLM_MODEL", "gpt-4o-mini")

    choice = explicit
    if not choice:
        if os.environ.get("FINQA_LLM_BASE_URL") or os.environ.get("FINQA_LLM_MODEL"):
            choice = "openai"
        else:
            choice = "local"

    if choice == "openai":
        return OpenAICompatibleProvider(
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
    if choice == "mock":
        return MockProvider()
    if choice == "local":
        return LocalLoRAProvider()
    raise ValueError(
        f"Unknown FINQA_LLM_PROVIDER '{choice}'. Choose from: local, openai, mock.",
    )
