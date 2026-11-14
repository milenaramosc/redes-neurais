"""Clientes HTTP intercambiáveis para Ollama e API OpenAI-compatible."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx


@dataclass
class Generation:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    retries: int = 0


class LLMClient:
    def __init__(self, config: dict):
        self.config = config
        self.client = httpx.Client(timeout=config["timeout_seconds"])

    def generate(self, prompt: str) -> Generation:
        raise NotImplementedError

    def identity(self) -> dict:
        return {"backend": self.config["backend"], "model": self.config["model"], "url": self.config["url"]}

    def _request(self, url: str, payload: dict, headers: dict | None = None) -> tuple[dict, int]:
        for attempt in range(self.config["retries"] + 1):
            try:
                response = self.client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                return response.json(), attempt
            except (httpx.HTTPError, ValueError) as error:
                if attempt == self.config["retries"]:
                    raise RuntimeError(f"LLM indisponível após {attempt + 1} tentativas: {error}") from error
                time.sleep(self.config["retry_delay_seconds"] * (attempt + 1))
        raise AssertionError("inacessível")


class OllamaClient(LLMClient):
    def generate(self, prompt: str) -> Generation:
        data, retries = self._request(f"{self.config['url'].rstrip('/')}/api/generate", {"model": self.config["model"], "prompt": prompt, "stream": False, "options": {"temperature": self.config["temperature"], "num_predict": self.config["max_tokens"]}})
        return Generation(data["response"], data.get("prompt_eval_count"), data.get("eval_count"), retries)

    def identity(self) -> dict:
        info = super().identity()
        try:
            response = self.client.post(f"{self.config['url'].rstrip('/')}/api/show", json={"model": self.config["model"]})
            response.raise_for_status()
            data = response.json()
            tags = self.client.get(f"{self.config['url'].rstrip('/')}/api/tags")
            tags.raise_for_status()
            version = self.client.get(f"{self.config['url'].rstrip('/')}/api/version")
            version.raise_for_status()
            matching = [item for item in tags.json().get("models", []) if item.get("name") == self.config["model"]]
            info.update({"digest": matching[0].get("digest") if matching else None, "ollama_version": version.json().get("version"), "details": data.get("details"), "model_info": data.get("model_info")})
        except httpx.HTTPError as error:
            info["identity_error"] = str(error)
        return info


class OpenAICompatibleClient(LLMClient):
    def generate(self, prompt: str) -> Generation:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY não configurada")
        data, retries = self._request(f"{self.config['url'].rstrip('/')}/chat/completions", {"model": self.config["model"], "messages": [{"role": "user", "content": prompt}], "temperature": self.config["temperature"], "max_tokens": self.config["max_tokens"]}, {"Authorization": f"Bearer {key}"})
        usage = data.get("usage") or {}
        return Generation(data["choices"][0]["message"]["content"], usage.get("prompt_tokens"), usage.get("completion_tokens"), retries)


def make_client(config: dict) -> LLMClient:
    if config["backend"] == "ollama":
        return OllamaClient(config)
    if config["backend"] == "openai_compatible":
        return OpenAICompatibleClient(config)
    raise ValueError(f"Backend desconhecido: {config['backend']}")
