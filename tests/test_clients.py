import httpx
import pytest

from src.llm.client import OllamaClient, OpenAICompatibleClient


def test_ollama_retries_then_succeeds():
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("offline")
        return httpx.Response(200, json={"response": "positive", "prompt_eval_count": 10, "eval_count": 1})

    config = {"backend": "ollama", "url": "http://ollama", "model": "mock", "temperature": 0, "max_tokens": 16, "timeout_seconds": 1, "retries": 1, "retry_delay_seconds": 0}
    client = OllamaClient(config)
    client.client = httpx.Client(transport=httpx.MockTransport(handler))
    result = client.generate("hello")
    assert result.text == "positive" and result.retries == 1 and attempts == 2


def test_ollama_timeout():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    config = {"backend": "ollama", "url": "http://ollama", "model": "mock", "temperature": 0, "max_tokens": 16, "timeout_seconds": 1, "retries": 0, "retry_delay_seconds": 0}
    client = OllamaClient(config)
    client.client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="indisponível"):
        client.generate("hello")


def test_openai_compatible(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")

    def handler(request):
        assert request.headers["authorization"] == "Bearer test-only"
        return httpx.Response(200, json={"choices": [{"message": {"content": "negative"}}], "usage": {"prompt_tokens": 12, "completion_tokens": 1}})

    config = {"backend": "openai_compatible", "url": "http://api/v1", "model": "mock", "temperature": 0, "max_tokens": 16, "timeout_seconds": 1, "retries": 0, "retry_delay_seconds": 0}
    client = OpenAICompatibleClient(config)
    client.client = httpx.Client(transport=httpx.MockTransport(handler))
    result = client.generate("review")
    assert (result.text, result.input_tokens, result.output_tokens) == ("negative", 12, 1)
