import json

import httpx
import pytest

from researchiq.config import Settings
from researchiq.generation import (
    AnthropicLLM,
    ExtractiveAnswerer,
    LLMAnswerer,
    OllamaLLM,
    OpenAILLM,
    build_citations,
    build_llm,
    ensure_citations,
)
from researchiq.generation.answerer import NO_ANSWER, build_prompt
from researchiq.schemas import Chunk, ContextBlock


def block(n, text, section="S", doc="Paper", page=None):
    return ContextBlock(n, Chunk(f"c{n}", "d", doc, text, section, page, n), text)


def test_citations_validate_markers_and_describe_papers():
    blocks = [block(1, "LagMixer has 1.2 million parameters.", "Method", "LagMixer: MLPs", 2)]
    text, cites = build_citations("It is small [1]. Invented [9].", blocks)
    assert "[9]" not in text and (cites[0].doc, cites[0].section, cites[0].page) == (
        "LagMixer: MLPs",
        "Method",
        2,
    )
    assert "[1]" in ensure_citations("LagMixer has 1.2 million parameters.", blocks)


def test_extractive_answerer_uses_section_heading_and_abstains():
    blocks = [
        block(1, "SparseTide assumes a stable dominant period.", "Limitations"),
        block(2, "We train for 30 epochs.", "Method"),
    ]
    assert (
        ExtractiveAnswerer().answer("What are the limitations?", blocks).text.startswith("SparseTide assumes")
    )
    assert (
        ExtractiveAnswerer().answer("quantum chromodynamics", blocks).text == NO_ANSWER
        and ExtractiveAnswerer().answer("x", []).text == NO_ANSWER
    )


class Recorder:
    name = "fake"

    def __init__(self):
        self.prompts = []

    def generate(self, system, prompt, max_tokens=600, temperature=0.0):
        from researchiq.generation import LLMResponse

        self.prompts.append((system, prompt))
        return LLMResponse("It has 1.2 million parameters [1].", 90, 8, "fake")


def test_llm_answerer_prompt_is_grounded_and_numbered():
    llm = Recorder()
    out = LLMAnswerer(llm).answer(
        "How big?", [block(1, "1.2 million parameters.", "Method", "LagMixer", 2)], [("hi?", "hello")]
    )
    system, prompt = llm.prompts[0]
    assert (
        "ONLY the numbered excerpts" in system
        and "[1] (LagMixer > Method, page 2)" in prompt
        and "Previous conversation" in prompt
    )
    assert (
        (out.input_tokens, out.output_tokens) == (90, 8)
        and LLMAnswerer(llm).answer("q", []).text == NO_ANSWER
        and "Excerpts" in build_prompt("q", [])
    )


# ----------------------------------------------------------------------------- LLM HTTP clients (mocked transport)
def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_anthropic_request_and_response_shape():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), headers=request.headers, body=json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "hello [1]"}],
                "usage": {"input_tokens": 11, "output_tokens": 3},
            },
        )

    out = AnthropicLLM("sk-test", "claude-sonnet-5-5", client=mock_client(handler)).generate(
        "sys", "prompt", 50
    )
    assert seen["url"].endswith("/v1/messages") and seen["headers"]["x-api-key"] == "sk-test"
    assert (
        seen["body"]["system"] == "sys"
        and seen["body"]["messages"][0]["content"] == "prompt"
        and seen["body"]["max_tokens"] == 50
    )
    assert (out.text, out.input_tokens, out.output_tokens) == ("hello [1]", 11, 3)


def test_openai_request_and_response_shape():
    def handler(request):
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer k" and body["messages"][0]["role"] == "system"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    out = OpenAILLM("k", "gpt-4o-mini", client=mock_client(handler)).generate("s", "p")
    assert (out.text, out.input_tokens, out.output_tokens) == ("ok", 5, 2)


def test_ollama_request_and_response_shape():
    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/api/chat" and body["stream"] is False and body["model"] == "llama3.1"
        return httpx.Response(
            200, json={"message": {"content": "local answer"}, "prompt_eval_count": 40, "eval_count": 7}
        )

    out = OllamaLLM("llama3.1", client=mock_client(handler)).generate("s", "p")
    assert (out.text, out.input_tokens, out.output_tokens) == ("local answer", 40, 7)


def test_llm_client_retries_transient_errors_then_raises(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        return (
            httpx.Response(503)
            if calls["n"] < 3
            else httpx.Response(200, json={"message": {"content": "recovered"}})
        )

    assert OllamaLLM(client=mock_client(flaky)).generate("s", "p").text == "recovered" and calls["n"] == 3
    with pytest.raises(httpx.HTTPStatusError):
        OllamaLLM(client=mock_client(lambda r: httpx.Response(400))).generate("s", "p")


def test_build_llm_selection(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("researchiq.generation.llm._ollama_reachable", lambda url: False)
    assert build_llm(Settings(llm_backend="extractive")) is None
    assert build_llm(Settings(llm_backend="auto")) is None
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert isinstance(build_llm(Settings(llm_backend="auto")), OpenAILLM)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    assert isinstance(build_llm(Settings(llm_backend="auto")), AnthropicLLM)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(RuntimeError):
        build_llm(Settings(llm_backend="anthropic"))
    assert isinstance(build_llm(Settings(llm_backend="ollama")), OllamaLLM)
    with pytest.raises(ValueError):
        build_llm(Settings(llm_backend="bogus"))
