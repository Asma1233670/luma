"""Web search: the tool, its cache, its errors and the explicit-search intent."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest
from agents.tool_context import ToolContext

from backend.app.agent.context import LumaContext
from backend.app.agent.tools import web_tools
from backend.app.agent.tools.base import ToolError, collect_tools
from backend.app.config import settings

TOOLS = {tool.name: tool for tool in collect_tools(web_tools)}


def run(**arguments) -> dict:
    payload = json.dumps(arguments)
    ctx = ToolContext(context=LumaContext(db=None), tool_name="web_search",
                      tool_call_id="call_test", tool_arguments=payload)
    raw = asyncio.run(TOOLS["web_search"].on_invoke_tool(ctx, payload))
    return json.loads(raw)


def result(url="https://www.bbc.com/weather", title="Weather today",
           content="Sunny and warm.", date="Thu, 10 Dec 2026 08:00:00 GMT") -> dict:
    return {"title": title, "url": url, "content": content, "published_date": date}


def test_web_search_cleans_snippets_and_deduplicates(monkeypatch):
    web_tools._cache.clear()
    captured = {}

    def fake_post(payload):
        captured.update(payload)
        return {"results": [
            result(title="Weather <b>today</b>",
                   content="<chunk 1> Sunny [...] warm.</chunk>"),
            result(url="https://www.bbc.com/weather", title="Duplicate", content="same"),
            result(url="https://empty.test/a", title="No snippet", content=""),
        ], "usage": {"credits": 1}}

    monkeypatch.setattr(web_tools, "_post", fake_post)
    out = run(query="weather in Tunis today", topic="general", freshness="day", limit=3)

    assert out["query"] == "weather in Tunis today"
    assert len(out["results"]) == 1
    assert out["results"][0]["title"] == "Weather today"
    assert out["results"][0]["snippet"] == "Sunny warm."
    assert out["results"][0]["source"] == "bbc.com"
    assert out["results"][0]["date"] == "Thu, 10 Dec 2026 08:00:00 GMT"
    assert out["credits"] == 1
    assert captured["search_depth"] == "basic"
    assert captured["max_results"] == 3
    assert captured["time_range"] == "day"
    assert captured["include_answer"] is False
    assert captured["include_published_date"] is True


def test_news_search_passes_topic_and_freshness(monkeypatch):
    web_tools._cache.clear()
    captured = {}

    def fake_post(payload):
        captured.update(payload)
        return {"results": [result()], "usage": {"credits": 1}}

    monkeypatch.setattr(web_tools, "_post", fake_post)
    out = run(query="latest news", topic="news", freshness="day", limit=2)

    assert out["results"][0]["source"] == "bbc.com"
    assert captured["topic"] == "news"
    assert captured["time_range"] == "day"
    assert captured["max_results"] == 2


def test_repeated_query_is_served_from_the_cache(monkeypatch):
    web_tools._cache.clear()
    calls = []

    def fake_post(payload):
        calls.append(payload)
        return {"results": [result()], "usage": {"credits": 1}}

    monkeypatch.setattr(web_tools, "_post", fake_post)
    first = run(query="weather in Tunis today")
    second = run(query="weather in Tunis today")
    third = run(query="weather in Tunis today", freshness="week")

    assert first == second
    assert len(calls) == 2  # the same query twice, then a different freshness
    assert third == first  # same results, but a fresh request


def test_empty_country_omits_the_boost(monkeypatch):
    web_tools._cache.clear()
    captured = {}

    def fake_post(payload):
        captured.update(payload)
        return {"results": [result()], "usage": {"credits": 1}}

    monkeypatch.setattr(web_tools, "_post", fake_post)
    monkeypatch.setattr(web_tools, "settings", replace(
        settings, web_search_country="", timezone="UTC"))
    run(query="weather in Tunis today")

    assert "country" not in captured


def test_country_is_derived_from_the_detected_timezone(monkeypatch):
    web_tools._cache.clear()
    captured = {}

    def fake_post(payload):
        captured.update(payload)
        return {"results": [result()], "usage": {"credits": 1}}

    monkeypatch.setattr(web_tools, "_post", fake_post)
    monkeypatch.setattr(web_tools, "settings", replace(
        settings, web_search_country="", timezone="Europe/Paris"))
    run(query="weather in Paris today")

    assert captured["country"] == "france"


def test_http_errors_are_mapped_without_echoing_details():
    assert "quota" in web_tools._error_message(432)
    assert "busy" in web_tools._error_message(434)


def test_quota_error_is_honest_and_never_leaks_the_key(monkeypatch):
    web_tools._cache.clear()

    def fake_post(payload):
        raise ToolError("The web search quota or rate limit was reached.")

    monkeypatch.setattr(web_tools, "_post", fake_post)
    out = run(query="weather in Tunis today")

    assert "quota" in out["error"]
    assert settings.tavily_api_key not in json.dumps(out)


def test_timeout_error_is_returned_to_the_model(monkeypatch):
    web_tools._cache.clear()

    def fake_post(payload):
        raise ToolError("The web search timed out.")

    monkeypatch.setattr(web_tools, "_post", fake_post)
    out = run(query="weather in Tunis today")

    assert "timed out" in out["error"]


def test_missing_key_is_an_honest_error(monkeypatch):
    monkeypatch.setattr(web_tools, "settings", replace(settings, tavily_api_key=""))
    out = run(query="weather in Tunis today")

    assert out["error"] == "Web search is not configured."


def test_empty_query_and_empty_results_are_explicit(monkeypatch):
    web_tools._cache.clear()
    monkeypatch.setattr(web_tools, "_post", lambda payload: {"results": [], "usage": {"credits": 1}})

    assert run(query="   ")["error"] == "The search query is empty."
    out = run(query="weather in Tunis today")
    assert out["results"] == []
    assert "No useful results" in out["notice"]


def test_agent_gets_web_search_only_when_a_key_is_configured(monkeypatch):
    from backend.app.agent import luma

    agent = luma.build_agent()
    assert any(getattr(tool, "name", "") == "web_search" for tool in agent.tools)

    monkeypatch.setattr(luma, "settings", replace(luma.settings, web_search_enabled=False))
    without_key = luma.build_agent()
    assert not any(getattr(tool, "name", "") == "web_search" for tool in without_key.tools)


def test_instructions_match_the_search_configuration(monkeypatch):
    from backend.app.agent import luma

    enabled = luma.instructions(None, None)
    assert "WEB SEARCH" in enabled
    assert "web_search" in enabled

    monkeypatch.setattr(luma, "settings", replace(luma.settings, web_search_enabled=False))
    disabled = luma.instructions(None, None)
    assert "cannot check online right now" in disabled
    assert "yet" not in disabled
    assert "WEB SEARCH" not in disabled


def test_instructions_say_when_a_camera_frame_is_available():
    from types import SimpleNamespace

    from backend.app.agent import luma

    ctx = SimpleNamespace(context=SimpleNamespace(frame=object()))
    text = luma.instructions(ctx, None)
    assert "background view of the camera" in text
    assert "do not describe it unless" in text
    assert "do not say you cannot see" in text


def test_instructions_say_when_no_camera_frame_is_available():
    from backend.app.agent import luma

    text = luma.instructions(None, None)
    assert "No camera frame" in text
    assert "Never invent a scene" in text


def test_prompt_examples_are_not_treated_as_facts():
    from backend.app.agent import luma

    text = luma.INSTRUCTIONS + luma.VOICE_INSTRUCTIONS
    assert "INSTRUCTION EXAMPLES" in text
    assert "not facts" in text
    assert "kitchen table" not in text
    assert "There is a cup" not in text
    assert "TOOL EXAMPLES" not in text


def test_prompt_never_asks_a_visually_impaired_user_to_read():
    from backend.app.agent import luma

    text = luma.INSTRUCTIONS
    assert "Never ask a visually impaired user to read" in text
    assert "can you read it for me" in text
