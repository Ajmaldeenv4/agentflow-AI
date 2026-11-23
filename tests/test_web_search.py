from typing import Any

import pytest

from agentflow.tools import web_search as web_search_module


async def test_results_become_search_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_search(query: str, max_results: int) -> list[dict[str, str]]:
        captured.update(query=query, max_results=max_results)
        return [
            {"title": "LFP guide", "href": "https://example.test/lfp", "body": "LFP is cheap."},
            {"title": "No link", "body": "dropped"},
        ]

    monkeypatch.setattr(web_search_module, "_text_search", fake_search)

    hits = await web_search_module.web_search("lfp scooter", max_results=3)

    assert captured == {"query": "lfp scooter", "max_results": 3}
    assert len(hits) == 1
    assert hits[0].chunk_id == hits[0].source == "https://example.test/lfp"
    assert hits[0].text == "LFP guide: LFP is cheap."
    assert hits[0].page is None
