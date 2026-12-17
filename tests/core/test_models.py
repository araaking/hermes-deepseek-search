"""Tests for core.models (tolerant API parsing and defaults)."""

from __future__ import annotations

import pytest

from hermes_deepseek_search.core.models import FetchResult, SearchResponse, SearchResult


class TestSearchResultFromApi:
    def test_defaults_when_minimal(self):
        result = SearchResult.from_api({"url": "https://example.com"})
        assert result == SearchResult(
            title="",
            url="https://example.com",
            snippet="",
            summary="",
            content="",
            rerank_score=0.0,
            site_name=None,
            site_icon=None,
            date=None,
            authority=-1,
        )

    @pytest.mark.parametrize("score", [None, "", "nan", "inf", "-inf", "bad", 10**400, True, False])
    def test_invalid_or_non_finite_rerank_score_becomes_zero(self, score):
        assert SearchResult.from_api({"url": "https://x.example", "rerank_score": score}).rerank_score == 0.0

    @pytest.mark.parametrize("authority", [None, "", "bad", float("inf"), float("-inf"), True, False])
    def test_invalid_or_non_finite_authority_becomes_minus_one(self, authority):
        assert SearchResult.from_api({"url": "https://x.example", "authority": authority}).authority == -1

    def test_numeric_strings_parsed(self):
        result = SearchResult.from_api({"url": "https://x.example", "rerank_score": "2.5", "authority": "0"})
        assert result.rerank_score == 2.5
        assert result.authority == 0

    def test_optional_strings_empty_become_none(self):
        result = SearchResult.from_api({"url": "https://x.example", "site_name": "", "site_icon": None, "date": "2026"})
        assert result.site_name is None
        assert result.site_icon is None
        assert result.date == "2026"


def test_search_response_default_results_and_fetch_result():
    resp = SearchResponse(query="q", query_truncated=False)
    assert resp.results == []
    page = FetchResult(url="https://x.example", title="T", content="C")
    assert page.url == "https://x.example"
