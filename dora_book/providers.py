from __future__ import annotations

import html
import json
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from dora_book.cache import FileCache
from dora_book.http import HttpClient
from dora_book.models import BookRecord, ProviderEvidence

DATA_ITEM_PATTERN = re.compile(r'data-item="([^"]+)"')
DATA_DETAIL_PATTERN = re.compile(r'data-detail="([^"]*)"')
META_DESCRIPTION_PATTERN = re.compile(r'<meta name="description" content="([^"]*)"', re.I)
ATTRIBUTE_ROW_PATTERN = re.compile(
    r'<td class="main-parameter">([^<]+)</td>\s*<td class="parameter-espercial">([^<]*)</td>',
    re.S,
)
TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_space(value: str | None) -> str:
    if not value:
        return ""
    value = html.unescape(value)
    value = TAG_PATTERN.sub(" ", value)
    value = WHITESPACE_PATTERN.sub(" ", value)
    return value.strip()


def shorten(value: str, limit: int = 280) -> str:
    value = normalize_space(value)
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def first_non_empty(values: list[str | None]) -> str | None:
    for value in values:
        cleaned = normalize_space(value)
        if cleaned:
            return cleaned
    return None


def _flatten_other_attributes(payload: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for key in ("otherAttributes", "otherAttrs"):
        groups = payload.get(key) or []
        for group in groups:
            for item in group.get("otherAttributes", []):
                attr_key = normalize_space(item.get("attrKey"))
                attr_val = normalize_space(item.get("attrVal"))
                if attr_key and attr_val:
                    result[attr_key] = attr_val
    return result


def parse_xhsd_html(html_text: str, source_url: str) -> ProviderEvidence:
    evidence = ProviderEvidence(
        provider="xhsd",
        source_url=source_url,
        source_quality="structured",
    )

    item_match = DATA_ITEM_PATTERN.search(html_text)
    detail_match = DATA_DETAIL_PATTERN.search(html_text)
    meta_match = META_DESCRIPTION_PATTERN.search(html_text)

    if item_match:
        raw_item = html.unescape(item_match.group(1))
        item_payload = json.loads(raw_item)
        extra = item_payload.get("extra") or {}
        other_attributes = _flatten_other_attributes(item_payload)
        author = first_non_empty(
            [extra.get("author"), other_attributes.get("作者")]
        )
        if author:
            evidence.authors = [author]
        evidence.title = first_non_empty(
            [item_payload.get("standardName"), item_payload.get("name")]
        )
        evidence.publisher = first_non_empty(
            [extra.get("publisherName"), other_attributes.get("出版社")]
        )
        evidence.published_at = first_non_empty(
            [other_attributes.get("出版时间"), extra.get("publish_time")]
        )
        evidence.categories = [
            value
            for value in [
                normalize_space(extra.get("outer_category_name")),
                normalize_space(extra.get("keyword")),
            ]
            if value
        ]

    if detail_match:
        raw_detail = html.unescape(detail_match.group(1))
        detail_payload = json.loads(raw_detail) if raw_detail else []
        for section in detail_payload:
            title = normalize_space(section.get("title"))
            content = normalize_space(section.get("content"))
            if title and content:
                evidence.intro_sections[title] = content

    table_attributes: dict[str, str] = {}
    for key, value in ATTRIBUTE_ROW_PATTERN.findall(html_text):
        table_attributes[normalize_space(key)] = normalize_space(value)

    evidence.ctc_code = table_attributes.get("中图分类号")
    evidence.cip_code = table_attributes.get("CIP核字")
    evidence.summary = first_non_empty(
        [
            evidence.intro_sections.get("内容简介"),
            evidence.intro_sections.get("内容推荐"),
            evidence.intro_sections.get("编辑推荐"),
            evidence.intro_sections.get("作者简介"),
            meta_match.group(1) if meta_match else None,
        ]
    )
    evidence.raw_excerpt = shorten(
        evidence.summary
        or " ".join(
            [
                evidence.title or "",
                ",".join(evidence.categories),
                table_attributes.get("中图分类号", ""),
            ]
        )
    )
    return evidence


@dataclass(slots=True)
class BaseProvider:
    name: str
    cache_namespace: str
    cache: FileCache
    http: HttpClient

    def fetch(self, record: BookRecord, force_refresh: bool = False) -> ProviderEvidence | None:
        raise NotImplementedError


class GoogleBooksProvider(BaseProvider):
    def __init__(self, cache: FileCache, http: HttpClient, api_key: str | None = None) -> None:
        super().__init__("google_books", "google_books", cache, http)
        self.api_key = api_key

    def fetch(self, record: BookRecord, force_refresh: bool = False) -> ProviderEvidence | None:
        if not record.isbn:
            return None
        cache_key = record.isbn
        if not force_refresh:
            cached, cache_path = self.cache.read_json(self.cache_namespace, cache_key)
            if cached is not None:
                return self._parse(record, cached, str(cache_path))
        url = f"https://www.googleapis.com/books/v1/volumes?q=isbn:{quote(record.isbn)}"
        if self.api_key:
            url += f"&key={quote(self.api_key)}"
        payload = self.http.get_json(url)
        cache_path = self.cache.write_json(self.cache_namespace, cache_key, payload)
        return self._parse(record, payload, str(cache_path))

    def _parse(self, record: BookRecord, payload: dict[str, Any], cache_path: str) -> ProviderEvidence | None:
        items = payload.get("items") or []
        if not items:
            return None
        volume = items[0].get("volumeInfo") or {}
        summary = normalize_space(volume.get("description"))
        evidence = ProviderEvidence(
            provider=self.name,
            source_url=items[0].get("selfLink"),
            source_quality="structured",
            title=normalize_space(volume.get("title")) or record.title,
            authors=[normalize_space(value) for value in volume.get("authors", []) if normalize_space(value)],
            publisher=normalize_space(volume.get("publisher")),
            published_at=normalize_space(volume.get("publishedDate")),
            categories=[normalize_space(value) for value in volume.get("categories", []) if normalize_space(value)],
            subjects=[normalize_space(value) for value in volume.get("categories", []) if normalize_space(value)],
            summary=summary or None,
            raw_excerpt=shorten(summary) if summary else None,
            cache_path=cache_path,
        )
        return evidence


class OpenLibraryProvider(BaseProvider):
    def __init__(self, cache: FileCache, http: HttpClient) -> None:
        super().__init__("open_library", "open_library", cache, http)

    def fetch(self, record: BookRecord, force_refresh: bool = False) -> ProviderEvidence | None:
        if not record.isbn:
            return None
        cache_key = record.isbn
        if not force_refresh:
            cached, cache_path = self.cache.read_json(self.cache_namespace, cache_key)
            if cached is not None:
                return self._parse(record, cached, str(cache_path))
        url = (
            "https://openlibrary.org/api/books"
            f"?bibkeys=ISBN:{quote(record.isbn)}&jscmd=data&format=json"
        )
        payload = self.http.get_json(url)
        cache_path = self.cache.write_json(self.cache_namespace, cache_key, payload)
        return self._parse(record, payload, str(cache_path))

    def _parse(self, record: BookRecord, payload: dict[str, Any], cache_path: str) -> ProviderEvidence | None:
        book_payload = payload.get(f"ISBN:{record.isbn}")
        if not book_payload:
            return None
        subjects = [
            normalize_space(subject.get("name"))
            for subject in book_payload.get("subjects", [])
            if normalize_space(subject.get("name"))
        ]
        excerpt = book_payload.get("excerpt")
        summary = ""
        if isinstance(excerpt, dict):
            summary = normalize_space(excerpt.get("value"))
        elif isinstance(excerpt, str):
            summary = normalize_space(excerpt)
        evidence = ProviderEvidence(
            provider=self.name,
            source_url=book_payload.get("url"),
            source_quality="structured",
            title=normalize_space(book_payload.get("title")) or record.title,
            authors=[
                normalize_space(author.get("name"))
                for author in book_payload.get("authors", [])
                if normalize_space(author.get("name"))
            ],
            publisher=first_non_empty(
                [publisher.get("name") for publisher in book_payload.get("publishers", [])]
            ),
            published_at=normalize_space(book_payload.get("publish_date")),
            categories=subjects[:5],
            subjects=subjects,
            summary=summary or None,
            raw_excerpt=shorten(summary) if summary else None,
            cache_path=cache_path,
        )
        return evidence


class XhsdDetailProvider(BaseProvider):
    def __init__(self, cache: FileCache, http: HttpClient) -> None:
        super().__init__("xhsd", "xhsd", cache, http)

    def fetch(self, record: BookRecord, force_refresh: bool = False) -> ProviderEvidence | None:
        if not record.detail_url:
            return None
        cache_key = record.detail_url
        if not force_refresh:
            cached, cache_path = self.cache.read_text(self.cache_namespace, cache_key)
            if cached is not None:
                evidence = parse_xhsd_html(cached, record.detail_url)
                evidence.cache_path = str(cache_path)
                return evidence
        response = self.http.get_text(record.detail_url)
        cache_path = self.cache.write_text(self.cache_namespace, cache_key, response.body)
        evidence = parse_xhsd_html(response.body, record.detail_url)
        evidence.cache_path = str(cache_path)
        return evidence


class TavilySearchProvider(BaseProvider):
    def __init__(self, cache: FileCache, http: HttpClient, api_key: str) -> None:
        super().__init__("tavily", "tavily", cache, http)
        self.api_key = api_key

    def fetch(self, record: BookRecord, force_refresh: bool = False) -> ProviderEvidence | None:
        if not self.api_key:
            return None
        cache_key = f"{record.isbn}:{record.title}"
        if not force_refresh:
            cached, cache_path = self.cache.read_json(self.cache_namespace, cache_key)
            if cached is not None:
                return self._parse(record, cached, str(cache_path))
        payload = self.http.post_json(
            "https://api.tavily.com/search",
            {
                "api_key": self.api_key,
                "query": f"{record.title} {record.isbn} 图书 简介 适读人群",
                "max_results": 5,
                "search_depth": "advanced",
                "include_answer": True,
            },
        )
        cache_path = self.cache.write_json(self.cache_namespace, cache_key, payload)
        return self._parse(record, payload, str(cache_path))

    def _parse(self, record: BookRecord, payload: dict[str, Any], cache_path: str) -> ProviderEvidence | None:
        answer = normalize_space(payload.get("answer"))
        results = payload.get("results") or []
        snippets = [
            normalize_space(result.get("content"))
            for result in results
            if normalize_space(result.get("content"))
        ]
        summary = first_non_empty([answer, " ".join(snippets)])
        if not summary:
            return None
        first_url = results[0].get("url") if results else None
        evidence = ProviderEvidence(
            provider=self.name,
            source_url=first_url,
            source_quality="search",
            title=record.title,
            summary=summary,
            raw_excerpt=shorten(summary),
            cache_path=cache_path,
        )
        return evidence


def build_default_providers(cache: FileCache, http: HttpClient) -> list[BaseProvider]:
    providers: list[BaseProvider] = []
    google_api_key = os.getenv("GOOGLE_BOOKS_API_KEY")
    if google_api_key:
        providers.append(GoogleBooksProvider(cache, http, api_key=google_api_key))
    providers.extend(
        [
            OpenLibraryProvider(cache, http),
            XhsdDetailProvider(cache, http),
        ]
    )
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if tavily_api_key:
        providers.append(TavilySearchProvider(cache, http, api_key=tavily_api_key))
    return providers
