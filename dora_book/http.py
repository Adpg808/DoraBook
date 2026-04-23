from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from urllib.request import Request, urlopen
import os


SENSITIVE_QUERY_MARKERS = ("key", "token", "secret", "password", "auth")


def redact_url(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.query:
        return url
    query_items = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        lowered = key.lower()
        if any(marker in lowered for marker in SENSITIVE_QUERY_MARKERS):
            query_items.append((key, "REDACTED"))
        else:
            query_items.append((key, value))
    return urlunparse(parsed._replace(query=urlencode(query_items)))


@dataclass(slots=True)
class HttpResponse:
    status: int
    body: str
    headers: dict[str, str]


class HttpClient:
    def __init__(
        self,
        timeout: float = 15.0,
        user_agent: str = "dora-book/0.1 (+https://local)",
        per_host_delay: float = 0.4,
    ) -> None:
        self.timeout = float(os.getenv("DORA_HTTP_TIMEOUT", timeout))
        self.user_agent = user_agent
        self.per_host_delay = float(os.getenv("DORA_PER_HOST_DELAY", per_host_delay))
        self._lock = threading.Lock()
        self._last_request_at: dict[str, float] = {}

    def get_text(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        timeout_override: float | None = None,
    ) -> HttpResponse:
        return self._request("GET", url, headers=headers, timeout_override=timeout_override)

    def get_json(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        timeout_override: float | None = None,
    ) -> dict[str, Any]:
        response = self._request("GET", url, headers=headers, timeout_override=timeout_override)
        if not response.body:
            return {}
        return json.loads(response.body)

    def post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        timeout_override: float | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        merged_headers = {"Content-Type": "application/json"}
        if headers:
            merged_headers.update(headers)
        response = self._request(
            "POST",
            url,
            body=body,
            headers=merged_headers,
            timeout_override=timeout_override,
        )
        if not response.body:
            return {}
        return json.loads(response.body)

    def _request(
        self,
        method: str,
        url: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout_override: float | None = None,
    ) -> HttpResponse:
        self._respect_rate_limit(url)
        merged_headers = {"User-Agent": self.user_agent}
        if headers:
            merged_headers.update(headers)
        request = Request(url=url, data=body, method=method, headers=merged_headers)
        timeout = timeout_override if timeout_override is not None else self.timeout
        try:
            with urlopen(request, timeout=timeout) as response:
                content = response.read()
                encoding = response.headers.get_content_charset() or "utf-8"
                return HttpResponse(
                    status=response.status,
                    body=content.decode(encoding, errors="replace"),
                    headers={key: value for key, value in response.headers.items()},
                )
        except HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} for {redact_url(url)}: {body_text[:240]}") from exc
        except URLError as exc:
            raise RuntimeError(f"Network error for {redact_url(url)}: {exc}") from exc

    def _respect_rate_limit(self, url: str) -> None:
        host = urlparse(url).netloc
        if not host or self.per_host_delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            last = self._last_request_at.get(host)
            if last is not None:
                wait = self.per_host_delay - (now - last)
                if wait > 0:
                    time.sleep(wait)
            self._last_request_at[host] = time.monotonic()
