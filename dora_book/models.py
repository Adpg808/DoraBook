from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class BookRecord:
    source_file: str
    row_number: int
    title: str
    isbn: str
    detail_url: str

    @property
    def record_id(self) -> str:
        return f"{self.source_file}:{self.row_number}:{self.isbn or self.title}"


@dataclass(slots=True)
class ProviderEvidence:
    provider: str
    source_url: str | None = None
    source_quality: str = "unknown"
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    publisher: str | None = None
    published_at: str | None = None
    categories: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    ctc_code: str | None = None
    cip_code: str | None = None
    summary: str | None = None
    intro_sections: dict[str, str] = field(default_factory=dict)
    raw_excerpt: str | None = None
    cache_path: str | None = None
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BookContext:
    record: BookRecord
    evidences: list[ProviderEvidence] = field(default_factory=list)
    merged: dict[str, Any] = field(default_factory=dict)
    retrieval_errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Judgment:
    decision: str
    confidence: float
    reason_codes: list[str] = field(default_factory=list)
    rationale: str = ""
    evidence_excerpt: str = ""
    matched_rules: list[str] = field(default_factory=list)
    needs_review: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
