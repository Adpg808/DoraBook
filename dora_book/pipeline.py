from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import IO
from typing import Any

from dora_book.models import BookContext, BookRecord, Judgment, ProviderEvidence
from dora_book.providers import BaseProvider


class CatalogIngestAgent:
    REQUIRED_COLUMNS = ("书名", "ISBN", "详情页URL")

    def load(self, paths: list[str]) -> list[BookRecord]:
        records: list[BookRecord] = []
        for path_str in paths:
            path = Path(path_str)
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                self._validate_columns(reader.fieldnames or [], str(path))
                for row_number, row in enumerate(reader, start=2):
                    title = (row.get("书名") or "").strip()
                    isbn = (row.get("ISBN") or "").strip()
                    detail_url = (row.get("详情页URL") or "").strip()
                    if not title:
                        continue
                    records.append(
                        BookRecord(
                            source_file=path.name,
                            row_number=row_number,
                            title=title,
                            isbn=isbn,
                            detail_url=detail_url,
                        )
                    )
        return records

    def _validate_columns(self, fieldnames: list[str], path: str) -> None:
        missing = [name for name in self.REQUIRED_COLUMNS if name not in fieldnames]
        if missing:
            raise ValueError(f"{path} 缺少必要列: {', '.join(missing)}")


class MetadataRetrievalAgent:
    def __init__(self, providers: list[BaseProvider], force_refresh: bool = False) -> None:
        self.providers = providers
        self.force_refresh = force_refresh

    def retrieve(self, record: BookRecord) -> BookContext:
        context = BookContext(record=record)
        for provider in self.providers:
            if provider.name == "tavily":
                has_summary = bool(context.merged.get("summary"))
                has_subject_signal = bool(
                    context.merged.get("categories") or context.merged.get("ctc_code")
                )
                if has_summary and has_subject_signal:
                    continue
            try:
                evidence = provider.fetch(record, force_refresh=self.force_refresh)
            except Exception as exc:
                context.retrieval_errors.append(f"{provider.name}: {exc}")
                continue
            if not evidence:
                continue
            context.evidences.append(evidence)
            self._merge(context, evidence)
        if not context.merged:
            context.merged = {
                "title": record.title,
                "authors": [],
                "categories": [],
                "summary": "",
            }
        return context

    def _merge(self, context: BookContext, evidence: ProviderEvidence) -> None:
        merged = context.merged

        def setdefault(key: str, value: Any) -> None:
            if value in (None, "", [], {}):
                return
            if key not in merged or merged[key] in (None, "", [], {}):
                merged[key] = value

        if evidence.provider == "xhsd":
            preferred_title = evidence.title or context.record.title
            merged["title"] = preferred_title
            if evidence.authors:
                merged["authors"] = evidence.authors
            if evidence.publisher:
                merged["publisher"] = evidence.publisher
            if evidence.published_at:
                merged["published_at"] = evidence.published_at
            if evidence.categories:
                merged["categories"] = evidence.categories
            if evidence.ctc_code:
                merged["ctc_code"] = evidence.ctc_code
            if evidence.cip_code:
                merged["cip_code"] = evidence.cip_code
            if evidence.summary:
                merged["summary"] = evidence.summary
            if evidence.intro_sections:
                merged["intro_sections"] = evidence.intro_sections
            merged["primary_source"] = "xhsd"

        setdefault("title", evidence.title or context.record.title)
        if evidence.authors:
            merged.setdefault("authors", evidence.authors)
        if evidence.publisher:
            setdefault("publisher", evidence.publisher)
        if evidence.published_at:
            setdefault("published_at", evidence.published_at)
        if evidence.categories:
            setdefault("categories", evidence.categories)
        if evidence.subjects:
            setdefault("subjects", evidence.subjects)
        if evidence.ctc_code:
            setdefault("ctc_code", evidence.ctc_code)
        if evidence.cip_code:
            setdefault("cip_code", evidence.cip_code)
        if evidence.summary:
            setdefault("summary", evidence.summary)
        if evidence.intro_sections:
            merged.setdefault("intro_sections", evidence.intro_sections)
        merged["evidence_providers"] = [item.provider for item in context.evidences]


class ReviewAgent:
    def finalize(self, context: BookContext, judgment: Judgment) -> Judgment:
        if judgment.decision == "accept":
            has_summary = bool(context.merged.get("summary"))
            has_category = bool(context.merged.get("categories"))
            if not has_summary and not has_category:
                judgment.decision = "review"
                judgment.needs_review = True
                judgment.confidence = min(judgment.confidence, 0.55)
                judgment.reason_codes = list(dict.fromkeys([*judgment.reason_codes, "INSUFFICIENT_EVIDENCE"]))
                judgment.rationale = "结构化证据不足，保守转入待复核。"
        if context.retrieval_errors and judgment.decision != "reject":
            judgment.reason_codes = list(dict.fromkeys([*judgment.reason_codes, "RETRIEVAL_ERRORS"]))
        return judgment


class ProgressReporter:
    def __init__(
        self,
        total: int,
        label: str,
        *,
        enabled: bool = True,
        stream: IO[str] | None = None,
    ) -> None:
        self.total = max(0, total)
        self.label = label
        self.enabled = enabled and self.total > 0
        self.stream = stream or sys.stderr
        self.current = 0
        self.started_at = time.monotonic()
        self.last_render_at = 0.0
        self.last_line_step = -1
        self.is_tty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self.completed_rendered = False
        self.closed = False

    def advance(self, step: int = 1) -> None:
        if not self.enabled:
            return
        self.current = min(self.total, self.current + step)
        self._render_if_needed()

    def close(self) -> None:
        if not self.enabled or self.closed:
            return
        self.current = self.total
        if not self.completed_rendered:
            self._render(force=True)
        if self.is_tty:
            self.stream.write("\n")
            self.stream.flush()
        self.closed = True

    def _render_if_needed(self) -> None:
        now = time.monotonic()
        if self.current >= self.total:
            self._render(force=True)
            return
        if self.is_tty:
            if now - self.last_render_at >= 0.1:
                self._render()
            return
        step = int((self.current / self.total) * 20)
        if step != self.last_line_step:
            self._render()

    def _render(self, force: bool = False) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        elapsed = now - self.started_at
        percent = (self.current / self.total) if self.total else 1.0
        bar_width = 24
        filled = int(bar_width * percent)
        bar = "#" * filled + "-" * (bar_width - filled)
        message = (
            f"{self.label:<9} [{bar}] {self.current}/{self.total} "
            f"({percent * 100:5.1f}%) elapsed {elapsed:5.1f}s"
        )
        if self.is_tty:
            self.stream.write("\r" + message)
        else:
            self.stream.write(message + "\n")
            self.last_line_step = int(percent * 20)
        self.stream.flush()
        self.last_render_at = now
        if self.current >= self.total:
            self.completed_rendered = True


class PipelineRunner:
    def __init__(
        self,
        retrieval_agent: MetadataRetrievalAgent,
        judge_agent,
        review_agent: ReviewAgent,
        out_dir: str | Path,
        retrieval_concurrency: int = 6,
        judge_concurrency: int = 6,
        show_progress: bool = True,
    ) -> None:
        self.retrieval_agent = retrieval_agent
        self.judge_agent = judge_agent
        self.review_agent = review_agent
        self.out_dir = Path(out_dir)
        self.retrieval_concurrency = max(1, retrieval_concurrency)
        self.judge_concurrency = max(1, judge_concurrency)
        self.show_progress = show_progress

    def run(self, records: list[BookRecord]) -> dict[str, int]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        contexts: list[BookContext] = []
        retrieval_progress = ProgressReporter(
            total=len(records),
            label="Retrieve",
            enabled=self.show_progress,
        )
        with ThreadPoolExecutor(max_workers=self.retrieval_concurrency) as executor:
            futures = {executor.submit(self.retrieval_agent.retrieve, record): record for record in records}
            for future in as_completed(futures):
                contexts.append(future.result())
                retrieval_progress.advance()
        retrieval_progress.close()

        results: list[dict[str, Any]] = []
        judge_progress = ProgressReporter(
            total=len(contexts),
            label="Judge",
            enabled=self.show_progress,
        )
        with ThreadPoolExecutor(max_workers=self.judge_concurrency) as executor:
            futures = {executor.submit(self._judge_one, context): context for context in contexts}
            for future in as_completed(futures):
                results.append(future.result())
                judge_progress.advance()
        judge_progress.close()
        results.sort(key=lambda item: (item["source_file"], item["row_number"]))
        self._write_outputs(results)
        return {
            "total": len(results),
            "accepted": sum(1 for item in results if item["decision"] == "accept"),
            "rejected": sum(1 for item in results if item["decision"] == "reject"),
            "review": sum(1 for item in results if item["decision"] == "review"),
        }

    def _judge_one(self, context: BookContext) -> dict[str, Any]:
        judgment = self.judge_agent.judge(context)
        judgment = self.review_agent.finalize(context, judgment)
        return self._flatten_result(context, judgment)

    def _flatten_result(self, context: BookContext, judgment: Judgment) -> dict[str, Any]:
        merged = context.merged
        summary = merged.get("summary") or ""
        return {
            "source_file": context.record.source_file,
            "row_number": context.record.row_number,
            "record_id": context.record.record_id,
            "书名": context.record.title,
            "ISBN": context.record.isbn,
            "详情页URL": context.record.detail_url,
            "title_normalized": merged.get("title", context.record.title),
            "authors": " | ".join(merged.get("authors", [])),
            "publisher": merged.get("publisher", ""),
            "published_at": merged.get("published_at", ""),
            "categories": " | ".join(merged.get("categories", [])),
            "subjects": " | ".join(merged.get("subjects", [])),
            "ctc_code": merged.get("ctc_code", ""),
            "cip_code": merged.get("cip_code", ""),
            "summary": summary,
            "summary_excerpt": summary[:300],
            "providers": " | ".join(merged.get("evidence_providers", [])),
            "decision": judgment.decision,
            "confidence": f"{judgment.confidence:.2f}",
            "reason_codes": " | ".join(judgment.reason_codes),
            "matched_rules": " | ".join(judgment.matched_rules),
            "rationale": judgment.rationale,
            "evidence_excerpt": judgment.evidence_excerpt,
            "retrieval_errors": " | ".join(context.retrieval_errors),
            "evidence_json": json.dumps(
                [item.as_dict() for item in context.evidences],
                ensure_ascii=False,
            ),
        }

    def _write_outputs(self, results: list[dict[str, Any]]) -> None:
        if not results:
            return
        fieldnames = list(results[0].keys())
        audit_path = self.out_dir / "audit.csv"
        self._write_csv(audit_path, results, fieldnames)
        self._write_csv(
            self.out_dir / "accepted.csv",
            [row for row in results if row["decision"] == "accept"],
            fieldnames,
        )
        self._write_csv(
            self.out_dir / "rejected.csv",
            [row for row in results if row["decision"] == "reject"],
            fieldnames,
        )
        self._write_csv(
            self.out_dir / "review.csv",
            [row for row in results if row["decision"] == "review"],
            fieldnames,
        )
        jsonl_path = self.out_dir / "audit.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for row in results:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _write_csv(self, path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
