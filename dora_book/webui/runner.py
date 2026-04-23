from __future__ import annotations

import csv
import json
import os
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from dora_book.cache import FileCache
from dora_book.http import HttpClient
from dora_book.judge import LibraryFitJudgeAgent, build_llm_client
from dora_book.models import BookContext, BookRecord, Judgment
from dora_book.pipeline import (
    CatalogIngestAgent,
    MetadataRetrievalAgent,
    ReviewAgent,
)
from dora_book.providers import build_default_providers


@dataclass
class TaskStatus:
    state: str = "idle"  # idle, uploading, running, completed, error
    operation: str = "idle"  # idle, run, rejudge, recheck
    scope: str = "all"  # all, accept, reject, review
    phase: str = "idle"  # idle, retrieval, judging, completed, error
    total: int = 0
    progress_total: int = 0
    retrieved: int = 0
    processed: int = 0
    accepted: int = 0
    rejected: int = 0
    review: int = 0
    current_title: str = ""
    error: str | None = None
    started_at: float | None = None


@dataclass
class HistoryRecord:
    id: str
    timestamp: str
    filename: str
    total: int
    accepted: int
    rejected: int
    review: int
    settings: dict[str, Any]
    results: list[dict[str, Any]] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "filename": self.filename,
            "total": self.total,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "review": self.review,
            "settings": self.settings,
        }


@dataclass
class BookResult:
    record_id: str
    source_file: str
    row_number: int
    title: str
    isbn: str
    detail_url: str
    decision: str
    confidence: float
    reason_codes: list[str]
    rationale: str
    evidence_excerpt: str
    authors: str = ""
    publisher: str = ""
    published_at: str = ""
    categories: str = ""
    summary: str = ""
    providers: str = ""
    retrieval_errors: str = ""
    manually_reviewed: bool = False
    manual_decision: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "source_file": self.source_file,
            "row_number": self.row_number,
            "title": self.title,
            "isbn": self.isbn,
            "detail_url": self.detail_url,
            "decision": self.decision,
            "confidence": self.confidence,
            "reason_codes": self.reason_codes,
            "rationale": self.rationale,
            "evidence_excerpt": self.evidence_excerpt,
            "authors": self.authors,
            "publisher": self.publisher,
            "published_at": self.published_at,
            "categories": self.categories,
            "summary": self.summary,
            "providers": self.providers,
            "retrieval_errors": self.retrieval_errors,
            "manually_reviewed": self.manually_reviewed,
            "manual_decision": self.manual_decision,
            "links": self._build_links(),
        }

    def _build_links(self) -> dict[str, str]:
        links = {}
        if self.detail_url:
            links["xhsd"] = self.detail_url
        if self.isbn:
            links["google"] = f"https://www.google.com/search?q={self.isbn}+book"
            links["openlibrary"] = f"https://openlibrary.org/isbn/{self.isbn}"
            links["douban"] = f"https://book.douban.com/subject_search?search_text={self.isbn}"
        return links


class HistoryManager:
    def __init__(self, storage_dir: str | None = None) -> None:
        if storage_dir is None:
            storage_dir = str(Path.home() / ".dora-book-web")
        self.storage_dir = Path(storage_dir)
        self.history_file = self.storage_dir / "history.json"
        self._lock = threading.Lock()
        self._ensure_storage_dir()

    def _ensure_storage_dir(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _load_all(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.history_file.exists():
                return []
            try:
                with self.history_file.open("r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return []

    def _save_all(self, records: list[dict[str, Any]]) -> None:
        with self._lock:
            self._ensure_storage_dir()
            with self.history_file.open("w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)

    def list_history(self, limit: int = 50) -> list[HistoryRecord]:
        records = self._load_all()
        # Sort by timestamp descending (newest first)
        records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
        records = records[:limit]
        return [
            HistoryRecord(
                id=r.get("id", ""),
                timestamp=r.get("timestamp", ""),
                filename=r.get("filename", ""),
                total=r.get("total", 0),
                accepted=r.get("accepted", 0),
                rejected=r.get("rejected", 0),
                review=r.get("review", 0),
                settings=r.get("settings", {}),
                results=r.get("results"),
            )
            for r in records
        ]

    def get_history(self, record_id: str) -> HistoryRecord | None:
        records = self._load_all()
        for r in records:
            if r.get("id") == record_id:
                return HistoryRecord(
                    id=r.get("id", ""),
                    timestamp=r.get("timestamp", ""),
                    filename=r.get("filename", ""),
                    total=r.get("total", 0),
                    accepted=r.get("accepted", 0),
                    rejected=r.get("rejected", 0),
                    review=r.get("review", 0),
                    settings=r.get("settings", {}),
                    results=r.get("results"),
                )
        return None

    def save_history(
        self,
        filename: str,
        total: int,
        accepted: int,
        rejected: int,
        review: int,
        settings: dict[str, Any],
        results: list[dict[str, Any]] | None = None,
    ) -> HistoryRecord:
        record = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now().isoformat(),
            "filename": filename,
            "total": total,
            "accepted": accepted,
            "rejected": rejected,
            "review": review,
            "settings": settings,
            "results": results,
        }
        records = self._load_all()
        records.append(record)
        self._save_all(records)
        return HistoryRecord(
            id=record["id"],
            timestamp=record["timestamp"],
            filename=record["filename"],
            total=record["total"],
            accepted=record["accepted"],
            rejected=record["rejected"],
            review=record["review"],
            settings=record["settings"],
            results=record["results"],
        )

    def delete_history(self, record_id: str) -> bool:
        records = self._load_all()
        new_records = [r for r in records if r.get("id") != record_id]
        if len(new_records) == len(records):
            return False
        self._save_all(new_records)
        return True

    def update_history(
        self,
        record_id: str | None,
        filename: str,
        total: int,
        accepted: int,
        rejected: int,
        review: int,
        settings: dict[str, Any],
        results: list[dict[str, Any]] | None = None,
    ) -> HistoryRecord:
        records = self._load_all()

        target_id = record_id
        if target_id is None:
            # 查找最近的同文件名记录
            for r in sorted(records, key=lambda x: x.get("timestamp", ""), reverse=True):
                if r.get("filename") == filename:
                    target_id = r.get("id")
                    break

        if target_id:
            # 更新现有记录
            for i, r in enumerate(records):
                if r.get("id") == target_id:
                    records[i] = {
                        "id": target_id,
                        "timestamp": datetime.now().isoformat(),
                        "filename": filename,
                        "total": total,
                        "accepted": accepted,
                        "rejected": rejected,
                        "review": review,
                        "settings": settings,
                        "results": results,
                    }
                    self._save_all(records)
                    return HistoryRecord(
                        id=target_id,
                        timestamp=records[i]["timestamp"],
                        filename=filename,
                        total=total,
                        accepted=accepted,
                        rejected=rejected,
                        review=review,
                        settings=settings,
                        results=results,
                    )

        # 未找到记录，创建新记录
        return self.save_history(
            filename=filename,
            total=total,
            accepted=accepted,
            rejected=rejected,
            review=review,
            settings=settings,
            results=results,
        )


class WebPipelineRunner:
    def __init__(self, history_manager: HistoryManager | None = None) -> None:
        self.status = TaskStatus()
        self.results: list[BookResult] = []
        self._results_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._progress_callbacks: list[Callable[[TaskStatus, BookResult | None], None]] = []
        self._worker_thread: threading.Thread | None = None
        self._records: list[BookRecord] = []
        self._temp_dir: tempfile.TemporaryDirectory | None = None
        self._current_filename: str = ""
        self._current_settings: dict[str, Any] = {}
        self.history_manager = history_manager or HistoryManager()

    def add_progress_callback(
        self, callback: Callable[[TaskStatus, BookResult | None], None]
    ) -> None:
        if callback not in self._progress_callbacks:
            self._progress_callbacks.append(callback)

    def remove_progress_callback(
        self, callback: Callable[[TaskStatus, BookResult | None], None]
    ) -> None:
        if callback in self._progress_callbacks:
            self._progress_callbacks.remove(callback)

    def _notify_callbacks(self, result: BookResult | None = None) -> None:
        for callback in self._progress_callbacks:
            try:
                callback(self.status, result)
            except Exception:
                pass

    def _build_runtime(
        self,
        decision_style: str,
        offline: bool,
        force_refresh: bool,
        cache_dir: str,
        judge_mode: str,
    ) -> tuple[MetadataRetrievalAgent, LibraryFitJudgeAgent, ReviewAgent]:
        http = HttpClient()
        llm_client = None if offline else build_llm_client(http)
        providers = (
            []
            if offline
            else build_default_providers(FileCache(cache_dir), http)
        )
        retrieval = MetadataRetrievalAgent(
            providers=providers, force_refresh=force_refresh
        )
        judge = LibraryFitJudgeAgent(
            decision_style=decision_style,
            judge_mode=judge_mode,
            llm_client=llm_client,
        )
        review = ReviewAgent()
        return retrieval, judge, review

    def _current_runtime_settings(self) -> dict[str, Any]:
        return {
            "decision_style": self._current_settings.get("decision_style", "balanced"),
            "concurrency": int(self._current_settings.get("concurrency", 6)),
            "retrieval_concurrency": int(self._current_settings.get("retrieval_concurrency", 0)),
            "judge_concurrency": int(self._current_settings.get("judge_concurrency", 0)),
            "offline": bool(self._current_settings.get("offline", False)),
            "force_refresh": bool(self._current_settings.get("force_refresh", False)),
            "cache_dir": self._current_settings.get("cache_dir", ".cache/dora_book"),
            "judge_mode": self._current_settings.get("judge_mode", "hybrid"),
        }

    def _validate_llm_for_settings(self, settings: dict[str, Any]) -> dict[str, Any] | None:
        if settings["judge_mode"] != "llm_only":
            return None
        _retrieval, judge, _review = self._build_runtime(
            decision_style=settings["decision_style"],
            offline=settings["offline"],
            force_refresh=settings["force_refresh"],
            cache_dir=settings["cache_dir"],
            judge_mode=settings["judge_mode"],
        )
        if judge.llm_client:
            return None
        return {
            "success": False,
            "error": "judge_mode=llm_only 需要先配置 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL，并关闭离线模式。",
        }

    def _effective_decision(self, result: BookResult) -> str:
        if result.manually_reviewed and result.manual_decision:
            return result.manual_decision
        return result.decision

    def _save_current_state(self) -> None:
        """保存当前内存状态到历史记录，覆盖最近的同文件名记录"""
        if not self._current_filename:
            return
        with self._results_lock:
            results_dict = [r.as_dict() for r in self.results]
        with self._status_lock:
            self.history_manager.update_history(
                record_id=None,
                filename=self._current_filename,
                total=self.status.total,
                accepted=self.status.accepted,
                rejected=self.status.rejected,
                review=self.status.review,
                settings=self._current_settings,
                results=results_dict,
            )

    def _save_history_snapshot(self) -> None:
        if not self._current_filename:
            return
        with self._results_lock:
            results_dict = [r.as_dict() for r in self.results]
        with self._status_lock:
            self.history_manager.save_history(
                filename=self._current_filename,
                total=self.status.total,
                accepted=self.status.accepted,
                rejected=self.status.rejected,
                review=self.status.review,
                settings=self._current_settings,
                results=results_dict,
            )

    def _recalculate_status_counts(self) -> None:
        with self._results_lock:
            accepted = 0
            rejected = 0
            review = 0
            total = len(self.results)
            for result in self.results:
                effective = self._effective_decision(result)
                if effective == "accept":
                    accepted += 1
                elif effective == "reject":
                    rejected += 1
                elif not result.manually_reviewed and result.decision == "review":
                    review += 1

        with self._status_lock:
            self.status.total = total
            self.status.progress_total = total
            self.status.accepted = accepted
            self.status.rejected = rejected
            self.status.review = review
            if self.status.state != "running":
                self.status.retrieved = total
                self.status.processed = total

    def load_csv(self, file_path: str, filename: str) -> dict[str, Any]:
        try:
            ingest = CatalogIngestAgent()
            self._records = ingest.load([file_path])
            self._current_filename = filename

            with self._status_lock:
                self.status.state = "idle"
                self.status.operation = "idle"
                self.status.scope = "all"
                self.status.phase = "idle"
                self.status.total = len(self._records)
                self.status.progress_total = len(self._records)
                self.status.retrieved = 0
                self.status.processed = 0
                self.status.accepted = 0
                self.status.rejected = 0
                self.status.review = 0
                self.status.current_title = ""
                self.status.error = None

            with self._results_lock:
                self.results = []

            return {
                "success": True,
                "total": len(self._records),
                "sample": [
                    {"title": r.title, "isbn": r.isbn} for r in self._records[:5]
                ],
            }
        except Exception as e:
            with self._status_lock:
                self.status.state = "error"
                self.status.phase = "error"
                self.status.error = str(e)
            return {"success": False, "error": str(e)}

    def start(
        self,
        decision_style: str = "balanced",
        concurrency: int = 6,
        retrieval_concurrency: int = 0,
        judge_concurrency: int = 0,
        offline: bool = False,
        force_refresh: bool = False,
        cache_dir: str = ".cache/dora_book",
        judge_mode: str = "hybrid",
    ) -> dict[str, Any]:
        if self.status.state == "running":
            return {"success": False, "error": "Task is already running"}

        if not self._records:
            return {"success": False, "error": "No records loaded"}

        if judge_mode == "llm_only":
            _retrieval, judge, _review = self._build_runtime(
                decision_style=decision_style,
                offline=offline,
                force_refresh=force_refresh,
                cache_dir=cache_dir,
                judge_mode=judge_mode,
            )
            if not judge.llm_client:
                return {
                    "success": False,
                    "error": "judge_mode=llm_only 需要先配置 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL，并关闭离线模式。",
                }

        self._temp_dir = tempfile.TemporaryDirectory()
        out_dir = Path(self._temp_dir.name) / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        # If not specified, default to concurrency
        retrieval_concurrency = retrieval_concurrency or concurrency
        judge_concurrency = judge_concurrency or concurrency

        self._current_settings = {
            "decision_style": decision_style,
            "concurrency": concurrency,
            "retrieval_concurrency": retrieval_concurrency,
            "judge_concurrency": judge_concurrency,
            "offline": offline,
            "force_refresh": force_refresh,
            "cache_dir": cache_dir,
            "judge_mode": judge_mode,
        }

        with self._status_lock:
            self.status.state = "running"
            self.status.operation = "run"
            self.status.scope = "all"
            self.status.phase = "retrieval"
            self.status.total = len(self._records)
            self.status.progress_total = len(self._records)
            self.status.retrieved = 0
            self.status.processed = 0
            self.status.accepted = 0
            self.status.rejected = 0
            self.status.review = 0
            self.status.current_title = ""
            self.status.error = None

        with self._results_lock:
            self.results = []

        self._worker_thread = threading.Thread(
            target=self._run_worker,
            args=(
                self._records.copy(),
                out_dir,
                decision_style,
                retrieval_concurrency,
                judge_concurrency,
                offline,
                force_refresh,
                cache_dir,
                judge_mode,
            ),
            daemon=True,
        )
        self._worker_thread.start()

        return {"success": True}

    def _run_worker(
        self,
        records: list[BookRecord],
        out_dir: Path,
        decision_style: str,
        retrieval_concurrency: int,
        judge_concurrency: int,
        offline: bool,
        force_refresh: bool,
        cache_dir: str,
        judge_mode: str,
    ) -> None:
        try:
            retrieval, judge, review = self._build_runtime(
                decision_style=decision_style,
                offline=offline,
                force_refresh=force_refresh,
                cache_dir=cache_dir,
                judge_mode=judge_mode,
            )

            # Phase 1: Retrieval
            contexts: list[BookContext] = []
            with ThreadPoolExecutor(max_workers=retrieval_concurrency) as executor:
                futures = {executor.submit(retrieval.retrieve, record): record for record in records}
                for future in as_completed(futures):
                    context = future.result()
                    contexts.append(context)
                    with self._status_lock:
                        self.status.phase = "retrieval"
                        self.status.retrieved += 1
                        self.status.current_title = context.record.title
                    self._notify_callbacks(None)

            # Phase 2: Judge and Review
            with self._status_lock:
                self.status.phase = "judging"
                self.status.current_title = ""
            self._notify_callbacks(None)

            with ThreadPoolExecutor(max_workers=judge_concurrency) as executor:
                futures = {executor.submit(self._judge_one, context, judge, review): context for context in contexts}
                for future in as_completed(futures):
                    result = future.result()
                    with self._results_lock:
                        self.results.append(result)
                    with self._status_lock:
                        self.status.processed += 1
                        self.status.phase = "judging"
                        self.status.current_title = result.title
                        if result.decision == "accept":
                            self.status.accepted += 1
                        elif result.decision == "reject":
                            self.status.rejected += 1
                        else:
                            self.status.review += 1
                    self._notify_callbacks(result)

            with self._status_lock:
                self.status.state = "completed"
                self.status.operation = "run"
                self.status.scope = "all"
                self.status.phase = "completed"
                self.status.retrieved = self.status.total
                self.status.progress_total = self.status.total
                self.status.processed = self.status.total
                self.status.current_title = ""

            self._save_history_snapshot()

            self._notify_callbacks(None)

        except Exception as e:
            with self._status_lock:
                self.status.state = "error"
                self.status.phase = "error"
                self.status.error = str(e)
            self._notify_callbacks(None)

    def _judge_one(
        self,
        context: BookContext,
        judge: LibraryFitJudgeAgent,
        review: ReviewAgent,
    ) -> BookResult:
        judgment = judge.judge(context)
        judgment = review.finalize(context, judgment)
        return self._build_result(context, judgment)

    def _build_result(self, context: BookContext, judgment: Judgment) -> BookResult:
        merged = context.merged
        return BookResult(
            record_id=context.record.record_id,
            source_file=context.record.source_file,
            row_number=context.record.row_number,
            title=context.record.title,
            isbn=context.record.isbn,
            detail_url=context.record.detail_url,
            decision=judgment.decision,
            confidence=judgment.confidence,
            reason_codes=judgment.reason_codes,
            rationale=judgment.rationale,
            evidence_excerpt=judgment.evidence_excerpt,
            authors=" | ".join(merged.get("authors", [])),
            publisher=merged.get("publisher", ""),
            published_at=merged.get("published_at", ""),
            categories=" | ".join(merged.get("categories", [])),
            summary=merged.get("summary", ""),
            providers=" | ".join(merged.get("evidence_providers", [])),
            retrieval_errors=" | ".join(context.retrieval_errors),
        )

    def get_status(self) -> dict[str, Any]:
        with self._status_lock:
            return {
                "state": self.status.state,
                "operation": self.status.operation,
                "scope": self.status.scope,
                "phase": self.status.phase,
                "total": self.status.total,
                "progress_total": self.status.progress_total,
                "retrieved": self.status.retrieved,
                "processed": self.status.processed,
                "accepted": self.status.accepted,
                "rejected": self.status.rejected,
                "review": self.status.review,
                "current_title": self.status.current_title,
                "error": self.status.error,
            }

    def get_results(self, decision: str | None = None) -> list[dict[str, Any]]:
        with self._results_lock:
            results = self.results.copy()

        if decision:
            results = [r for r in results if r.decision == decision]

        return [r.as_dict() for r in results]

    def update_review(self, record_id: str, manual_decision: str) -> dict[str, Any]:
        if self.status.state == "running":
            return {"success": False, "error": "Task is running; please wait until it completes"}

        result_dict = None
        with self._results_lock:
            for result in self.results:
                if result.record_id == record_id:
                    result.manually_reviewed = True
                    result.manual_decision = manual_decision

                    with self._status_lock:
                        if result.decision == "review":
                            self.status.review -= 1
                        if manual_decision == "accept":
                            self.status.accepted += 1
                        elif manual_decision == "reject":
                            self.status.rejected += 1

                    result_dict = result.as_dict()
                    break

        if result_dict is None:
            return {"success": False, "error": "Record not found"}

        # 保存更新后的状态
        self._save_current_state()

        return {"success": True, "result": result_dict}

    def _result_matches_scope(self, result: BookResult, scope: str) -> bool:
        if scope == "all":
            return True
        if scope == "review":
            return result.decision == "review" and not result.manually_reviewed
        return self._effective_decision(result) == scope

    def _split_joined_values(self, value: str) -> list[str]:
        return [part.strip() for part in (value or "").split("|") if part.strip()]

    def _context_from_result(self, result: BookResult) -> BookContext:
        context = BookContext(
            record=BookRecord(
                source_file=result.source_file,
                row_number=result.row_number,
                title=result.title,
                isbn=result.isbn,
                detail_url=result.detail_url,
            )
        )
        context.merged = {
            "title": result.title,
            "authors": self._split_joined_values(result.authors),
            "publisher": result.publisher,
            "published_at": result.published_at,
            "categories": self._split_joined_values(result.categories),
            "summary": result.summary,
            "evidence_providers": self._split_joined_values(result.providers),
        }
        context.retrieval_errors = self._split_joined_values(result.retrieval_errors)
        return context

    def _judge_existing_result(
        self,
        result: BookResult,
        judge: LibraryFitJudgeAgent,
        review: ReviewAgent,
    ) -> BookResult:
        context = self._context_from_result(result)
        judgment = judge.judge(context)
        judgment = review.finalize(context, judgment)
        return self._build_result(context, judgment)

    def rejudge_batch(self, scope: str) -> dict[str, Any]:
        if self.status.state == "running":
            return {"success": False, "error": "Task is already running"}

        if scope not in {"all", "accept", "reject", "review"}:
            return {"success": False, "error": "Invalid scope"}

        with self._results_lock:
            if not self.results:
                return {"success": False, "error": "No results loaded"}
            total_results = len(self.results)
            selected = [result for result in self.results if self._result_matches_scope(result, scope)]

        if not selected:
            return {"success": False, "error": "No matching results to rejudge"}

        settings = self._current_runtime_settings()
        judge_concurrency = settings["judge_concurrency"] or settings["concurrency"]
        invalid = self._validate_llm_for_settings(settings)
        if invalid:
            return invalid

        with self._status_lock:
            self.status.state = "running"
            self.status.operation = "rejudge"
            self.status.scope = scope
            self.status.phase = "judging"
            self.status.total = total_results
            self.status.progress_total = len(selected)
            self.status.retrieved = len(selected)
            self.status.processed = 0
            self.status.current_title = ""
            self.status.error = None

        self._worker_thread = threading.Thread(
            target=self._run_rejudge_worker,
            args=(
                selected,
                settings["decision_style"],
                judge_concurrency,
                settings["offline"],
                settings["force_refresh"],
                settings["cache_dir"],
                settings["judge_mode"],
                scope,
            ),
            daemon=True,
        )
        self._worker_thread.start()
        return {"success": True, "scope": scope, "count": len(selected)}

    def recheck_batch(self, scope: str) -> dict[str, Any]:
        if self.status.state == "running":
            return {"success": False, "error": "Task is already running"}

        if scope not in {"all", "accept", "reject", "review"}:
            return {"success": False, "error": "Invalid scope"}

        with self._results_lock:
            if not self.results:
                return {"success": False, "error": "No results loaded"}
            total_results = len(self.results)
            selected = [result for result in self.results if self._result_matches_scope(result, scope)]

        if not selected:
            return {"success": False, "error": "No matching results to recheck"}

        settings = self._current_runtime_settings()
        retrieval_concurrency = settings["retrieval_concurrency"] or settings["concurrency"]
        judge_concurrency = settings["judge_concurrency"] or settings["concurrency"]
        invalid = self._validate_llm_for_settings(settings)
        if invalid:
            return invalid

        with self._status_lock:
            self.status.state = "running"
            self.status.operation = "recheck"
            self.status.scope = scope
            self.status.phase = "retrieval"
            self.status.total = total_results
            self.status.progress_total = len(selected)
            self.status.retrieved = 0
            self.status.processed = 0
            self.status.current_title = ""
            self.status.error = None

        selected_records = [
            BookRecord(
                source_file=result.source_file,
                row_number=result.row_number,
                title=result.title,
                isbn=result.isbn,
                detail_url=result.detail_url,
            )
            for result in selected
        ]

        self._worker_thread = threading.Thread(
            target=self._run_recheck_worker,
            args=(
                selected_records,
                settings["decision_style"],
                retrieval_concurrency,
                judge_concurrency,
                settings["offline"],
                settings["force_refresh"],
                settings["cache_dir"],
                settings["judge_mode"],
                scope,
            ),
            daemon=True,
        )
        self._worker_thread.start()
        return {"success": True, "scope": scope, "count": len(selected_records)}

    def rejudge(self, record_id: str) -> dict[str, Any]:
        if self.status.state == "running":
            return {"success": False, "error": "Task is running; please wait until it completes"}

        with self._results_lock:
            target_index = -1
            target_result: BookResult | None = None
            for index, result in enumerate(self.results):
                if result.record_id == record_id:
                    target_index = index
                    target_result = result
                    break

        if target_result is None:
            return {"success": False, "error": "Record not found"}

        settings = {
            "decision_style": self._current_settings.get("decision_style", "balanced"),
            "offline": bool(self._current_settings.get("offline", False)),
            "force_refresh": bool(self._current_settings.get("force_refresh", False)),
            "cache_dir": self._current_settings.get("cache_dir", ".cache/dora_book"),
            "judge_mode": self._current_settings.get("judge_mode", "hybrid"),
        }

        try:
            retrieval, judge, review = self._build_runtime(
                decision_style=settings["decision_style"],
                offline=settings["offline"],
                force_refresh=settings["force_refresh"],
                cache_dir=settings["cache_dir"],
                judge_mode=settings["judge_mode"],
            )
            if settings["judge_mode"] == "llm_only" and not judge.llm_client:
                return {
                    "success": False,
                    "error": "judge_mode=llm_only 需要先配置 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL，并关闭离线模式。",
                }

            record = BookRecord(
                source_file=target_result.source_file,
                row_number=target_result.row_number,
                title=target_result.title,
                isbn=target_result.isbn,
                detail_url=target_result.detail_url,
            )
            context = retrieval.retrieve(record)
            judgment = judge.judge(context)
            judgment = review.finalize(context, judgment)
            refreshed = self._build_result(context, judgment)

            with self._results_lock:
                refreshed.manually_reviewed = False
                refreshed.manual_decision = None
                self.results[target_index] = refreshed

            self._recalculate_status_counts()
            self._save_current_state()
            return {"success": True, "result": refreshed.as_dict(), "status": self.get_status()}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _run_rejudge_worker(
        self,
        results: list[BookResult],
        decision_style: str,
        judge_concurrency: int,
        offline: bool,
        force_refresh: bool,
        cache_dir: str,
        judge_mode: str,
        scope: str,
    ) -> None:
        try:
            _retrieval, judge, review = self._build_runtime(
                decision_style=decision_style,
                offline=offline,
                force_refresh=force_refresh,
                cache_dir=cache_dir,
                judge_mode=judge_mode,
            )

            with self._results_lock:
                index_by_record_id = {
                    result.record_id: index
                    for index, result in enumerate(self.results)
                }

            with ThreadPoolExecutor(max_workers=judge_concurrency) as executor:
                futures = {executor.submit(self._judge_existing_result, result, judge, review): result for result in results}
                for future in as_completed(futures):
                    refreshed = future.result()
                    refreshed.manually_reviewed = False
                    refreshed.manual_decision = None
                    with self._results_lock:
                        index = index_by_record_id.get(refreshed.record_id)
                        if index is not None:
                            self.results[index] = refreshed
                    self._recalculate_status_counts()
                    with self._status_lock:
                        self.status.operation = "rejudge"
                        self.status.scope = scope
                        self.status.phase = "judging"
                        self.status.processed += 1
                        self.status.current_title = refreshed.title
                    self._notify_callbacks(refreshed)

            self._recalculate_status_counts()
            with self._status_lock:
                self.status.state = "completed"
                self.status.operation = "rejudge"
                self.status.scope = scope
                self.status.phase = "completed"
                self.status.progress_total = len(results)
                self.status.retrieved = len(results)
                self.status.processed = len(results)
                self.status.current_title = ""

            self._save_history_snapshot()

            self._notify_callbacks(None)
        except Exception as e:
            with self._status_lock:
                self.status.state = "error"
                self.status.operation = "rejudge"
                self.status.scope = scope
                self.status.phase = "error"
                self.status.error = str(e)
            self._notify_callbacks(None)

    def _run_recheck_worker(
        self,
        records: list[BookRecord],
        decision_style: str,
        retrieval_concurrency: int,
        judge_concurrency: int,
        offline: bool,
        force_refresh: bool,
        cache_dir: str,
        judge_mode: str,
        scope: str,
    ) -> None:
        try:
            retrieval, judge, review = self._build_runtime(
                decision_style=decision_style,
                offline=offline,
                force_refresh=force_refresh,
                cache_dir=cache_dir,
                judge_mode=judge_mode,
            )

            contexts: list[BookContext] = []
            with ThreadPoolExecutor(max_workers=retrieval_concurrency) as executor:
                futures = {executor.submit(retrieval.retrieve, record): record for record in records}
                for future in as_completed(futures):
                    context = future.result()
                    contexts.append(context)
                    with self._status_lock:
                        self.status.operation = "recheck"
                        self.status.scope = scope
                        self.status.phase = "retrieval"
                        self.status.retrieved += 1
                        self.status.current_title = context.record.title
                    self._notify_callbacks(None)

            with self._status_lock:
                self.status.operation = "recheck"
                self.status.scope = scope
                self.status.phase = "judging"
                self.status.current_title = ""
            self._notify_callbacks(None)

            with self._results_lock:
                index_by_record_id = {
                    result.record_id: index
                    for index, result in enumerate(self.results)
                }

            with ThreadPoolExecutor(max_workers=judge_concurrency) as executor:
                futures = {executor.submit(self._judge_one, context, judge, review): context for context in contexts}
                for future in as_completed(futures):
                    refreshed = future.result()
                    refreshed.manually_reviewed = False
                    refreshed.manual_decision = None
                    with self._results_lock:
                        index = index_by_record_id.get(refreshed.record_id)
                        if index is not None:
                            self.results[index] = refreshed
                    self._recalculate_status_counts()
                    with self._status_lock:
                        self.status.operation = "recheck"
                        self.status.scope = scope
                        self.status.phase = "judging"
                        self.status.processed += 1
                        self.status.current_title = refreshed.title
                    self._notify_callbacks(refreshed)

            self._recalculate_status_counts()
            with self._status_lock:
                self.status.state = "completed"
                self.status.operation = "recheck"
                self.status.scope = scope
                self.status.phase = "completed"
                self.status.progress_total = len(records)
                self.status.retrieved = len(records)
                self.status.processed = len(records)
                self.status.current_title = ""

            self._save_history_snapshot()

            self._notify_callbacks(None)
        except Exception as e:
            with self._status_lock:
                self.status.state = "error"
                self.status.operation = "recheck"
                self.status.scope = scope
                self.status.phase = "error"
                self.status.error = str(e)
            self._notify_callbacks(None)

    def export_results(self, output_dir: str) -> dict[str, Any]:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        with self._results_lock:
            results = self.results.copy()

        def get_effective_decision(r: BookResult) -> str:
            if r.manually_reviewed and r.manual_decision:
                return r.manual_decision
            return r.decision

        accepted = [r for r in results if get_effective_decision(r) == "accept"]
        rejected = [r for r in results if get_effective_decision(r) == "reject"]
        review = [
            r
            for r in results
            if get_effective_decision(r) == "review" and not r.manually_reviewed
        ]

        def write_csv(path: Path, rows: list[BookResult]) -> None:
            if not rows:
                return
            fieldnames = [
                "source_file",
                "row_number",
                "书名",
                "ISBN",
                "详情页URL",
                "authors",
                "publisher",
                "published_at",
                "categories",
                "summary",
                "decision",
                "confidence",
                "reason_codes",
                "rationale",
                "manually_reviewed",
                "manual_decision",
            ]
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow(
                        {
                            "source_file": row.source_file,
                            "row_number": row.row_number,
                            "书名": row.title,
                            "ISBN": row.isbn,
                            "详情页URL": row.detail_url,
                            "authors": row.authors,
                            "publisher": row.publisher,
                            "published_at": row.published_at,
                            "categories": row.categories,
                            "summary": row.summary,
                            "decision": get_effective_decision(row),
                            "confidence": f"{row.confidence:.2f}",
                            "reason_codes": " | ".join(row.reason_codes),
                            "rationale": row.rationale,
                            "manually_reviewed": "是" if row.manually_reviewed else "否",
                            "manual_decision": row.manual_decision or "",
                        }
                    )

        write_csv(out_path / "accepted.csv", accepted)
        write_csv(out_path / "rejected.csv", rejected)
        write_csv(out_path / "review.csv", review)
        write_csv(out_path / "all.csv", results)

        return {
            "success": True,
            "output_dir": str(out_path.resolve()),
            "accepted": len(accepted),
            "rejected": len(rejected),
            "review": len(review),
        }

    def list_history(self, limit: int = 50) -> list[dict[str, Any]]:
        records = self.history_manager.list_history(limit)
        return [r.as_dict() for r in records]

    def get_history(self, record_id: str) -> dict[str, Any] | None:
        record = self.history_manager.get_history(record_id)
        if record is None:
            return None
        result = record.as_dict()
        if record.results is not None:
            result["results"] = record.results
        return result

    def delete_history(self, record_id: str) -> dict[str, Any]:
        success = self.history_manager.delete_history(record_id)
        return {"success": success}

    def load_history(self, record_id: str) -> dict[str, Any]:
        record = self.history_manager.get_history(record_id)
        if record is None:
            return {"success": False, "error": "History record not found"}

        with self._status_lock:
            self.status.state = "completed"
            self.status.phase = "completed"
            self.status.total = record.total
            self.status.retrieved = record.total
            self.status.processed = record.accepted + record.rejected + record.review
            self.status.accepted = record.accepted
            self.status.rejected = record.rejected
            self.status.review = record.review
            self.status.current_title = ""
            self.status.error = None

        with self._results_lock:
            self.results = []
            if record.results:
                for r in record.results:
                    self.results.append(
                        BookResult(
                            record_id=r.get("record_id", ""),
                            source_file=r.get("source_file", ""),
                            row_number=r.get("row_number", 0),
                            title=r.get("title", ""),
                            isbn=r.get("isbn", ""),
                            detail_url=r.get("detail_url", ""),
                            decision=r.get("decision", "review"),
                            confidence=r.get("confidence", 0.0),
                            reason_codes=r.get("reason_codes", []),
                            rationale=r.get("rationale", ""),
                            evidence_excerpt=r.get("evidence_excerpt", ""),
                            authors=r.get("authors", ""),
                            publisher=r.get("publisher", ""),
                            published_at=r.get("published_at", ""),
                            categories=r.get("categories", ""),
                            summary=r.get("summary", ""),
                            providers=r.get("providers", ""),
                            retrieval_errors=r.get("retrieval_errors", ""),
                            manually_reviewed=r.get("manually_reviewed", False),
                            manual_decision=r.get("manual_decision"),
                        )
                    )

        self._current_filename = record.filename
        self._current_settings = record.settings

        return {"success": True}


_runner: WebPipelineRunner | None = None


def get_runner(history_manager: HistoryManager | None = None) -> WebPipelineRunner:
    global _runner
    if _runner is None:
        _runner = WebPipelineRunner(history_manager=history_manager)
    return _runner
