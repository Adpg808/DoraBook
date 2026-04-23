import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dora_book.models import BookContext, BookRecord, Judgment
from dora_book.webui.runner import BookResult, HistoryManager, WebPipelineRunner


class FakeJudgeAgent:
    def __init__(self, decision_style="balanced", judge_mode="hybrid", llm_client=None) -> None:
        self.decision_style = decision_style
        self.judge_mode = judge_mode
        self.llm_client = llm_client

    def judge(self, context) -> Judgment:
        return Judgment(
            decision="accept",
            confidence=0.9,
            reason_codes=["TEST"],
            rationale="测试判定",
            evidence_excerpt=context.record.title,
        )


class FakeReviewAgent:
    def finalize(self, context, judgment: Judgment) -> Judgment:
        return judgment


class FakeRetrievalAgent:
    calls = 0

    def __init__(self, providers=None, force_refresh=False) -> None:
        self.providers = providers or []
        self.force_refresh = force_refresh

    def retrieve(self, record: BookRecord) -> BookContext:
        type(self).calls += 1
        context = BookContext(record=record)
        context.merged = {
            "title": record.title,
            "summary": "重新检索后的摘要",
            "authors": ["测试作者"],
            "publisher": "测试出版社",
            "categories": ["历史"],
        }
        return context


class FakeRejectJudgeAgent:
    def __init__(self, decision_style="balanced", judge_mode="hybrid", llm_client=None) -> None:
        self.decision_style = decision_style
        self.judge_mode = judge_mode
        self.llm_client = llm_client

    def judge(self, context) -> Judgment:
        return Judgment(
            decision="reject",
            confidence=0.4,
            reason_codes=["REJUDGED"],
            rationale="重新判定后拒绝",
            evidence_excerpt=context.record.title,
        )


class WebPipelineRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        FakeRetrievalAgent.calls = 0

    def test_add_progress_callback_is_idempotent(self) -> None:
        runner = WebPipelineRunner()

        def callback(status, result) -> None:
            return None

        runner.add_progress_callback(callback)
        runner.add_progress_callback(callback)

        self.assertEqual(len(runner._progress_callbacks), 1)

    def test_run_worker_reports_retrieval_progress_before_judging(self) -> None:
        records = [
            BookRecord("sample.csv", 2, "书1", "1", "u1"),
            BookRecord("sample.csv", 3, "书2", "2", "u2"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            runner = WebPipelineRunner(history_manager=HistoryManager(storage_dir=tmpdir))
            runner._current_filename = "sample.csv"
            runner._current_settings = {"judge_mode": "hybrid"}
            runner.status.state = "running"
            runner.status.phase = "retrieval"
            runner.status.total = len(records)

            snapshots: list[dict[str, object]] = []

            def callback(status, result) -> None:
                snapshots.append(
                    {
                        "state": status.state,
                        "phase": status.phase,
                        "retrieved": status.retrieved,
                        "processed": status.processed,
                        "current_title": status.current_title,
                        "has_result": result is not None,
                    }
                )

            runner.add_progress_callback(callback)

            with patch("dora_book.webui.runner.LibraryFitJudgeAgent", FakeJudgeAgent), patch(
                "dora_book.webui.runner.ReviewAgent", FakeReviewAgent
            ):
                runner._run_worker(
                    records=records,
                    out_dir=Path(tmpdir) / "out",
                    decision_style="balanced",
                    retrieval_concurrency=1,
                    judge_concurrency=1,
                    offline=True,
                    force_refresh=False,
                    cache_dir=".cache/dora_book",
                    judge_mode="hybrid",
                )

            retrieval_updates = [
                snapshot
                for snapshot in snapshots
                if snapshot["phase"] == "retrieval" and snapshot["retrieved"] > 0
            ]
            judging_updates = [
                snapshot
                for snapshot in snapshots
                if snapshot["phase"] == "judging" and snapshot["has_result"]
            ]

            self.assertTrue(retrieval_updates)
            self.assertEqual(retrieval_updates[0]["processed"], 0)
            self.assertEqual(retrieval_updates[-1]["retrieved"], len(records))
            self.assertTrue(judging_updates)

            status = runner.get_status()
            self.assertEqual(status["state"], "completed")
            self.assertEqual(status["phase"], "completed")
            self.assertEqual(status["retrieved"], len(records))
            self.assertEqual(status["processed"], len(records))

    def test_start_rejects_llm_only_when_llm_is_unavailable(self) -> None:
        runner = WebPipelineRunner()
        runner._records = [BookRecord("sample.csv", 2, "书1", "1", "u1")]

        with patch("dora_book.webui.runner.build_llm_client", return_value=None):
            result = runner.start(judge_mode="llm_only", offline=False)

        self.assertFalse(result["success"])
        self.assertIn("LLM_API_KEY", result["error"])

    def test_rejudge_replaces_result_and_clears_manual_decision(self) -> None:
        runner = WebPipelineRunner()
        runner._current_settings = {
            "decision_style": "balanced",
            "concurrency": 1,
            "retrieval_concurrency": 1,
            "judge_concurrency": 1,
            "offline": True,
            "force_refresh": False,
            "cache_dir": ".cache/dora_book",
            "judge_mode": "hybrid",
        }
        runner.results = [
            BookResult(
                record_id="sample.csv:2:1",
                source_file="sample.csv",
                row_number=2,
                title="书1",
                isbn="1",
                detail_url="u1",
                decision="review",
                confidence=0.6,
                reason_codes=["OLD"],
                rationale="旧结果",
                evidence_excerpt="书1",
                manually_reviewed=True,
                manual_decision="accept",
            )
        ]
        runner.status.total = 1
        runner.status.processed = 1
        runner.status.retrieved = 1
        runner.status.accepted = 1
        runner.status.rejected = 0
        runner.status.review = 0
        runner.status.state = "completed"
        runner.status.phase = "completed"

        with patch("dora_book.webui.runner.MetadataRetrievalAgent", FakeRetrievalAgent), patch(
            "dora_book.webui.runner.LibraryFitJudgeAgent", FakeRejectJudgeAgent
        ), patch("dora_book.webui.runner.ReviewAgent", FakeReviewAgent):
            result = runner.rejudge("sample.csv:2:1")

        self.assertTrue(result["success"])
        self.assertEqual(result["result"]["decision"], "reject")
        self.assertFalse(result["result"]["manually_reviewed"])
        self.assertIsNone(result["result"]["manual_decision"])
        self.assertEqual(result["result"]["authors"], "测试作者")
        self.assertEqual(runner.status.accepted, 0)
        self.assertEqual(runner.status.rejected, 1)
        self.assertEqual(runner.status.review, 0)

    def test_rejudge_batch_reuses_existing_metadata(self) -> None:
        runner = WebPipelineRunner()
        runner._current_settings = {
            "decision_style": "balanced",
            "concurrency": 1,
            "retrieval_concurrency": 1,
            "judge_concurrency": 1,
            "offline": True,
            "force_refresh": False,
            "cache_dir": ".cache/dora_book",
            "judge_mode": "hybrid",
        }
        runner.results = [
            BookResult(
                record_id="sample.csv:2:1",
                source_file="sample.csv",
                row_number=2,
                title="书1",
                isbn="1",
                detail_url="u1",
                decision="accept",
                confidence=0.9,
                reason_codes=["OLD"],
                rationale="旧结果1",
                evidence_excerpt="书1",
            ),
            BookResult(
                record_id="sample.csv:3:2",
                source_file="sample.csv",
                row_number=3,
                title="书2",
                isbn="2",
                detail_url="u2",
                decision="review",
                confidence=0.6,
                reason_codes=["OLD"],
                rationale="旧结果2",
                evidence_excerpt="书2",
                manually_reviewed=True,
                manual_decision="accept",
            ),
            BookResult(
                record_id="sample.csv:4:3",
                source_file="sample.csv",
                row_number=4,
                title="书3",
                isbn="3",
                detail_url="u3",
                decision="reject",
                confidence=0.2,
                reason_codes=["OLD"],
                rationale="旧结果3",
                evidence_excerpt="书3",
            ),
        ]
        runner.status.total = 3
        runner.status.progress_total = 3
        runner.status.processed = 3
        runner.status.retrieved = 3
        runner.status.accepted = 2
        runner.status.rejected = 1
        runner.status.review = 0
        runner.status.state = "completed"
        runner.status.operation = "run"
        runner.status.scope = "all"
        runner.status.phase = "completed"

        with patch("dora_book.webui.runner.MetadataRetrievalAgent", FakeRetrievalAgent), patch(
            "dora_book.webui.runner.LibraryFitJudgeAgent", FakeRejectJudgeAgent
        ), patch("dora_book.webui.runner.ReviewAgent", FakeReviewAgent):
            result = runner.rejudge_batch("accept")
            self.assertTrue(result["success"])
            runner._worker_thread.join(timeout=1)

        self.assertFalse(runner._worker_thread.is_alive())
        self.assertEqual(runner.status.state, "completed")
        self.assertEqual(runner.status.operation, "rejudge")
        self.assertEqual(runner.status.scope, "accept")
        self.assertEqual(runner.status.total, 3)
        self.assertEqual(runner.status.progress_total, 2)
        self.assertEqual(runner.status.processed, 2)
        self.assertEqual(runner.status.retrieved, 2)
        self.assertEqual(FakeRetrievalAgent.calls, 0)
        self.assertEqual(runner.status.accepted, 0)
        self.assertEqual(runner.status.rejected, 3)
        self.assertEqual(runner.results[0].decision, "reject")
        self.assertEqual(runner.results[1].decision, "reject")
        self.assertFalse(runner.results[1].manually_reviewed)
        self.assertIsNone(runner.results[1].manual_decision)
        self.assertEqual(runner.results[2].decision, "reject")

    def test_recheck_batch_reruns_retrieval_for_selected_scope(self) -> None:
        runner = WebPipelineRunner()
        runner._current_settings = {
            "decision_style": "balanced",
            "concurrency": 1,
            "retrieval_concurrency": 1,
            "judge_concurrency": 1,
            "offline": True,
            "force_refresh": False,
            "cache_dir": ".cache/dora_book",
            "judge_mode": "hybrid",
        }
        runner.results = [
            BookResult(
                record_id="sample.csv:2:1",
                source_file="sample.csv",
                row_number=2,
                title="书1",
                isbn="1",
                detail_url="u1",
                decision="accept",
                confidence=0.9,
                reason_codes=["OLD"],
                rationale="旧结果1",
                evidence_excerpt="书1",
            ),
            BookResult(
                record_id="sample.csv:3:2",
                source_file="sample.csv",
                row_number=3,
                title="书2",
                isbn="2",
                detail_url="u2",
                decision="reject",
                confidence=0.2,
                reason_codes=["OLD"],
                rationale="旧结果2",
                evidence_excerpt="书2",
            ),
        ]
        runner.status.total = 2
        runner.status.progress_total = 2
        runner.status.processed = 2
        runner.status.retrieved = 2
        runner.status.accepted = 1
        runner.status.rejected = 1
        runner.status.review = 0
        runner.status.state = "completed"
        runner.status.operation = "run"
        runner.status.scope = "all"
        runner.status.phase = "completed"

        with patch("dora_book.webui.runner.MetadataRetrievalAgent", FakeRetrievalAgent), patch(
            "dora_book.webui.runner.LibraryFitJudgeAgent", FakeRejectJudgeAgent
        ), patch("dora_book.webui.runner.ReviewAgent", FakeReviewAgent):
            result = runner.recheck_batch("accept")
            self.assertTrue(result["success"])
            runner._worker_thread.join(timeout=1)

        self.assertFalse(runner._worker_thread.is_alive())
        self.assertEqual(runner.status.state, "completed")
        self.assertEqual(runner.status.operation, "recheck")
        self.assertEqual(runner.status.scope, "accept")
        self.assertEqual(runner.status.progress_total, 1)
        self.assertEqual(runner.status.processed, 1)
        self.assertEqual(runner.status.retrieved, 1)
        self.assertEqual(FakeRetrievalAgent.calls, 1)
        self.assertEqual(runner.results[0].authors, "测试作者")
        self.assertEqual(runner.results[0].decision, "reject")
        self.assertEqual(runner.results[1].decision, "reject")


if __name__ == "__main__":
    unittest.main()
