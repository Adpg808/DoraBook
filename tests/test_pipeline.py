import tempfile
import unittest
from pathlib import Path

from dora_book.models import BookContext, BookRecord, Judgment
from dora_book.pipeline import PipelineRunner, ReviewAgent


class FakeRetrievalAgent:
    def retrieve(self, record: BookRecord) -> BookContext:
        context = BookContext(record=record)
        context.merged = {
            "title": record.title,
            "summary": "测试摘要",
            "authors": [],
            "categories": ["历史"],
        }
        return context


class FakeJudgeAgent:
    def judge(self, context: BookContext) -> Judgment:
        return Judgment(
            decision="accept",
            confidence=0.9,
            reason_codes=["TEST"],
            rationale="测试通过",
            evidence_excerpt=context.record.title,
        )


class PipelineRunnerTest(unittest.TestCase):
    def test_runner_uses_split_concurrency_shape(self) -> None:
        records = [
            BookRecord("a.csv", 2, "书1", "1", "u1"),
            BookRecord("a.csv", 3, "书2", "2", "u2"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = PipelineRunner(
                retrieval_agent=FakeRetrievalAgent(),
                judge_agent=FakeJudgeAgent(),
                review_agent=ReviewAgent(),
                out_dir=Path(tmpdir),
                retrieval_concurrency=1,
                judge_concurrency=2,
                show_progress=False,
            )
            summary = runner.run(records)
            self.assertEqual(summary["accepted"], 2)
            self.assertTrue((Path(tmpdir) / "audit.csv").exists())


if __name__ == "__main__":
    unittest.main()
