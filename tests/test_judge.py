import unittest

from dora_book.judge import LibraryFitJudgeAgent
from dora_book.models import BookContext, BookRecord, Judgment


def make_context(title: str, summary: str = "", categories: list[str] | None = None, publisher: str = "") -> BookContext:
    context = BookContext(
        record=BookRecord(
            source_file="sample.csv",
            row_number=2,
            title=title,
            isbn="9780000000000",
            detail_url="https://example.com/book",
        )
    )
    context.merged = {
        "title": title,
        "summary": summary,
        "categories": categories or [],
        "publisher": publisher,
        "authors": [],
    }
    return context


class JudgeRulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = LibraryFitJudgeAgent()

    def test_reject_regulation_collection(self) -> None:
        context = make_context("2026最新信访工作法规汇编")
        judgment = self.agent.judge(context)
        self.assertEqual(judgment.decision, "reject")
        self.assertIn("REGULATION_COLLECTION", judgment.reason_codes)

    def test_accept_academic_legal_study(self) -> None:
        context = make_context(
            "乡村数字弱势群体的权利保障研究",
            summary="本书从法学与公共政策角度研究乡村数字弱势群体的权利保障机制。",
            categories=["法律"],
            publisher="某大学出版社",
        )
        judgment = self.agent.judge(context)
        self.assertEqual(judgment.decision, "accept")

    def test_review_political_reference(self) -> None:
        context = make_context(
            "习近平关于树立和践行正确政绩观论述摘编",
            summary="本书收录重要论述，供党员干部学习参考。",
            categories=["政治"],
            publisher="中央文献出版社",
        )
        judgment = self.agent.judge(context)
        self.assertEqual(judgment.decision, "review")

    def test_review_non_research_political_title(self) -> None:
        context = make_context(
            "习近平与一线职工朋友们",
            summary="本书展现习近平同志与一线职工互动的故事，供广大党员干部学习。",
            categories=["政治"],
            publisher="工人出版社",
        )
        judgment = self.agent.judge(context)
        self.assertEqual(judgment.decision, "review")


class FakeLLMClient:
    def __init__(self, decision: str) -> None:
        self.decision = decision

    def judge(self, context, heuristic=None, judge_mode="hybrid"):
        return Judgment(
            decision=self.decision,
            confidence=0.91,
            reason_codes=["LLM_DECISION"],
            rationale="由测试替身 LLM 决定。",
            evidence_excerpt=context.record.title,
            matched_rules=[],
            needs_review=self.decision == "review",
        )


class RetryHttp:
    def __init__(self) -> None:
        self.calls = 0

    def post_json(self, url, payload, headers=None, timeout_override=None):
        self.calls += 1
        if self.calls <= 3:
            content = "not json"
        else:
            content = (
                '{"decision":"accept","confidence":0.8,'
                '"reason_codes":["OK"],"rationale":"ok","evidence_excerpt":"e"}'
            )
        return {"choices": [{"message": {"content": content}}]}


class ArrayContentHttp:
    def post_json(self, url, payload, headers=None, timeout_override=None):
        return {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "output_text", "text": '{"decision":"accept","confidence":"0.8","reason_codes":["OK"],"rationale":"ok","evidence_excerpt":"e"}'}
                        ]
                    }
                }
            ]
        }


class JsonLikeHttp:
    def post_json(self, url, payload, headers=None, timeout_override=None):
        return {
            "choices": [
                {
                    "message": {
                        "content": "<think>analysis</think>\n{'decision':'reject','confidence':0.7,'reason_codes':['OK'],'rationale':'ok','evidence_excerpt':'e'}"
                    }
                }
            ]
        }


class JudgeModeTest(unittest.TestCase):
    def test_llm_only_bypasses_rule_reject(self) -> None:
        context = make_context(
            "2026最新信访工作法规汇编",
            summary="这是一部面向专业研究者的资料书。",
            categories=["法律"],
        )
        agent = LibraryFitJudgeAgent(
            judge_mode="llm_only",
            llm_client=FakeLLMClient("accept"),
        )
        judgment = agent.judge(context)
        self.assertEqual(judgment.decision, "accept")

    def test_llm_only_prompt_contains_new_biases(self) -> None:
        context = make_context(
            "历史中的大与小",
            summary="新华书店为您提供马伯庸的作品《历史中的大与小》在线选购。",
            publisher="湖南文艺出版社",
        )
        client = __import__("dora_book.judge", fromlist=["LLMJudgeClient"]).LLMJudgeClient(
            http=None,
            api_key="k",
            base_url="https://example.com",
            model="test-model",
        )
        prompt = client._build_prompt(context, heuristic=None, judge_mode="llm_only")
        self.assertIn("非研究型的机构学习材料应直接 reject", prompt)
        self.assertIn("成人历史、文明、哲学、人物传记或通识类图书", prompt)
        self.assertIn("简介疑似电商SEO文案", prompt)
        self.assertIn("文创/手账/礼品书/打卡书不要直接 accept", prompt)
        self.assertIn("政府发行报告、机构发布报告、蓝皮书、白皮书直接 reject", prompt)
        self.assertIn("法律法规、法规汇编、司法解释、条文适用、合规手册直接 reject", prompt)
        self.assertIn("某地、某县、某园区、某产业的微观发展研究、年度报告、对策报告直接 reject", prompt)
        self.assertIn("党建读物、党员干部学习材料、党政宣传读本、党政学习读本直接 reject", prompt)
        self.assertIn("法学、政治理论类只保留明显面向大众通识或科普阅读的图书", prompt)
        self.assertNotIn("习近平与一线职工朋友们", prompt)

    def test_hybrid_prompt_excludes_llm_only_rejection_guidance(self) -> None:
        context = make_context(
            "历史中的大与小",
            summary="历史通识作品",
            publisher="湖南文艺出版社",
        )
        client = __import__("dora_book.judge", fromlist=["LLMJudgeClient"]).LLMJudgeClient(
            http=None,
            api_key="k",
            base_url="https://example.com",
            model="test-model",
        )
        prompt = client._build_prompt(context, heuristic=None, judge_mode="hybrid")
        self.assertNotIn("政府发行报告、机构发布报告、蓝皮书、白皮书直接 reject", prompt)
        self.assertNotIn("某地、某县、某园区、某产业的微观发展研究", prompt)
        self.assertNotIn("党建读物、党员干部学习材料", prompt)
        self.assertNotIn("法学、政治理论类只保留明显面向大众通识或科普阅读", prompt)

    def test_llm_client_retries_parse_failures(self) -> None:
        http = RetryHttp()
        client = __import__("dora_book.judge", fromlist=["LLMJudgeClient"]).LLMJudgeClient(
            http=http,
            api_key="k",
            base_url="https://example.com",
            model="test-model",
        )
        context = make_context("在世与认知", summary="哲学通识作品")
        judgment = client.judge(context, heuristic=None, judge_mode="llm_only")
        self.assertIsNotNone(judgment)
        self.assertEqual(judgment.decision, "accept")
        self.assertEqual(http.calls, 4)

    def test_llm_client_accepts_array_content(self) -> None:
        http = ArrayContentHttp()
        client = __import__("dora_book.judge", fromlist=["LLMJudgeClient"]).LLMJudgeClient(
            http=http,
            api_key="k",
            base_url="https://example.com",
            model="test-model",
        )
        context = make_context("历史中的大与小", summary="历史通识作品")
        judgment = client.judge(context, heuristic=None, judge_mode="llm_only")
        self.assertIsNotNone(judgment)
        self.assertEqual(judgment.decision, "accept")

    def test_llm_client_accepts_json_like_content(self) -> None:
        http = JsonLikeHttp()
        client = __import__("dora_book.judge", fromlist=["LLMJudgeClient"]).LLMJudgeClient(
            http=http,
            api_key="k",
            base_url="https://example.com",
            model="test-model",
        )
        context = make_context("思想史导论", summary="思想史研究作品")
        judgment = client.judge(context, heuristic=None, judge_mode="llm_only")
        self.assertIsNotNone(judgment)
        self.assertEqual(judgment.decision, "reject")


if __name__ == "__main__":
    unittest.main()
