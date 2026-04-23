from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass
from typing import Any

from dora_book.http import HttpClient
from dora_book.models import BookContext, Judgment

DIRECT_REJECT_RULES: dict[str, list[str]] = {
    "REGULATION_COLLECTION": [
        "法律法规全书",
        "法规汇编",
        "司法解释全书",
        "司法解释",
        "办案手册",
        "条文理解与适用",
        "行政法规",
        "法律汇编",
        "条例汇编",
    ],
    "GOV_REPORT": [
        "政府工作报告",
        "工作报告",
        "报告辅导读本",
        "文件汇编",
    ],
    "EXAM_PREP": [
        "练习册",
        "习题",
        "试卷",
        "同步训练",
        "题库",
        "高考",
        "中考",
        "法考",
        "资格考试",
        "精讲",
        "精练",
    ],
    "CHILDREN_BOOK": [
        "少儿",
        "幼儿",
        "注音",
        "儿童绘本",
        "绘本",
        "幼小衔接",
        "小学",
        "初中",
        "高中",
    ],
    "COMIC_BOOK": [
        "漫画",
        "卡通",
        "图画书",
    ],
}

REVIEW_RULES: dict[str, list[str]] = {
    "POLITICAL_REFERENCE": [
        "习近平",
        "论述摘编",
        "重要文献",
        "学习纲要",
        "学习问答",
        "讲话摘编",
        "学习读本",
        "党中央",
        "党员干部",
    ],
    "EVIDENCE_THIN": [
        "文白对照版",
        "口袋书",
    ],
}

ACADEMIC_POSITIVE_KEYWORDS = [
    "研究",
    "历史",
    "理论",
    "文明",
    "政治学",
    "社会学",
    "法学",
    "权利保障",
    "思想史",
    "学术",
    "史略",
    "文学",
    "小说",
    "传记",
    "散文",
    "诗歌",
]

STRONG_RESEARCH_KEYWORDS = [
    "研究",
    "理论",
    "制度",
    "思想史",
    "史略",
    "文明史",
    "政治学",
    "法学",
    "社会学",
    "保障",
    "方法论",
]

ACADEMIC_PUBLISHER_KEYWORDS = [
    "大学出版社",
    "人民出版社",
    "商务印书馆",
    "社会科学文献出版社",
    "人民文学出版社",
    "中华书局",
]

ADULT_CATEGORY_KEYWORDS = [
    "文学",
    "历史",
    "哲学",
    "政治",
    "法律",
    "社会学",
    "中国现当代文学",
    "外国文学",
]


def normalize_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def extract_json_block(text: str) -> dict[str, Any] | None:
    text = _clean_llm_text(text)
    if not text:
        return None
    candidates: list[str] = []
    fenced_blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.I)
    candidates.extend(block.strip() for block in fenced_blocks if block.strip())

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1].strip())

    candidates.append(text)

    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        parsed = _parse_json_like(candidate)
        if isinstance(parsed, dict):
            return parsed
    return None


def _clean_llm_text(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I).strip()
    if text.lower().startswith("json"):
        text = text[4:].lstrip(": \n")
    return text


def _parse_json_like(candidate: str) -> dict[str, Any] | None:
    for loader in (json.loads, ast.literal_eval):
        try:
            parsed = loader(candidate)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def normalize_llm_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                for key in ("text", "content", "value"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        chunks.append(value)
                        break
        return "\n".join(chunks)
    return str(content or "")


@dataclass(slots=True)
class HeuristicSnapshot:
    judgment: Judgment
    needs_llm: bool


class LLMJudgeClient:
    def __init__(self, http: HttpClient, api_key: str, base_url: str, model: str) -> None:
        self.http = http
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(os.getenv("DORA_LLM_TIMEOUT", os.getenv("DORA_HTTP_TIMEOUT", "15")))
        self.parse_retries = int(os.getenv("DORA_LLM_PARSE_RETRIES", "3"))

    def judge(
        self,
        context: BookContext,
        heuristic: Judgment | None = None,
        judge_mode: str = "hybrid",
    ) -> Judgment | None:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": self._build_system_prompt(judge_mode),
                },
                {
                    "role": "user",
                    "content": self._build_prompt(context, heuristic, judge_mode),
                },
            ],
        }
        attempts = self.parse_retries + 1
        for _ in range(attempts):
            response = self.http.post_json(
                f"{self.base_url}/chat/completions",
                payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout_override=self.timeout,
            )
            raw_content = (
                response.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            content = normalize_llm_content(raw_content)
            judgment = self._parse_judgment(content, heuristic)
            if judgment is not None:
                return judgment
        return None

    def _parse_judgment(
        self,
        content: str,
        heuristic: Judgment | None,
    ) -> Judgment | None:
        parsed = extract_json_block(content)
        if not parsed:
            return None
        decision = str(parsed.get("decision", "")).strip().lower()
        if decision not in {"accept", "reject", "review"}:
            return None
        default_confidence = heuristic.confidence if heuristic is not None else 0.6
        confidence = parsed.get("confidence", default_confidence)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = default_confidence
        return Judgment(
            decision=decision,
            confidence=max(0.0, min(1.0, confidence)),
            reason_codes=[
                str(value)
                for value in parsed.get("reason_codes", [])
                if str(value).strip()
            ],
            rationale=str(parsed.get("rationale", "")).strip(),
            evidence_excerpt=str(parsed.get("evidence_excerpt", "")).strip(),
            matched_rules=list(heuristic.matched_rules) if heuristic is not None else [],
            needs_review=decision == "review",
        )

    def _build_system_prompt(self, judge_mode: str) -> str:
        if judge_mode == "llm_only":
            return (
                "你是大学图书馆馆藏筛选助手。"
                "请直接根据书名、简介、作者、出版社、类目和中图分类号综合判断。"
                "不要把任何关键词规则当成程序硬约束。"
                "但你需要遵循明确的馆藏取向偏好，并尽量减少无必要的 review。"
                "输出 JSON，不要输出额外说明。"
            )
        return (
            "你是大学图书馆馆藏筛选助手。"
            "你只能在硬规则没有直接决定时做补充判断。"
            "输出 JSON，不要输出额外说明。"
        )

    def _build_prompt(
        self,
        context: BookContext,
        heuristic: Judgment | None,
        judge_mode: str,
    ) -> str:
        merged = context.merged
        intro = merged.get("summary") or ""
        sources = ", ".join(e.provider for e in context.evidences) or "none"
        metadata_note = self._build_metadata_note(context)
        guidance = (
            "判断标准：\n"
            "1. 法律法规汇编、政府工作报告、少儿、练习册、绘本、漫画、考试辅导通常不适合大学图书馆常规馆藏。\n"
            "2. 法学研究、政治理论、党史研究、公共政策研究、文学、历史、哲学、传记、学术通识等可保留。\n"
            "3. 党政论述摘编、学习材料、边界不清的法政文献优先 review。\n"
            "4. 不要被营销文案或个别词语误导，重点看图书本质类型、受众和学术/馆藏价值。"
        )
        if judge_mode == "llm_only":
            guidance += (
                "\n5. 非研究型的机构学习材料应直接 reject。"
                "如果一本书本质上是摘编、学习读本、案例宣传材料、访谈故事读物或面向特定组织内部学习使用的资料，"
                "而不是研究性专著、理论研究、史料整理或学术论文集，就不要停留在 review。"
                "\n6. 文创/手账/礼品书/打卡书不要直接 accept。"
                "如果简介或标题显示其核心卖点是手账记录、文创周边、打卡收藏、赠礼属性、装帧纪念、互动体验，"
                "而不是内容研究、知识体系或学术/通识阅读价值，应优先 review；"
                "如果其内容明显以文创消费而非阅读为主，则可直接 reject。"
                "\n7. 信息不足时不要机械地给 review。"
                "如果书名、作者、出版社已经明显显示它是成人历史、文明、哲学、人物传记或通识类图书，"
                "即使简介只有电商营销文案，也优先 accept。"
                "\n8. 只有当书名和现有元数据都无法判断图书本质类型时，才使用 review。"
                "\n9. 成人历史、文明、哲学、人物传记或通识类题名，"
                "在缺少详细简介时通常更接近 accept；"
                "机构学习用途明显、但缺少研究型框架的材料，更接近 reject。"
                "带手账、文创、打卡或礼品属性的书，更接近 review 或 reject，而不是 accept。"
                "\n10. 政府发行报告、机构发布报告、蓝皮书、白皮书直接 reject。"
                "如果图书本质是年度报告、发展报告、研究报告、咨询报告、形势分析报告、政策建议报告，"
                "尤其由政府部门、行业协会、智库、研究院所或课题组发布，应直接 reject。"
                "\n11. 法律法规、法规汇编、司法解释、条文适用、合规手册直接 reject。"
                "如果图书主要提供法条、规章、规范性文件、案例适用、办案指南或实务合规工具，"
                "即使出版社权威或年份较新，也不要 accept。"
                "\n12. 某地、某县、某园区、某产业的微观发展研究、年度报告、对策报告直接 reject。"
                "地域或产业对象过窄、以地方治理经验、区域产业规划、县域/园区/行业发展路径为核心的资料，"
                "不作为普通大学馆藏候选。"
                "\n13. 党建读物、党员干部学习材料、党政宣传读本、党政学习读本直接 reject。"
                "如果主要用途是党建学习、干部培训、主题教育、党课材料、政策宣传或组织内部学习，"
                "不要停留在 review。"
                "\n14. 法学、政治理论类只保留明显面向大众通识或科普阅读的图书。"
                "没有清楚大众通识、科普解释、公共知识读物属性的法学或政治理论图书，"
                "包括研究专著、论文集、教材、案例实务和理论阐释，默认 reject。"
            )
        heuristic_block = ""
        if heuristic is not None:
            heuristic_block = (
                f"\n当前启发式结论：{heuristic.decision}\n"
                f"当前启发式理由码：{', '.join(heuristic.reason_codes) or 'none'}\n"
            )
        return f"""
请判断这本书是否适合作为大学图书馆馆藏。

输出严格 JSON：
{{
  "decision": "accept|reject|review",
  "confidence": 0.0,
  "reason_codes": ["..."],
  "rationale": "中文简短理由",
  "evidence_excerpt": "引用的中文证据摘要"
}}

{guidance}
{heuristic_block}

书名：{context.record.title}
ISBN：{context.record.isbn}
作者：{", ".join(merged.get("authors", []))}
出版社：{merged.get("publisher", "")}
类目：{", ".join(merged.get("categories", []))}
中图分类号：{merged.get("ctc_code", "")}
元数据诊断：{metadata_note}
简介：{intro}
来源：{sources}
""".strip()

    def _build_metadata_note(self, context: BookContext) -> str:
        merged = context.merged
        summary = normalize_text(merged.get("summary"))
        notes: list[str] = []
        if not merged.get("categories"):
            notes.append("缺少类目")
        if not merged.get("ctc_code"):
            notes.append("缺少中图分类号")
        if not summary:
            notes.append("缺少简介")
        elif summary.startswith("新华书店为您提供"):
            notes.append("简介疑似电商SEO文案")
        if not notes:
            return "元数据较完整"
        return "，".join(notes)


class LibraryFitJudgeAgent:
    def __init__(
        self,
        decision_style: str = "balanced",
        judge_mode: str = "hybrid",
        llm_client: LLMJudgeClient | None = None,
    ) -> None:
        self.decision_style = decision_style
        self.judge_mode = judge_mode
        self.llm_client = llm_client

    def judge(self, context: BookContext) -> Judgment:
        if self.judge_mode == "llm_only":
            return self._llm_only_judge(context)
        heuristic_snapshot = self._heuristic_judge(context)
        heuristic = heuristic_snapshot.judgment
        if not heuristic_snapshot.needs_llm or not self.llm_client:
            return heuristic

        try:
            llm_judgment = self.llm_client.judge(context, heuristic, judge_mode=self.judge_mode)
        except Exception as exc:
            heuristic.reason_codes = list(dict.fromkeys([*heuristic.reason_codes, "LLM_UNAVAILABLE"]))
            heuristic.rationale = (
                heuristic.rationale + f" LLM 判定失败，保留启发式结果。({exc})"
            ).strip()
            return heuristic

        if not llm_judgment:
            heuristic.reason_codes = list(dict.fromkeys([*heuristic.reason_codes, "LLM_PARSE_FAILED"]))
            heuristic.rationale = (
                heuristic.rationale
                + f" LLM 返回不可解析，重试{self.llm_client.parse_retries}次后仍失败。"
            ).strip()
            return heuristic

        if self._hits_direct_reject(context):
            return heuristic
        if heuristic.decision == "accept" and llm_judgment.decision == "reject":
            llm_judgment.decision = "review"
            llm_judgment.needs_review = True
            llm_judgment.reason_codes = list(dict.fromkeys([*llm_judgment.reason_codes, "LLM_CONFLICT_WITH_HEURISTIC"]))
        return llm_judgment

    def _llm_only_judge(self, context: BookContext) -> Judgment:
        if not self.llm_client:
            return Judgment(
                decision="review",
                confidence=0.0,
                reason_codes=["LLM_REQUIRED"],
                rationale="当前配置为 llm_only，但未配置 LLM。",
                evidence_excerpt=self._build_evidence_excerpt(
                    normalize_text(context.record.title),
                    normalize_text(context.merged.get("summary")),
                ),
                needs_review=True,
            )
        try:
            llm_judgment = self.llm_client.judge(context, heuristic=None, judge_mode="llm_only")
        except Exception as exc:
            return Judgment(
                decision="review",
                confidence=0.0,
                reason_codes=["LLM_UNAVAILABLE"],
                rationale=f"LLM 判定失败，转入待复核。({exc})",
                evidence_excerpt=self._build_evidence_excerpt(
                    normalize_text(context.record.title),
                    normalize_text(context.merged.get("summary")),
                ),
                needs_review=True,
            )
        if llm_judgment:
            return llm_judgment
        return Judgment(
            decision="review",
            confidence=0.0,
            reason_codes=["LLM_PARSE_FAILED"],
            rationale=f"LLM 返回不可解析，重试{self.llm_client.parse_retries}次后仍失败，转入待复核。",
            evidence_excerpt=self._build_evidence_excerpt(
                normalize_text(context.record.title),
                normalize_text(context.merged.get("summary")),
            ),
            needs_review=True,
        )

    def _heuristic_judge(self, context: BookContext) -> HeuristicSnapshot:
        title = normalize_text(context.record.title)
        merged = context.merged
        summary = normalize_text(merged.get("summary"))
        categories = [normalize_text(value) for value in merged.get("categories", [])]
        publisher = normalize_text(merged.get("publisher"))
        ctc_code = normalize_text(merged.get("ctc_code"))
        text_blob = " ".join(
            value for value in [title, summary, publisher, ctc_code, *categories] if value
        )
        academic_blob = " ".join(
            value for value in [title, publisher, ctc_code, *categories] if value
        )

        matched_rejects = self._match_rule_set(text_blob, DIRECT_REJECT_RULES)
        if matched_rejects:
            reason_codes = list(matched_rejects.keys())
            return HeuristicSnapshot(
                judgment=Judgment(
                    decision="reject",
                    confidence=0.98,
                    reason_codes=reason_codes,
                    rationale=f"命中直接剔除规则：{'，'.join(reason_codes)}。",
                    evidence_excerpt=self._build_evidence_excerpt(title, summary),
                    matched_rules=[f"{code}:{','.join(values)}" for code, values in matched_rejects.items()],
                ),
                needs_llm=False,
            )

        matched_reviews = self._match_rule_set(text_blob, REVIEW_RULES)
        score = 0
        reason_codes: list[str] = []
        matched_rules: list[str] = []

        if summary:
            score += 2
        else:
            score -= 1
            reason_codes.append("MISSING_SUMMARY")

        if any(keyword in text_blob for keyword in ADULT_CATEGORY_KEYWORDS):
            score += 2
            reason_codes.append("ADULT_CATEGORY")

        if any(keyword in academic_blob for keyword in ACADEMIC_POSITIVE_KEYWORDS):
            score += 3
            reason_codes.append("ACADEMIC_SIGNAL")

        if any(keyword in publisher for keyword in ACADEMIC_PUBLISHER_KEYWORDS):
            score += 1
            reason_codes.append("ACADEMIC_PUBLISHER")

        if ctc_code:
            score += 1
            reason_codes.append("HAS_CTC")

        if matched_reviews:
            score -= 1
            reason_codes.extend(matched_reviews.keys())
            matched_rules.extend(
                [f"{code}:{','.join(values)}" for code, values in matched_reviews.items()]
            )
            if not any(keyword in academic_blob for keyword in STRONG_RESEARCH_KEYWORDS):
                judgment = Judgment(
                    decision="review",
                    confidence=0.82,
                    reason_codes=list(dict.fromkeys([*reason_codes, "POLITICAL_OR_REFERENCE_BORDERLINE"])),
                    rationale="命中党政论述或学习材料边界规则，且缺少足够强的研究型信号，转入待复核。",
                    evidence_excerpt=self._build_evidence_excerpt(title, summary),
                    matched_rules=matched_rules,
                    needs_review=True,
                )
                return HeuristicSnapshot(judgment=judgment, needs_llm=self.llm_client is not None)

        if any(keyword in summary for keyword in ["教材", "教辅", "备考", "学习材料"]):
            score -= 3
            reason_codes.append("TEACHING_OR_PREP_SIGNAL")

        if self.decision_style == "strict":
            accept_threshold = 5
            review_threshold = 2
        elif self.decision_style == "lenient":
            accept_threshold = 3
            review_threshold = 0
        else:
            accept_threshold = 4
            review_threshold = 1

        if score >= accept_threshold:
            judgment = Judgment(
                decision="accept",
                confidence=min(0.94, 0.58 + score * 0.06),
                reason_codes=list(dict.fromkeys(reason_codes or ["GENERAL_ADULT_BOOK"])),
                rationale="简介、类目或出版信息显示该书更接近成人阅读或学术馆藏图书。",
                evidence_excerpt=self._build_evidence_excerpt(title, summary),
                matched_rules=matched_rules,
            )
            return HeuristicSnapshot(judgment=judgment, needs_llm=False)

        if score <= review_threshold or matched_reviews:
            judgment = Judgment(
                decision="review",
                confidence=0.55,
                reason_codes=list(dict.fromkeys(reason_codes or ["BORDERLINE_CASE"])),
                rationale="现有证据不足以稳定判断，按保守策略进入待复核。",
                evidence_excerpt=self._build_evidence_excerpt(title, summary),
                matched_rules=matched_rules,
                needs_review=True,
            )
            return HeuristicSnapshot(judgment=judgment, needs_llm=self.llm_client is not None)

        judgment = Judgment(
            decision="accept",
            confidence=0.62,
            reason_codes=list(dict.fromkeys(reason_codes or ["GENERAL_ADULT_BOOK"])),
            rationale="未命中剔除规则，且存在成人读者或研究性信号，先保留为大学馆藏候选。",
            evidence_excerpt=self._build_evidence_excerpt(title, summary),
            matched_rules=matched_rules,
        )
        return HeuristicSnapshot(judgment=judgment, needs_llm=self.llm_client is not None and score < accept_threshold + 1)

    def _match_rule_set(self, text_blob: str, rules: dict[str, list[str]]) -> dict[str, list[str]]:
        matched: dict[str, list[str]] = {}
        for code, keywords in rules.items():
            hits = [keyword for keyword in keywords if keyword and keyword in text_blob]
            if hits:
                matched[code] = hits
        return matched

    def _hits_direct_reject(self, context: BookContext) -> bool:
        title = normalize_text(context.record.title)
        summary = normalize_text(context.merged.get("summary"))
        text_blob = " ".join([title, summary])
        return bool(self._match_rule_set(text_blob, DIRECT_REJECT_RULES))

    def _build_evidence_excerpt(self, title: str, summary: str) -> str:
        if summary:
            return (summary[:220].rstrip() + "…") if len(summary) > 220 else summary
        return title


def build_llm_client(http: HttpClient) -> LLMJudgeClient | None:
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL")
    if not api_key or not base_url or not model:
        return None
    return LLMJudgeClient(http=http, api_key=api_key, base_url=base_url, model=model)
