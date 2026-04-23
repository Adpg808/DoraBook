from __future__ import annotations

import argparse
import os
from pathlib import Path

from dora_book.env import load_dotenv
from dora_book.cache import FileCache
from dora_book.http import HttpClient
from dora_book.judge import LibraryFitJudgeAgent, build_llm_client
from dora_book.pipeline import CatalogIngestAgent, MetadataRetrievalAgent, PipelineRunner, ReviewAgent
from dora_book.providers import build_default_providers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Filter bookstore CSV titles for university-library fit.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the full filtering workflow.")
    run_parser.add_argument("--inputs", nargs="+", required=True, help="Input CSV files.")
    run_parser.add_argument("--out-dir", required=True, help="Output directory.")
    run_parser.add_argument("--cache-dir", default=".cache/dora_book", help="Cache directory.")
    run_parser.add_argument("--concurrency", type=int, default=6, help="Concurrent worker count.")
    run_parser.add_argument(
        "--retrieval-concurrency",
        type=int,
        default=0,
        help="Concurrent retrieval worker count. Defaults to --concurrency.",
    )
    run_parser.add_argument(
        "--judge-concurrency",
        type=int,
        default=0,
        help="Concurrent judge worker count. Defaults to --concurrency.",
    )
    run_parser.add_argument("--limit", type=int, default=0, help="Only process the first N rows.")
    run_parser.add_argument(
        "--decision-style",
        choices=["strict", "balanced", "lenient"],
        default="balanced",
        help="How aggressively to filter borderline cases.",
    )
    run_parser.add_argument(
        "--judge-mode",
        choices=["hybrid", "llm_only"],
        default="hybrid",
        help="Use hybrid rules+LLM or LLM-only judging.",
    )
    run_parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable all network retrieval and rely on title-only heuristics.",
    )
    run_parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore cached provider responses and fetch again.",
    )
    run_parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the command-line progress bar.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_command(args)
    parser.error(f"Unsupported command: {args.command}")
    return 2


def run_command(args: argparse.Namespace) -> int:
    load_dotenv()
    judge_mode = os.getenv("DORA_JUDGE_MODE", args.judge_mode)
    retrieval_concurrency = int(
        os.getenv(
            "DORA_RETRIEVAL_CONCURRENCY",
            str(args.retrieval_concurrency or args.concurrency),
        )
    )
    judge_concurrency = int(
        os.getenv(
            "DORA_JUDGE_CONCURRENCY",
            str(args.judge_concurrency or args.concurrency),
        )
    )
    ingest = CatalogIngestAgent()
    records = ingest.load(args.inputs)
    if args.limit and args.limit > 0:
        records = records[: args.limit]

    http = HttpClient()
    llm_client = None if args.offline else build_llm_client(http)
    if judge_mode == "llm_only" and not llm_client:
        raise SystemExit("judge_mode=llm_only 需要先在 .env 中配置 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL。")
    providers = [] if args.offline else build_default_providers(FileCache(args.cache_dir), http)

    retrieval = MetadataRetrievalAgent(providers=providers, force_refresh=args.force_refresh)
    judge = LibraryFitJudgeAgent(
        decision_style=args.decision_style,
        judge_mode=judge_mode,
        llm_client=llm_client,
    )
    review = ReviewAgent()
    runner = PipelineRunner(
        retrieval_agent=retrieval,
        judge_agent=judge,
        review_agent=review,
        out_dir=Path(args.out_dir),
        retrieval_concurrency=retrieval_concurrency,
        judge_concurrency=judge_concurrency,
        show_progress=not args.no_progress,
    )
    summary = runner.run(records)
    print(
        "processed={total} accepted={accepted} rejected={rejected} review={review}".format(
            **summary
        )
    )
    print(f"outputs={Path(args.out_dir).resolve()}")
    return 0
