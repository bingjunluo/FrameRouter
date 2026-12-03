"""Command-line interface for FrameRouter."""

from __future__ import annotations

import argparse
import os

from .config import BudgetConfig, RunConfig
from .pipeline import run_framerouter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FrameRouter")
    parser.add_argument("--parquet", required=True, help="Video-MME-v2 parquet file")
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--subtitle-dir", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--frame-cache-dir", default=".cache/framerouter_frames")
    parser.add_argument("--model", required=True, help="Answer model served by vLLM")
    parser.add_argument("--parser-model", default=None, help="Defaults to --model")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--with-subtitle", action="store_true")
    parser.add_argument("--subtitle-interleave", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--low-frames", type=int, default=48)
    parser.add_argument("--mid-frames", type=int, default=64)
    parser.add_argument("--high-frames", type=int, default=96)
    parser.add_argument("--parser-tsv", default=None, help="Reuse an existing parser TSV")
    parser.add_argument("--parser-max-tokens", type=int, default=160)
    parser.add_argument("--answer-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-pixels", type=int, default=0)
    parser.add_argument("--local-media-path", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Small smoke-test subset")
    parser.add_argument("--only-allocate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.subtitle_interleave and not args.with_subtitle:
        raise SystemExit("--subtitle-interleave requires --with-subtitle")
    if args.with_subtitle and not args.subtitle_dir:
        raise SystemExit("--subtitle-dir is required with --with-subtitle")

    base_url = (args.base_url or os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
    parser_model = args.parser_model or args.model
    budget = BudgetConfig(
        low_frames=args.low_frames,
        mid_frames=args.mid_frames,
        high_frames=args.high_frames,
    )
    run = RunConfig(
        model=args.model,
        parser_model=parser_model,
        base_url=base_url,
        api_key=api_key,
        temperature=args.temperature,
        timeout=args.timeout,
        concurrency=args.concurrency,
    )

    run_framerouter(
        parquet=args.parquet,
        video_dir=args.video_dir,
        subtitle_dir=args.subtitle_dir,
        output_dir=args.output_dir,
        frame_cache_dir=args.frame_cache_dir,
        budget=budget,
        run=run,
        with_subtitle=args.with_subtitle,
        subtitle_interleave=args.subtitle_interleave,
        thinking=args.thinking,
        parser_tsv=args.parser_tsv,
        parser_max_tokens=args.parser_max_tokens,
        answer_max_tokens=args.answer_max_tokens,
        max_pixels=args.max_pixels,
        local_media_path=args.local_media_path,
        limit=args.limit,
        only_allocate=args.only_allocate,
    )
