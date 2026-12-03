"""End-to-end FrameRouter pipeline."""

from __future__ import annotations

import os
import os.path as osp

import pandas as pd

from .allocation import align_parser_to_dataset, allocate_routes, save_allocated_dataset
from .config import BudgetConfig, RunConfig
from .data import load_videommev2
from .policy import run_answer_stage
from .router import normalize_parser_dataframe, run_router_stage
from .scoring import score_videommev2


def run_framerouter(
    parquet: str,
    video_dir: str,
    subtitle_dir: str | None,
    output_dir: str,
    frame_cache_dir: str,
    budget: BudgetConfig,
    run: RunConfig,
    with_subtitle: bool,
    subtitle_interleave: bool,
    thinking: bool,
    parser_tsv: str | None,
    parser_max_tokens: int,
    answer_max_tokens: int,
    max_pixels: int,
    local_media_path: bool,
    limit: int | None,
    only_allocate: bool,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    df = load_videommev2(parquet, limit=limit)
    low_count = budget.low_route_count(len(df))
    high_count = budget.high_route_count(len(df))
    print(f"Loaded {len(df)} questions")
    print(
        f"Budget: low={budget.low_frames}f x {low_count}, "
        f"high={budget.high_frames}f x {high_count}, "
        f"target_mean={budget.mean_frames(len(df)):.2f}"
    )

    parser_path = parser_tsv or osp.join(output_dir, "parser.tsv")
    if parser_tsv:
        parser_df = normalize_parser_dataframe(pd.read_csv(parser_tsv, sep="\t"))
        if limit is not None:
            parser_df = parser_df[parser_df["index"].isin(df["index"])].copy()
    else:
        parser_df = run_router_stage(
            df=df,
            output_path=parser_path,
            run=run,
            max_tokens=parser_max_tokens,
        )

    parser_df = align_parser_to_dataset(df, parser_df)
    route_df = allocate_routes(parser_df, budget)
    routed_path = osp.join(output_dir, "routes.tsv")
    routed_df = save_allocated_dataset(df, route_df, routed_path)
    print(f"Routes saved to {routed_path}")

    if only_allocate:
        print("Stopped after allocation because --only-allocate was set.")
        return

    pred_path = osp.join(output_dir, "predictions.tsv")
    result_df = run_answer_stage(
        routed_df=routed_df,
        output_path=pred_path,
        video_dir=video_dir,
        subtitle_dir=subtitle_dir,
        frame_cache_dir=frame_cache_dir,
        run=run,
        with_subtitle=with_subtitle,
        subtitle_interleave=subtitle_interleave,
        thinking=thinking,
        max_tokens=answer_max_tokens,
        max_pixels=max_pixels,
        local_media_path=local_media_path,
    )

    print("Evaluating selected-policy predictions...")
    score_videommev2(result_df, pred_path)
