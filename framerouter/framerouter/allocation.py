"""Budget allocation for FrameRouter."""

from __future__ import annotations

import hashlib

import pandas as pd

from .config import BudgetConfig
from .router import clamp_score


def stable_tiebreak(index: int) -> float:
    digest = hashlib.md5(str(index).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def align_parser_to_dataset(df: pd.DataFrame, parser_df: pd.DataFrame) -> pd.DataFrame:
    parser_df = parser_df.drop_duplicates("index", keep="first").copy()
    wanted = set(int(i) for i in df["index"])
    parser_df = parser_df[parser_df["index"].map(lambda x: int(x) in wanted)].copy()
    got = set(int(i) for i in parser_df["index"])
    missing = sorted(wanted - got)
    if missing:
        preview = ", ".join(map(str, missing[:10]))
        raise ValueError(f"Parser TSV is missing {len(missing)} dataset indices: {preview}")
    order = {int(idx): pos for pos, idx in enumerate(df["index"])}
    parser_df["_dataset_order"] = parser_df["index"].map(lambda x: order[int(x)])
    return parser_df.sort_values("_dataset_order").drop(columns=["_dataset_order"]).reset_index(drop=True)


def allocate_routes(parser_df: pd.DataFrame, cfg: BudgetConfig) -> pd.DataFrame:
    total = len(parser_df)
    n_high = cfg.high_route_count(total)
    n_low = cfg.low_route_count(total)
    if n_high + n_low > total:
        raise ValueError("Route counts exceed the dataset size.")

    route_df = parser_df.copy()
    route_df["priority_48"] = route_df["priority_48"].map(clamp_score)
    route_df["priority_96"] = route_df["priority_96"].map(clamp_score)
    route_df["tie"] = route_df["index"].map(lambda x: stable_tiebreak(int(x)))
    route_df["route"] = "mid"
    route_df["nframe"] = cfg.mid_frames

    high_order = route_df.sort_values(
        ["priority_96", "tie"], ascending=[False, True]
    ).index[:n_high]
    route_df.loc[high_order, ["route", "nframe"]] = ["high", cfg.high_frames]

    remaining = route_df[route_df["route"] != "high"]
    low_order = remaining.sort_values(
        ["priority_48", "tie"], ascending=[False, True]
    ).index[:n_low]
    route_df.loc[low_order, ["route", "nframe"]] = ["low", cfg.low_frames]

    route_df = route_df.drop(columns=["tie"])
    counts = route_df["route"].value_counts().to_dict()
    mean_frames = route_df["nframe"].mean()
    print(
        "Route counts:",
        {k: counts.get(k, 0) for k in ["low", "mid", "high"]},
        f"mean_frames={mean_frames:.2f}",
    )
    if abs(mean_frames - cfg.mid_frames) > 1e-9:
        raise RuntimeError("The allocated route does not preserve the target mean budget.")
    return route_df


def save_allocated_dataset(df: pd.DataFrame, route_df: pd.DataFrame, output_path: str) -> pd.DataFrame:
    route_cols = [
        "index",
        "route",
        "nframe",
        "priority_48",
        "priority_96",
        "confidence",
        "evidence_anchor",
        "router_rationale",
        "router_raw",
    ]
    merged = df.merge(route_df[route_cols], on="index", how="left")
    merged.to_csv(output_path, sep="\t", index=False)
    return merged
