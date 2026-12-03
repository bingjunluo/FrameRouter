"""Video-MME-v2 data loading utilities."""

from __future__ import annotations

import pandas as pd


def load_videommev2(parquet_path: str, limit: int | None = None) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    if limit is not None:
        df = df.iloc[:limit].copy()
    df = df.reset_index(drop=True)
    df["index"] = range(len(df))
    df["video"] = df["video_id"].apply(str)
    return df
