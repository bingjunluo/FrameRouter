"""Scoring wrapper for Video-MME-v2."""

from __future__ import annotations

import os.path as osp
import sys

import pandas as pd

REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ed_afb_method_code.methods.test_video_mme_v2 import evaluate  # noqa: E402


def score_videommev2(prediction_df: pd.DataFrame, prediction_path: str) -> None:
    evaluate(prediction_df, prediction_path)
