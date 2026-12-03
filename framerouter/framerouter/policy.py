"""Selected-policy Video-MME-v2 inference."""

from __future__ import annotations

import os.path as osp
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))
EXP_SCRIPTS_DIR = osp.join(REPO_ROOT, "exp_scripts")
for path in [REPO_ROOT, EXP_SCRIPTS_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from ed_afb_method_code.methods.test_video_mme_v2 import extract_characters_regex_v2  # noqa: E402
from exp_scripts.test_video_mme_v2_openai import build_openai_messages, chat_completion  # noqa: E402

from .config import RunConfig


def load_existing_predictions(path: str) -> tuple[dict[int, str], dict[int, str]]:
    predictions: dict[int, str] = {}
    raw_responses: dict[int, str] = {}
    if not osp.exists(path):
        return predictions, raw_responses
    existing = pd.read_csv(path, sep="\t")
    if "prediction" not in existing.columns:
        return predictions, raw_responses
    for _, row in existing.iterrows():
        pred = row.get("prediction", "")
        if pd.notna(pred) and str(pred).strip():
            idx = int(row["index"])
            predictions[idx] = str(pred)
            raw = row.get("raw_response", pred)
            raw_responses[idx] = "" if pd.isna(raw) else str(raw)
    print(f"Answer resume: {len(predictions)} existing predictions")
    return predictions, raw_responses


def save_predictions(df: pd.DataFrame, predictions: dict[int, str], raw_responses: dict[int, str], path: str) -> None:
    out = df.copy()
    out["prediction"] = out["index"].map(lambda idx: predictions.get(int(idx), ""))
    out["raw_response"] = out["index"].map(lambda idx: raw_responses.get(int(idx), ""))
    out.to_csv(path, sep="\t", index=False)


def run_answer_stage(
    routed_df: pd.DataFrame,
    output_path: str,
    video_dir: str,
    subtitle_dir: str | None,
    frame_cache_dir: str,
    run: RunConfig,
    with_subtitle: bool,
    subtitle_interleave: bool,
    thinking: bool,
    max_tokens: int,
    max_pixels: int,
    local_media_path: bool,
) -> pd.DataFrame:
    predictions, raw_responses = load_existing_predictions(output_path)
    todo = [
        i
        for i in range(len(routed_df))
        if int(routed_df.iloc[i]["index"]) not in predictions
    ]
    print(f"Answering {len(todo)}/{len(routed_df)} questions")

    lock = threading.Lock()

    def process_one(i: int) -> tuple[int, str, str]:
        row = routed_df.iloc[i]
        idx = int(row["index"])
        nframe = int(row["nframe"])
        try:
            messages = build_openai_messages(
                row,
                video_dir=video_dir,
                subtitle_dir=subtitle_dir,
                nframe=nframe,
                fps=-1,
                with_subtitle=with_subtitle,
                subtitle_interleave=subtitle_interleave,
                reasoning=False,
                cache_dir=osp.join(frame_cache_dir, f"{nframe}f"),
                max_pixels=max_pixels,
                use_local_path=local_media_path,
                prompt_layout="baseline",
                sampling="uniform",
                prompt_style="baseline",
                subtitle_excerpts=False,
            )
            raw = chat_completion(
                messages,
                model=run.model,
                base_url=run.base_url,
                api_key=run.api_key,
                max_tokens=max_tokens,
                temperature=run.temperature,
                timeout=run.timeout,
                thinking=thinking,
                return_logprob=False,
            )
            pred = extract_characters_regex_v2(raw)
        except Exception as exc:
            raw = f"ERROR: {exc}"
            pred = ""
        return idx, pred, raw

    if todo:
        with ThreadPoolExecutor(max_workers=run.concurrency) as executor:
            futures = {executor.submit(process_one, i): i for i in todo}
            pbar = tqdm(total=len(todo), desc="Selected-policy inference")
            for future in as_completed(futures):
                idx, pred, raw = future.result()
                with lock:
                    predictions[idx] = pred
                    raw_responses[idx] = raw
                    save_predictions(routed_df, predictions, raw_responses, output_path)
                pbar.update(1)
            pbar.close()

    save_predictions(routed_df, predictions, raw_responses, output_path)
    return pd.read_csv(output_path, sep="\t")
