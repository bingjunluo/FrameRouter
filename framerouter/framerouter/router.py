"""Question-only evidence-demand parser for FrameRouter."""

from __future__ import annotations

import json
import os.path as osp
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

from .config import RunConfig
from .router_prompt import ROUTER_PROMPT


def clamp_score(value: Any, default: float = 0.5) -> float:
    try:
        score = float(value)
    except Exception:
        return default
    if score != score:
        return default
    return max(0.0, min(1.0, score))


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except Exception:
        return {}


def parse_router_response(text: str) -> dict[str, Any]:
    obj = extract_json_object(text)
    return {
        "priority_48": clamp_score(obj.get("priority_48", 0.5)),
        "priority_96": clamp_score(obj.get("priority_96", 0.5)),
        "confidence": clamp_score(obj.get("confidence", 0.0), default=0.0),
        "evidence_anchor": str(obj.get("evidence_anchor", "uncertain"))[:64],
        "router_rationale": str(obj.get("rationale", ""))[:256],
        "router_raw": text,
    }


def normalize_parser_dataframe(parser_df: pd.DataFrame) -> pd.DataFrame:
    """Accept this package's TSV or the original experiment parser TSV."""
    df = parser_df.copy()
    if "priority_48" in df.columns and "priority_96" in df.columns:
        df["priority_48"] = df["priority_48"].map(clamp_score)
        df["priority_96"] = df["priority_96"].map(clamp_score)
        if "confidence" not in df.columns:
            df["confidence"] = 0.0
        if "evidence_anchor" not in df.columns:
            df["evidence_anchor"] = "uncertain"
        if "router_rationale" not in df.columns:
            df["router_rationale"] = ""
        if "router_raw" not in df.columns:
            df["router_raw"] = df.get("parser_raw", "")
        return df

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        raw = str(row.get("parser_raw", ""))
        parsed = {}
        parser_json = row.get("parser_json", "")
        if pd.notna(parser_json) and str(parser_json).strip():
            parsed = extract_json_object(str(parser_json))
        if not parsed:
            parsed = extract_json_object(raw)
        records.append(
            {
                **row.to_dict(),
                "priority_48": clamp_score(parsed.get("priority_48", 0.5)),
                "priority_96": clamp_score(parsed.get("priority_96", 0.5)),
                "confidence": clamp_score(parsed.get("confidence", 0.0), default=0.0),
                "evidence_anchor": str(parsed.get("evidence_anchor", "uncertain"))[:64],
                "router_rationale": str(parsed.get("rationale", ""))[:256],
                "router_raw": raw,
            }
        )
    return pd.DataFrame(records)


def call_text_router(row: pd.Series, run: RunConfig, max_tokens: int) -> str:
    prompt = ROUTER_PROMPT.format(question=row["question"], options=row["options"])
    url = f"{run.base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {run.api_key}", "Content-Type": "application/json"}
    payload = {
        "model": run.parser_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": run.temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    response = requests.post(url, headers=headers, json=payload, timeout=run.timeout)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def run_router_stage(
    df: pd.DataFrame,
    output_path: str,
    run: RunConfig,
    max_tokens: int,
) -> pd.DataFrame:
    existing: dict[int, dict[str, Any]] = {}
    if osp.exists(output_path):
        cached = normalize_parser_dataframe(pd.read_csv(output_path, sep="\t"))
        for _, row in cached.iterrows():
            if pd.notna(row.get("priority_48")) and pd.notna(row.get("priority_96")):
                existing[int(row["index"])] = row.to_dict()
        print(f"Router resume: {len(existing)}/{len(df)} existing parser rows")

    rows: dict[int, dict[str, Any]] = dict(existing)
    todo = [i for i in range(len(df)) if int(df.iloc[i]["index"]) not in rows]
    if not todo:
        return pd.DataFrame([rows[int(i)] for i in df["index"]])

    lock = threading.Lock()

    def process_one(i: int) -> tuple[int, dict[str, Any]]:
        row = df.iloc[i]
        idx = int(row["index"])
        try:
            raw = call_text_router(row=row, run=run, max_tokens=max_tokens)
            parsed = parse_router_response(raw)
        except Exception as exc:
            parsed = parse_router_response("")
            parsed["router_raw"] = f"ERROR: {exc}"
        parsed.update(
            {
                "index": idx,
                "video_id": row.get("video_id", ""),
                "question": row.get("question", ""),
                "options": row.get("options", ""),
            }
        )
        return idx, parsed

    with ThreadPoolExecutor(max_workers=run.concurrency) as executor:
        futures = {executor.submit(process_one, i): i for i in todo}
        pbar = tqdm(total=len(todo), desc="Question-only router")
        for future in as_completed(futures):
            idx, parsed = future.result()
            with lock:
                rows[idx] = parsed
                pd.DataFrame([rows[int(i)] for i in sorted(rows)]).to_csv(
                    output_path, sep="\t", index=False
                )
            pbar.update(1)
        pbar.close()

    return pd.DataFrame([rows[int(i)] for i in df["index"]])
