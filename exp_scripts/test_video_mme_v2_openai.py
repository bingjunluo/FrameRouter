#!/usr/bin/env python3
"""
Video-MME-v2 inference & evaluation via OpenAI-compatible API (vLLM).

Drop-in replacement for test_video_mme_v2.py that calls a vLLM server
instead of loading model weights locally. No GPU required on the client.

Usage:
    OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
    OPENAI_API_KEY=EMPTY \
    python test_video_mme_v2_openai.py \
        --model your-served-model \
        --parquet /path/to/test.parquet \
        --video-dir /path/to/videos \
        --subtitle-dir /path/to/subtitles \
        --output results/qwen27b_direct.tsv \
        --nframe 64 \
        --with-subtitle
"""

import argparse
import base64
import copy
import json
import logging
import math
import os
import os.path as osp
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm
from transformers import AutoTokenizer

# Re-use scoring/subtitle/frame helpers from the original script
from test_video_mme_v2 import (
    extract_frames,
    load_subtitle_jsonl,
    subtitle_concat_all,
    group_subtitle_segments,
    segments_between_timestamps,
    extract_characters_regex_v2,
    evaluate,
)

# Import SUS sampler
try:
    from sus_sampler import extract_frames_sus
except ImportError:
    extract_frames_sus = None


STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'if', 'then', 'than', 'to', 'of', 'in',
    'on', 'at', 'by', 'for', 'from', 'with', 'without', 'about', 'into', 'onto',
    'is', 'are', 'was', 'were', 'be', 'being', 'been', 'do', 'does', 'did',
    'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how',
    'many', 'much', 'video', 'frame', 'shown', 'following', 'question',
    'option', 'options', 'select', 'best', 'answer', 'correct', 'based',
    'there', 'this', 'that', 'these', 'those', 'it', 'its', 'he', 'she', 'they',
    'them', 'his', 'her', 'their', 'as', 'after', 'before', 'during', 'while',
}

COUNT_EXCLUDE_PAT = re.compile(
    r"\b(how many|number of|count|counts|total number|calculate|calculation|"
    r"numerical|quantity|amount|sum|clock|time|times)\b",
    re.I,
)


def _query_terms(row):
    text = f"{row.get('question', '')} {row.get('options', '')}".lower()
    terms = []
    for tok in re.findall(r"[a-z0-9][a-z0-9'_-]{2,}", text):
        tok = tok.strip("'_-")
        if len(tok) < 3 or tok in STOPWORDS:
            continue
        terms.append(tok)
    # Preserve order while removing duplicates.
    seen = set()
    out = []
    for tok in terms:
        if tok not in seen:
            out.append(tok)
            seen.add(tok)
    return out


def _subtitle_segments_with_scores(subtitle_path, row):
    entries = load_subtitle_jsonl(subtitle_path) if subtitle_path else None
    segments = group_subtitle_segments(entries)
    terms = _query_terms(row)
    if not segments or not terms:
        return segments, [], set()

    scored = []
    matched_terms = set()
    df = {}
    seg_tokens = []
    for seg in segments:
        text = seg.get('text', '').lower()
        toks = set(re.findall(r"[a-z0-9][a-z0-9'_-]{2,}", text))
        seg_tokens.append((text, toks))
        for term in terms:
            if term in toks or term in text:
                df[term] = df.get(term, 0) + 1
    nseg = max(1, len(segments))
    for seg, (text, seg_terms) in zip(segments, seg_tokens):
        score = 0.0
        local_hits = set()
        for term in terms:
            if term in seg_terms or term in text:
                local_hits.add(term)
                matched_terms.add(term)
                idf = math.log((nseg + 1) / (df.get(term, 0) + 1)) + 1.0
                score += idf * (2.0 if len(term) >= 5 else 1.0)
        if len(local_hits) >= 2:
            score *= 1.25
        if score > 0:
            scored.append((score, float(seg['start_time']), float(seg['end_time'])))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return segments, scored, matched_terms


def relevant_subtitle_excerpt_text(subtitle_path, row, max_segments=3,
                                   min_unique_hits=2, min_score=2.0):
    segments, scored, matched_terms = _subtitle_segments_with_scores(subtitle_path, row)
    if len(matched_terms) < min_unique_hits or not scored:
        return ''
    selected = []
    used = []
    for score, start, end in scored:
        if score < min_score:
            continue
        overlaps = False
        for old_s, old_e in used:
            inter = max(0.0, min(end, old_e) - max(start, old_s))
            if inter / max(1e-6, min(end - start, old_e - old_s)) > 0.4:
                overlaps = True
                break
        if overlaps:
            continue
        for seg in segments:
            if abs(float(seg['start_time']) - start) < 1e-3 and abs(float(seg['end_time']) - end) < 1e-3:
                text = str(seg.get('text', '')).strip()
                if text:
                    selected.append(f'[{start:.2f}s - {end:.2f}s] {text}')
                    used.append((start, end))
                break
        if len(selected) >= max_segments:
            break
    if not selected:
        return ''
    return 'Relevant subtitle excerpts:\n' + '\n'.join(selected)


def _merge_windows(scored, duration, window_sec=24.0, max_windows=3):
    windows = []
    for score, start, end in scored:
        center = 0.5 * (start + end)
        ws = max(0.0, center - window_sec / 2.0)
        we = min(duration, center + window_sec / 2.0)
        # Avoid selecting several adjacent subtitle hits from the same local area.
        overlaps = False
        for old_s, old_e in windows:
            inter = max(0.0, min(we, old_e) - max(ws, old_s))
            if inter / max(1e-6, min(we - ws, old_e - old_s)) > 0.4:
                overlaps = True
                break
        if not overlaps:
            windows.append((ws, we))
        if len(windows) >= max_windows:
            break
    return windows


def _uniform_indices(n_frames, nframe):
    step_size = n_frames / (nframe + 1)
    return [int(i * step_size) for i in range(1, nframe + 1)]


def _indices_in_windows(windows, fps, n_frames, n_focus):
    if not windows or n_focus <= 0:
        return []
    total_span = sum(max(0.01, e - s) for s, e in windows)
    indices = []
    remaining = n_focus
    for wi, (start, end) in enumerate(windows):
        span = max(0.01, end - start)
        if wi == len(windows) - 1:
            k = remaining
        else:
            k = max(1, int(round(n_focus * span / total_span)))
            k = min(k, remaining - (len(windows) - wi - 1))
        remaining -= k
        start_idx = max(0, int(start * fps))
        end_idx = min(n_frames - 1, max(start_idx + 1, int(end * fps)))
        if k == 1:
            indices.append((start_idx + end_idx) // 2)
        else:
            step = (end_idx - start_idx) / (k + 1)
            indices.extend(int(start_idx + step * i) for i in range(1, k + 1))
    return indices


def extract_frames_subtitle_window(video_path, subtitle_path, row, nframe=96,
                                   cache_dir=None, window_sec=24.0,
                                   focus_ratio=0.65, max_windows=3,
                                   min_unique_hits=1,
                                   exclude_count_questions=False):
    """Question-conditioned subtitle-window sampler.

    It uses only the current question/options and current video's subtitles to
    densify frames near subtitle windows matching question terms. Answer prompts
    are unchanged; this only changes frame timestamps.
    """
    import decord
    from PIL import Image

    vid = decord.VideoReader(video_path)
    video_info = {'fps': vid.get_avg_fps(), 'n_frames': len(vid)}
    duration = video_info['n_frames'] / max(1e-6, video_info['fps'])
    question_text = f"{row.get('question', '')} {row.get('options', '')}"
    if exclude_count_questions and COUNT_EXCLUDE_PAT.search(question_text):
        return extract_frames(video_path, nframe=nframe, fps=-1, cache_dir=cache_dir)
    _, scored, matched_terms = _subtitle_segments_with_scores(subtitle_path, row)
    if len(matched_terms) < min_unique_hits:
        return extract_frames(video_path, nframe=nframe, fps=-1, cache_dir=cache_dir)
    windows = _merge_windows(scored, duration, window_sec=window_sec, max_windows=max_windows)

    if not windows:
        return extract_frames(video_path, nframe=nframe, fps=-1, cache_dir=cache_dir)

    n_focus = max(1, min(nframe, int(round(nframe * focus_ratio))))
    n_global = max(0, nframe - n_focus)
    focus = _indices_in_windows(windows, video_info['fps'], video_info['n_frames'], n_focus)
    global_idx = _uniform_indices(video_info['n_frames'], n_global) if n_global else []
    indices = sorted(set(focus + global_idx))

    # Keep the requested frame count after de-duplication.
    if len(indices) < nframe:
        for idx in _uniform_indices(video_info['n_frames'], nframe * 2):
            if idx not in indices:
                indices.append(idx)
            if len(indices) >= nframe:
                break
        indices = sorted(indices)
    elif len(indices) > nframe:
        step = len(indices) / nframe
        indices = [indices[int(i * step)] for i in range(nframe)]

    vid_name = osp.splitext(osp.basename(video_path))[0]
    if cache_dir is None:
        cache_dir = '/tmp/videommev2_frames_openai'
    frame_dir = osp.join(cache_dir, vid_name)
    os.makedirs(frame_dir, exist_ok=True)
    qid = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(row.get('question_id', row.get('index', 'q'))))
    tag = f'subwin_{qid}_n{nframe}'
    frame_paths = [osp.join(frame_dir, f'frame_{tag}_{i:04d}.jpg') for i in range(len(indices))]

    if not all(osp.exists(p) for p in frame_paths):
        images = [vid[i].asnumpy() for i in indices]
        for arr, p in zip(images, frame_paths):
            if not osp.exists(p):
                Image.fromarray(arr).save(p)

    return frame_paths, indices, video_info


def extract_frames_motion_mmr(video_path, row, nframe=64, fps=-1, cache_dir=None,
                              candidate_factor=4, focus_ratio=0.5,
                              temporal_radius=8):
    """Motion/change-aware sampler using only current video pixels.

    It builds a dense uniform candidate pool, scores candidates by adjacent
    frame differences, then mixes high-change frames with global uniform frames.
    """
    import decord
    from PIL import Image

    vid = decord.VideoReader(video_path)
    video_info = {'fps': vid.get_avg_fps(), 'n_frames': len(vid)}
    n_candidates = max(nframe, nframe * candidate_factor)
    candidates = _uniform_indices(video_info['n_frames'], n_candidates)
    if len(candidates) <= nframe:
        return extract_frames(video_path, nframe=nframe, fps=fps, cache_dir=cache_dir)

    # Decode low-resolution candidate frames for cheap frame-difference scores.
    small = []
    for idx in candidates:
        img = Image.fromarray(vid[idx].asnumpy()).convert('L').resize((64, 64))
        small.append(img)
    scores = []
    import numpy as np
    arrays = [np.asarray(im, dtype=np.float32) for im in small]
    for i, arr in enumerate(arrays):
        diffs = []
        if i > 0:
            diffs.append(np.mean(np.abs(arr - arrays[i - 1])))
        if i + 1 < len(arrays):
            diffs.append(np.mean(np.abs(arr - arrays[i + 1])))
        scores.append(max(diffs) if diffs else 0.0)

    n_focus = max(1, min(nframe, int(round(nframe * focus_ratio))))
    n_global = max(0, nframe - n_focus)
    selected = []
    for i in sorted(range(len(candidates)), key=lambda j: scores[j], reverse=True):
        if all(abs(i - j) >= temporal_radius for j in selected):
            selected.append(i)
        if len(selected) >= n_focus:
            break
    global_indices = _uniform_indices(video_info['n_frames'], n_global) if n_global else []
    indices = sorted(set([candidates[i] for i in selected] + global_indices))
    if len(indices) < nframe:
        for idx in _uniform_indices(video_info['n_frames'], nframe * 2):
            if idx not in indices:
                indices.append(idx)
            if len(indices) >= nframe:
                break
        indices = sorted(indices)
    elif len(indices) > nframe:
        step = len(indices) / nframe
        indices = [indices[int(i * step)] for i in range(nframe)]

    vid_name = osp.splitext(osp.basename(video_path))[0]
    if cache_dir is None:
        cache_dir = '/tmp/videommev2_frames_openai'
    frame_dir = osp.join(cache_dir, vid_name)
    os.makedirs(frame_dir, exist_ok=True)
    qid = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(row.get('question_id', row.get('index', 'q'))))
    tag = f'motion_{qid}_n{nframe}'
    frame_paths = [osp.join(frame_dir, f'frame_{tag}_{i:04d}.jpg') for i in range(len(indices))]
    if not all(osp.exists(p) for p in frame_paths):
        images = [vid[i].asnumpy() for i in indices]
        for arr, p in zip(images, frame_paths):
            if not osp.exists(p):
                Image.fromarray(arr).save(p)
    return frame_paths, indices, video_info

# ──────────────────────────────────────────────
# Prompts  (identical to test_video_mme_v2.py)
# ──────────────────────────────────────────────
WO_SUB_PROMPT = 'These are the frames of a video.'
WITH_SUB_PROMPT = (
    'These are the frames of a video. '
    "This video's subtitles are listed below:\n{}\n"
)
WITH_SUB_PROMPT_INTERLEAVE = (
    'These are the frames of a video with corresponding subtitles shown between frames. '
    'The subtitles indicate what is being said during the time interval between adjacent frames.'
)
THINK_PROMPT = (
    'Please perform a detailed reasoning based on the provided video frames to answer the following '
    'multiple-choice question selecting the best option from A through H and providing your final response '
    "strictly in the format: 'Final Answer: <letter>."
)
INSTRUCT_PROMPT = (
    'Select the best answer to the following multiple-choice question based on the video. '
    'Respond with only the letter (A, B, C, D, E, F, G, or H) of the correct option.'
)
EGRP_PROMPT = (
    'You are viewing a sparsely sampled sequence of frames from a long video. '
    'There are meaningful temporal gaps between consecutive frames. '
    'Do not assume continuous motion or smooth transitions between shown frames. '
    'Reason carefully about what might happen between the shown frames, and select the best answer '
    'to the following multiple-choice question based on the video. '
    'Respond with only the letter (A, B, C, D, E, F, G, or H) of the correct option.'
)


# ──────────────────────────────────────────────
# Frame → base64
# ──────────────────────────────────────────────
def frame_to_base64(path: str, max_pixels: int = 0) -> str:
    if max_pixels > 0:
        from PIL import Image
        import io
        img = Image.open(path)
        w, h = img.size
        if w * h > max_pixels:
            scale = (max_pixels / (w * h)) ** 0.5
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=85)
        return base64.b64encode(buf.getvalue()).decode('utf-8')
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


# ──────────────────────────────────────────────
# Build OpenAI-format messages
# ──────────────────────────────────────────────
def build_openai_messages(row, video_dir, subtitle_dir, nframe, fps,
                          with_subtitle, subtitle_interleave, reasoning,
                          cache_dir=None, max_pixels=0, use_local_path=False,
                          prompt_layout='baseline', sampling='uniform', prompt_style='baseline',
                          subtitle_excerpts=False):
    video_path = osp.join(video_dir, str(row['video']) + '.mp4')
    
    subtitle_path = osp.join(subtitle_dir, str(row['video']) + '.jsonl') if subtitle_dir else None
    
    if sampling == 'subtitle_window' and subtitle_path and osp.exists(subtitle_path):
        frame_paths, indices, video_info = extract_frames_subtitle_window(
            video_path, subtitle_path, row, nframe=nframe, cache_dir=cache_dir)
    elif sampling == 'subtitle_window_safe' and subtitle_path and osp.exists(subtitle_path):
        frame_paths, indices, video_info = extract_frames_subtitle_window(
            video_path, subtitle_path, row, nframe=nframe, cache_dir=cache_dir,
            window_sec=32.0, focus_ratio=0.35, max_windows=2,
            min_unique_hits=2, exclude_count_questions=True)
    elif sampling == 'motion_mmr':
        frame_paths, indices, video_info = extract_frames_motion_mmr(
            video_path, row, nframe=nframe, fps=fps, cache_dir=cache_dir)
    elif sampling == 'sus' and extract_frames_sus is not None and subtitle_path and osp.exists(subtitle_path):
        frame_paths, indices, video_info = extract_frames_sus(
            video_path, subtitle_path, nframe=nframe, cache_dir=cache_dir)
    else:
        frame_paths, indices, video_info = extract_frames(
            video_path, nframe=nframe, fps=fps, cache_dir=cache_dir)

    vid_fps = video_info['fps']
    frame_timestamps = [idx / vid_fps for idx in indices]

    # Load subtitle JSONL if needed
    sub_entries = None
    if with_subtitle:
        sub_path = osp.join(subtitle_dir, str(row['video']) + '.jsonl')
        sub_entries = load_subtitle_jsonl(sub_path)

    def frame_url(fp):
        if use_local_path:
            return f'file://{osp.abspath(fp)}'
        return f'data:image/jpeg;base64,{frame_to_base64(fp, max_pixels)}'

    content = []
    response_prompt = THINK_PROMPT if reasoning else (EGRP_PROMPT if prompt_style == 'egrp' else INSTRUCT_PROMPT)

    question_text = f"Question: {row['question']}\nOptions:\n{row['options']}"
    excerpt_text = ''
    if subtitle_excerpts and subtitle_path and osp.exists(subtitle_path):
        excerpt_text = relevant_subtitle_excerpt_text(subtitle_path, row)

    if prompt_layout == 'tap':
        content.append({
            'type': 'text',
            'text': (
                'You will answer the following multiple-choice question after reviewing the video.\n'
                f'{question_text}\n'
                'Do not answer yet. Use the upcoming frames and subtitles only to identify the evidence needed for this exact question.'
            ),
        })

    if with_subtitle and subtitle_interleave:
        # ── Interleave mode: image → subtitle segments → image → ... ──
        # Group word-level entries into sentence-level segments using JSONL timestamps.
        segments = group_subtitle_segments(sub_entries)

        for i, (fp, frame_ts) in enumerate(zip(frame_paths, frame_timestamps)):
            end_ts = (frame_timestamps[i + 1] if i < len(frame_timestamps) - 1
                      else frame_ts + 1.0)
            content.append({
                'type': 'image_url',
                'image_url': {'url': frame_url(fp)},
            })
            for seg in segments_between_timestamps(segments, frame_ts, end_ts):
                content.append({
                    'type': 'text',
                    'text': f'[Subtitle {seg["start_time"]:.2f}s - {seg["end_time"]:.2f}s]: {seg["text"]}',
                })
        text_prompt = WITH_SUB_PROMPT_INTERLEAVE
    else:
        for fp in frame_paths:
            content.append({
                'type': 'image_url',
                'image_url': {'url': frame_url(fp)},
            })
        if with_subtitle:
            text_prompt = WITH_SUB_PROMPT.format(subtitle_concat_all(sub_entries))
        else:
            text_prompt = WO_SUB_PROMPT

    if prompt_layout == 'tap':
        content.append({
            'type': 'text',
            'text': (
                'Reminder: answer the question stated at the beginning using the video evidence above.\n'
                'Respond with only one letter: A, B, C, D, E, F, G, or H. Do not explain.'
            ),
        })
    else:
        excerpt_block = f'\n\n{excerpt_text}' if excerpt_text else ''
        content.append({
            'type': 'text',
            'text': (
                f'{text_prompt}{excerpt_block}\n\n{question_text}\n\n{response_prompt}\n'
                'Respond with only one letter: A, B, C, D, E, F, G, or H. Do not explain.'
            ),
        })

    return [{'role': 'user', 'content': content}]


# ──────────────────────────────────────────────
# API logger
# ──────────────────────────────────────────────
req_logger = logging.getLogger('openai_requests')


def chat_completion(messages, model, base_url, api_key, max_tokens=512,
                    temperature=0.0, timeout=300, thinking=False,
                    return_logprob=False, thinking_budget=0, tokenizer=None):
    """Call vLLM /v1/chat/completions and return reply string."""
    url = f'{base_url}/chat/completions'
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}

    payload = {
        'model': model,
        'messages': messages,
        'temperature': temperature,
        'max_tokens': max_tokens,
    }

    if thinking_budget > 0:
        # Two-step call: first get reasoning, then answer
        # Step 1: get reasoning
        reasoning_payload = copy.deepcopy(payload)
        reasoning_payload['max_tokens'] = thinking_budget
        reasoning_payload['chat_template_kwargs'] = {'enable_thinking': True}
        
        req_logger.info(f'REQUEST: {json.dumps(reasoning_payload, ensure_ascii=False)}')
        r = requests.post(url, headers=headers, json=reasoning_payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        req_logger.info(f'RESPONSE: {json.dumps(data, ensure_ascii=False)}')
        reasoning_text = data['choices'][0]['message']['content']
        
        # Strip <think> tags if present
        if '<think>' in reasoning_text and '</think>' in reasoning_text:
            reasoning_text = reasoning_text.split('</think>')[0].replace('<think>', '').strip()
        
        # Step 2: get answer with reasoning prepended
        answer_messages = copy.deepcopy(messages)
        answer_messages.append({'role': 'assistant', 'content': reasoning_text})
        answer_messages.append({'role': 'user', 'content': 'Based on your reasoning above, what is the final answer? Respond with only the letter.'})
        
        answer_payload = copy.deepcopy(payload)
        answer_payload['messages'] = answer_messages
        answer_payload['chat_template_kwargs'] = {'enable_thinking': False}
        
        req_logger.info(f'REQUEST: {json.dumps(answer_payload, ensure_ascii=False)}')
        r = requests.post(url, headers=headers, json=answer_payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        req_logger.info(f'RESPONSE: {json.dumps(data, ensure_ascii=False)}')
        reply = data['choices'][0]['message']['content']
        
        if return_logprob:
            # Get logprob for the answer
            logprobs = data['choices'][0].get('logprobs', {})
            return reply, reasoning_text, logprobs
        return reply, reasoning_text

    if thinking:
        payload['chat_template_kwargs'] = {'enable_thinking': True}
    else:
        payload['chat_template_kwargs'] = {'enable_thinking': False}

    if return_logprob:
        payload['logprobs'] = True
        payload['top_logprobs'] = 5

    req_logger.info(f'REQUEST: {json.dumps(payload, ensure_ascii=False)}')
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    req_logger.info(f'RESPONSE: {json.dumps(data, ensure_ascii=False)}')
    reply = data['choices'][0]['message']['content']

    if thinking and '<think>' in reply and '</think>' in reply:
        reply = reply.split('</think>')[-1].strip()

    if return_logprob:
        logprobs = data['choices'][0].get('logprobs', {})
        return reply, logprobs
    return reply


def _save_results(df, predictions, output_path, answer_logprobs=None, reasonings=None, raw_responses=None):
    df = df.copy()
    df['prediction'] = df['index'].map(lambda i: predictions.get(i, ''))
    if raw_responses is not None:
        df['raw_response'] = df['index'].map(lambda i: raw_responses.get(i, ''))
    if answer_logprobs is not None:
        df['answer_logprob'] = df['index'].map(lambda i: answer_logprobs.get(i, None))
    if reasonings is not None:
        df['reasoning'] = df['index'].map(lambda i: reasonings.get(i, ''))
    df.to_csv(output_path, sep='\t', index=False)


def main():
    parser = argparse.ArgumentParser(
        description='Video-MME-v2 inference via OpenAI-compatible API (vLLM)')
    # Data
    parser.add_argument('--parquet', required=True)
    parser.add_argument('--video-dir', required=True)
    parser.add_argument('--subtitle-dir', default=None)
    parser.add_argument('--frame-cache-dir', default='/tmp/videommev2_frames_openai')
    parser.add_argument('--output', default=None)
    # Sampling
    parser.add_argument('--nframe', type=int, default=64)
    parser.add_argument('--fps', type=float, default=-1)
    # Switches
    parser.add_argument('--with-subtitle', action='store_true')
    parser.add_argument('--subtitle-interleave', action='store_true')
    parser.add_argument('--reasoning', action='store_true')
    parser.add_argument('--thinking', action='store_true',
                        help='Enable thinking mode (Qwen3.5-Think). Strips <think> block from output.')
    # Model / API
    parser.add_argument('--model', required=True,
                        help='Model name as registered in vLLM (e.g. your-served-model)')
    parser.add_argument('--base-url', default=None,
                        help='vLLM base URL (default: $OPENAI_BASE_URL or http://127.0.0.1:8000/v1)')
    parser.add_argument('--api-key', default=None,
                        help='API key (default: $OPENAI_API_KEY or EMPTY)')
    # Generation
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--timeout', type=int, default=300,
                        help='Per-request HTTP timeout in seconds')
    parser.add_argument('--concurrency', type=int, default=8,
                        help='Number of concurrent requests to vLLM (default: 8)')
    parser.add_argument('--max-pixels', type=int, default=0,
                        help='Max pixels per frame (0=no resize). Use ~360000 for 512 frames.')
    parser.add_argument('--logprob', action='store_true',
                        help='Request answer-letter logprob from vLLM and save to TSV (for subtitle selector).')
    parser.add_argument('--thinking-budget', type=int, default=0,
                        help='Thinking budget in tokens (0=disabled). Uses two-step call: first get reasoning, then generate answer.')
    parser.add_argument('--tokenizer', default=None,
                        help='Tokenizer name or path for thinking budget (default: same as --model)')
    parser.add_argument('--local-media-path', action='store_true',
                        help='Send images as file:// URLs instead of base64. Requires vLLM --allowed-local-media-path to include the frame cache dir.')
    parser.add_argument('--prompt-layout', choices=['baseline', 'tap'], default='baseline',
                        help='Prompt layout: baseline keeps question after video; tap places question before video and adds a final reminder.')
    parser.add_argument('--prompt-style', choices=['baseline', 'egrp'], default='baseline',
                        help='Prompt style: baseline uses standard instruction; egrp adds explicit gap-reasoning guidance.')
    parser.add_argument('--sampling', choices=['uniform', 'sus', 'subtitle_window', 'subtitle_window_safe', 'motion_mmr'], default='uniform',
                        help='Frame sampling strategy: uniform, sus, or current-question subtitle-window densification.')
    parser.add_argument('--subtitle-excerpts', action='store_true',
                        help='Append current-question relevant subtitle excerpts selected from the current video only.')
    args = parser.parse_args()

    if args.subtitle_interleave and not args.with_subtitle:
        parser.error('--subtitle-interleave requires --with-subtitle')
    if args.with_subtitle and args.subtitle_dir is None:
        parser.error('--subtitle-dir is required when --with-subtitle is set')

    base_url = args.base_url or os.environ.get('OPENAI_BASE_URL', 'http://127.0.0.1:8000/v1')
    api_key = args.api_key or os.environ.get('OPENAI_API_KEY', 'EMPTY')

    # Set up API trace logger
    if args.output:
        trace_path = args.output.rsplit('.', 1)[0] + '_api_trace.log'
    else:
        trace_path = 'api_trace.log'
    fh = logging.FileHandler(trace_path, mode='a', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    req_logger.addHandler(fh)
    req_logger.setLevel(logging.INFO)
    req_logger.propagate = False

    tokenizer = None
    if args.thinking_budget > 0:
        tok_path = args.tokenizer or args.model
        print(f'Loading tokenizer from {tok_path} ...')
        tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)

    df = pd.read_parquet(args.parquet)
    df = df.assign(index=range(len(df)))
    df['video'] = df['video_id'].apply(str)

    if args.output is None:
        tag = osp.basename(args.model.rstrip('/'))
        suffix_parts = [f'{args.nframe}frame' if args.nframe > 0 else f'{args.fps}fps']
        if args.with_subtitle:
            suffix_parts.append('subs_interleave' if args.subtitle_interleave else 'subs')
        if args.reasoning:
            suffix_parts.append('reasoning')
        if args.prompt_layout != 'baseline':
            suffix_parts.append(args.prompt_layout)
        if args.sampling != 'uniform':
            suffix_parts.append(args.sampling)
        args.output = f'Video-MME-v2_{tag}_{"_".join(suffix_parts)}.tsv'

    # Resume support
    predictions = {}
    answer_logprobs = {}
    raw_responses = {}
    if osp.exists(args.output):
        existing = pd.read_csv(args.output, sep='\t')
        if 'prediction' in existing.columns:
            for _, r in existing.iterrows():
                if pd.notna(r.get('prediction')) and str(r['prediction']).strip():
                    predictions[int(r['index'])] = str(r['prediction'])
                    if 'raw_response' in existing.columns and pd.notna(r.get('raw_response')):
                        raw_responses[int(r['index'])] = str(r.get('raw_response', ''))
                    else:
                        raw_responses[int(r['index'])] = str(r['prediction'])
                if 'answer_logprob' in existing.columns and pd.notna(r.get('answer_logprob')):
                    answer_logprobs[int(r['index'])] = r['answer_logprob']
        print(f'Resuming: {len(predictions)} existing predictions')

    todo = [i for i in range(len(df)) if int(df.iloc[i]['index']) not in predictions]
    if not todo:
        print('All predictions done, skipping to evaluation.')
    else:
        print(f'Running {len(todo)}/{len(df)} questions  concurrency={args.concurrency}')
        print(f'  model={args.model}  nframe={args.nframe}  sub={args.with_subtitle}  prompt_layout={args.prompt_layout}  sampling={args.sampling}')
        print(f'  base_url={base_url}  output={args.output}')

        lock = threading.Lock()
        save_counter = [0]
        reasonings = {}

        def process_one(i):
            row = df.iloc[i]
            idx = int(row['index'])
            try:
                messages = build_openai_messages(
                    row, args.video_dir, args.subtitle_dir,
                    nframe=args.nframe, fps=args.fps,
                    with_subtitle=args.with_subtitle,
                    subtitle_interleave=args.subtitle_interleave,
                    reasoning=args.reasoning,
                    cache_dir=args.frame_cache_dir,
                    max_pixels=args.max_pixels,
                    use_local_path=args.local_media_path,
                    prompt_layout=args.prompt_layout,
                    sampling=args.sampling,
                    prompt_style=args.prompt_style,
                    subtitle_excerpts=args.subtitle_excerpts,
                )
                if args.logprob:
                    result = chat_completion(
                        messages, model=args.model,
                        base_url=base_url, api_key=api_key,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        timeout=args.timeout,
                        thinking=args.thinking,
                        return_logprob=True,
                        thinking_budget=args.thinking_budget,
                        tokenizer=tokenizer,
                    )
                    if args.thinking_budget > 0:
                        reply, reasoning_text, logprob = result
                    else:
                        reply, logprob = result
                        reasoning_text = ''
                    return idx, reply, logprob, reasoning_text
                else:
                    result = chat_completion(
                        messages, model=args.model,
                        base_url=base_url, api_key=api_key,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        timeout=args.timeout,
                        thinking=args.thinking,
                        return_logprob=False,
                        thinking_budget=args.thinking_budget,
                        tokenizer=tokenizer,
                    )
                    if args.thinking_budget > 0:
                        reply, reasoning_text = result
                    else:
                        reply = result
                        reasoning_text = ''
                    return idx, reply, None, reasoning_text
            except Exception as e:
                print(f'  [idx={idx}] Error: {e}')
                return idx, '', None, ''

        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {executor.submit(process_one, i): i for i in todo}
            pbar = tqdm(total=len(todo), desc='Inference')
            for future in as_completed(futures):
                idx, reply, logprob, reasoning_text = future.result()
                with lock:
                    predictions[idx] = reply
                    raw_responses[idx] = reply
                    if reasoning_text:
                        reasonings[idx] = reasoning_text
                    if logprob is not None:
                        answer_logprobs[idx] = logprob
                    save_counter[0] += 1
                    _save_results(df, predictions, args.output,
                                  answer_logprobs if args.logprob else None,
                                  reasonings if reasonings else None,
                                  raw_responses)
                pbar.update(1)
            pbar.close()

    # Evaluate
    print('\nEvaluating...')
    # evaluate(args.output)
    print('Done.')


if __name__ == '__main__':
    main()
