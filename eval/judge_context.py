"""Build judge context aligned with headroom / real_dynamic prefill tokenization."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from data.longbench import get_context_text
from scripts.extract_attention import build_prompt

DEFAULT_MODEL_PATH = os.environ.get(
    "RANKKV_MODEL_PATH",
    "/data/models/Meta-Llama-3.1-8B-Instruct",
)


@lru_cache(maxsize=1)
def get_inference_tokenizer(model_path: str | None = None):
    from transformers import AutoTokenizer

    path = str(model_path or DEFAULT_MODEL_PATH)
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def prefill_grounding_text(
    sample: dict,
    row: dict,
    *,
    max_length: int = 16384,
    truncation_mode: str = "middle",
    model_path: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return the full decoded text of tokens fed at prefill (UnsupportedRate / judge grounding).

    Replays ``build_prompt`` + ``tokenizer(..., truncation=True, max_length=...)`` and
    decodes the full ``input_ids`` tensor. Same grounding for Full/H2O/RankKV on a sample.
    """
    tokenizer = get_inference_tokenizer(model_path)
    max_len = int(row.get("max_length") or max_length)
    trunc = str(row.get("truncation_mode") or truncation_mode)
    prompt, _, _ = build_prompt(
        sample,
        tokenizer=tokenizer,
        max_length=max_len,
        truncation_mode=trunc,
    )
    enc = tokenizer(prompt, truncation=True, max_length=max_len, return_tensors="pt")
    prompt_len = int(enc["input_ids"].shape[1])
    grounding = tokenizer.decode(enc["input_ids"][0], skip_special_tokens=True)
    meta = {
        "prefill_tokens_recomputed": prompt_len,
        "grounding_chars": len(grounding),
        "max_length": max_len,
        "truncation_mode": trunc,
        "grounding_scope": "full_prefill_decode",
    }
    return grounding, meta


def context_aligned_to_prefill(
    sample: dict,
    row: dict,
    *,
    max_length: int = 16384,
    truncation_mode: str = "middle",
    model_path: str | None = None,
    extra_char_cap: int = 0,
    passage_only: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Return grounding text aligned with inference prefill.

    Default (``passage_only=False``): full decoded prefill — canonical for U / judge.
    ``passage_only=True``: legacy passage slice between prompt markers (diagnostic only).

    extra_char_cap: if >0, middle-truncate chars (judge-only cap); 0 = no cap.
    """
    if not passage_only:
        grounding, meta = prefill_grounding_text(
            sample,
            row,
            max_length=max_length,
            truncation_mode=truncation_mode,
            model_path=model_path,
        )
        if extra_char_cap > 0 and len(grounding) > extra_char_cap:
            half = extra_char_cap // 2
            grounding = grounding[:half] + "\n...[truncated for judge]...\n" + grounding[-half:]
            meta["grounding_chars_after_cap"] = len(grounding)
        return grounding, meta

    tokenizer = get_inference_tokenizer(model_path)
    max_len = int(row.get("max_length") or max_length)
    trunc = str(row.get("truncation_mode") or truncation_mode)
    prompt, cs, ce = build_prompt(
        sample,
        tokenizer=tokenizer,
        max_length=max_len,
        truncation_mode=trunc,
    )
    enc = tokenizer(prompt, truncation=True, max_length=max_len, return_tensors="pt")
    prompt_len = int(enc["input_ids"].shape[1])
    stored = int(row.get("prefill_tokens") or 0)
    if stored > 0 and stored < prompt_len:
        ids = enc["input_ids"][0, :stored].tolist()
        prompt = tokenizer.decode(ids, skip_special_tokens=True)
        prompt_len = stored
        question_marker = "\n\nAnswer the question"
        alt = "\nQuestion:"
        p0 = prompt.find("The following are given passages.\n")
        if p0 >= 0:
            p0 += len("The following are given passages.\n")
            p1 = prompt.find(question_marker, p0)
            if p1 < 0:
                p1 = prompt.find(alt, p0)
            if p1 > p0:
                cs, ce = p0, p1
    context = prompt[cs:ce] if 0 <= cs < ce <= len(prompt) else (get_context_text(sample) or "")
    meta = {
        "prefill_tokens_row": stored,
        "prefill_tokens_recomputed": prompt_len,
        "context_chars": len(context),
        "max_length": max_len,
        "truncation_mode": trunc,
        "grounding_scope": "passage_slice_legacy",
    }
    if extra_char_cap > 0 and len(context) > extra_char_cap:
        half = extra_char_cap // 2
        context = context[:half] + "\n...[truncated for judge]...\n" + context[-half:]
        meta["context_chars_after_cap"] = len(context)
    return context, meta
