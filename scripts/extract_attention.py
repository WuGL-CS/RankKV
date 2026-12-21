"""Prompt construction and token alignment shared by evaluation paths."""

from __future__ import annotations

import numpy as np

from data.longbench import get_context_text, get_question_text


def build_prompt(
    sample: dict,
    tokenizer=None,
    max_length: int | None = None,
    truncation_mode: str = "left",
) -> tuple[str, int, int]:
    """Build a LongBench-style prompt with configurable truncation.

    truncation_mode ∈ {"left", "right", "middle"}:
      - "left"   : keep the head of the context (default; backward compatible).
      - "right"  : keep the tail of the context.
      - "middle" : keep both head and tail, drop the middle (LongBench-style).
    """
    question = get_question_text(sample).strip()
    context = get_context_text(sample).strip()
    dataset = (sample.get("dataset") or sample.get("dataset_name") or "").strip().lower()
    instruction = "Answer the question based on the given passages. Only give me the answer and do not output any other words."

    def _summarization_prefix_suffix(ds: str) -> tuple[str, str] | None:
        if ds == "gov_report":
            return (
                "You are given a government report. Write a concise summary of the report.\n\nReport:\n",
                "\n\nSummary:",
            )
        if ds in {"multi_news", "multi_news_e"}:
            return (
                "You are given several news articles. Write a concise summary of the articles.\n\nArticles:\n",
                "\n\nSummary:",
            )
        if ds == "vcsum":
            return (
                "你将收到一份中文会议记录。请写一份简洁的会议摘要。\n\n会议记录：\n",
                "\n\n摘要：",
            )
        if ds in {"booksum", "booksum_chapter", "booksum_chapters"}:
            return (
                "You are given a book chapter. Write a concise summary of the chapter.\n\nChapter:\n",
                "\n\nSummary:",
            )
        if ds in {"meetingbank", "meeting_bank", "meeting-bank"}:
            return (
                "You are given a city council meeting transcript segment. "
                "Write a concise summary of the segment.\n\nTranscript:\n",
                "\n\nSummary:",
            )
        if ds in {"arxiv", "arxiv_summarization", "arxiv-summarization", "ccdv_arxiv"}:
            return (
                "You are given a scientific paper. Write a concise abstract-style "
                "summary of the paper.\n\nPaper:\n",
                "\n\nSummary:",
            )
        if ds in {"summ_screen_fd", "summscreen", "summ_screen"}:
            return (
                "You are given a TV episode transcript. Write a concise recap/summary.\n\nTranscript:\n",
                "\n\nSummary:",
            )
        return None

    # SQuALITY: query-focused long summarization (has a question, but ROUGE long-form).
    if dataset == "squality" and question and context:
        prefix = (
            "You are given a story. Write a detailed answer to the question based only on the story.\n\nStory:\n"
        )
        suffix = f"\n\nQuestion: {question}\nAnswer:"
        if tokenizer is not None and max_length is not None:
            suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
            prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
            context_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
            available_context_tokens = max(1, max_length - len(prefix_ids) - len(suffix_ids) - 1)
            if len(context_ids) <= available_context_tokens:
                truncated_context_ids = context_ids
            elif truncation_mode == "right":
                truncated_context_ids = context_ids[-available_context_tokens:]
            elif truncation_mode == "middle":
                half = available_context_tokens // 2
                head = context_ids[:half]
                tail = context_ids[-(available_context_tokens - half) :]
                truncated_context_ids = list(head) + list(tail)
            else:
                truncated_context_ids = context_ids[:available_context_tokens]
            truncated_context = tokenizer.decode(truncated_context_ids, skip_special_tokens=True)
            prompt = f"{prefix}{truncated_context}{suffix}"
            return prompt, len(prefix), len(prefix) + len(truncated_context)
        prompt = f"{prefix}{context}{suffix}"
        return prompt, len(prefix), len(prefix) + len(context)

    summ = None if question else _summarization_prefix_suffix(dataset)
    if summ and context and tokenizer is not None and max_length is not None:
        prefix, suffix = summ
        suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
        prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        context_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
        available_context_tokens = max(1, max_length - len(prefix_ids) - len(suffix_ids) - 1)
        if len(context_ids) <= available_context_tokens:
            truncated_context_ids = context_ids
        elif truncation_mode == "right":
            truncated_context_ids = context_ids[-available_context_tokens:]
        elif truncation_mode == "middle":
            half = available_context_tokens // 2
            head = context_ids[:half]
            tail = context_ids[-(available_context_tokens - half) :]
            truncated_context_ids = list(head) + list(tail)
        else:
            truncated_context_ids = context_ids[:available_context_tokens]
        truncated_context = tokenizer.decode(truncated_context_ids, skip_special_tokens=True)
        prompt = f"{prefix}{truncated_context}{suffix}"
        context_start = len(prefix)
        context_end = len(prefix) + len(truncated_context)
        return prompt, context_start, context_end
    if summ and context:
        prefix, suffix = summ
        prompt = f"{prefix}{context}{suffix}"
        return prompt, len(prefix), len(prefix) + len(context)

    if question and context and tokenizer is not None and max_length is not None:
        prefix = f"{instruction}\n\nThe following are given passages.\n"
        suffix = f"\n\n{instruction}\nQuestion: {question}\nAnswer:"
        suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
        prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        context_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
        available_context_tokens = max(1, max_length - len(prefix_ids) - len(suffix_ids) - 1)
        if len(context_ids) <= available_context_tokens:
            truncated_context_ids = context_ids
        elif truncation_mode == "right":
            truncated_context_ids = context_ids[-available_context_tokens:]
        elif truncation_mode == "middle":
            half = available_context_tokens // 2
            head = context_ids[:half]
            tail = context_ids[-(available_context_tokens - half):]
            truncated_context_ids = list(head) + list(tail)
        else:
            truncated_context_ids = context_ids[:available_context_tokens]
        truncated_context = tokenizer.decode(truncated_context_ids, skip_special_tokens=True)
        prompt = f"{prefix}{truncated_context}{suffix}"
        context_start = len(prefix)
        context_end = len(prefix) + len(truncated_context)
        return prompt, context_start, context_end
    if question and context:
        prefix = f"{instruction}\n\nThe following are given passages.\n"
        prompt = f"{prefix}{context}\n\n{instruction}\nQuestion: {question}\nAnswer:"
        return prompt, len(prefix), len(prefix) + len(context)
    prompt = context or question
    return prompt, 0, len(prompt)


def build_context_token_mask(
    offsets: list[tuple[int, int]] | np.ndarray,
    context_char_start: int,
    context_char_end: int,
) -> np.ndarray:
    offsets = np.asarray(offsets, dtype=np.int64)
    valid_mask = offsets[:, 1] > offsets[:, 0]
    if context_char_end <= context_char_start:
        return valid_mask
    return valid_mask & (offsets[:, 0] < context_char_end) & (offsets[:, 1] > context_char_start)
