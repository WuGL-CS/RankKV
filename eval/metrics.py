from __future__ import annotations

import re
from collections import Counter


_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "v"}


def normalize_answer_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _normalize(text: str) -> list[str]:
    return normalize_answer_text(text).split()


def _is_sentence_boundary(text: str, index: int) -> bool:
    if text[index] not in ".?!":
        return False
    if index + 1 < len(text) and not text[index + 1].isspace():
        return False
    prefix = text[:index].rstrip()
    if not prefix:
        return False
    token = prefix.split()[-1].strip("()[]{}\"'")
    if len(token) == 1 and token.isupper():
        return False
    if token.lower() in _ABBREVIATIONS:
        return False
    return True


def _sentence_segments(text: str) -> list[str]:
    segments = []
    start = 0
    for index, char in enumerate(text):
        if char not in ".?!":
            continue
        if not _is_sentence_boundary(text, index):
            continue
        segment = text[start:index + 1].strip()
        if segment:
            segments.append(segment)
        start = index + 1
    tail = text[start:].strip()
    if tail:
        segments.append(tail)
    return segments


def clean_prediction(prediction: str, max_segments: int | None = None) -> str:
    text = prediction.strip()
    text = re.sub(r"^(answer|final answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    if not text:
        return ""
    segments = _sentence_segments(text)
    if not segments:
        return text
    kept = []
    seen = set()
    for segment in segments:
        norm = normalize_answer_text(segment)
        if not norm:
            continue
        if norm in seen:
            break
        kept.append(segment)
        seen.add(norm)
        if max_segments is not None and len(kept) >= max_segments:
            break
    return " ".join(kept).strip()


def entity_recall(predicted_entities, gold_entities) -> float:
    gold = list(gold_entities)
    if not gold:
        return 1.0
    predicted_counter = Counter(predicted_entities)
    hits = sum(1 for entity in gold if predicted_counter[entity] > 0)
    return hits / len(gold)


def f1_score(prediction_tokens, reference_tokens) -> float:
    pred = Counter(prediction_tokens)
    ref = Counter(reference_tokens)
    common = sum((pred & ref).values())
    if common == 0:
        return 0.0
    precision = common / max(sum(pred.values()), 1)
    recall = common / max(sum(ref.values()), 1)
    return 2 * precision * recall / (precision + recall)


def token_f1_score(prediction: str, references: list[str]) -> float:
    """LongBench-style token F1: best F1 over all references. Both sides use word tokenization."""
    pred_tokens = _normalize(prediction)
    if not pred_tokens or not references:
        return 0.0
    best = 0.0
    for ref in references:
        ref_tokens = _normalize(ref)
        if not ref_tokens:
            continue
        best = max(best, f1_score(pred_tokens, ref_tokens))
    return best


def answer_hit_rate(prediction: str, references: list[str]) -> float:
    """1.0 if any reference appears as a token-normalized substring in prediction, else 0.0."""
    pred_norm = " ".join(_normalize(prediction))
    for ref in references:
        ref_norm = " ".join(_normalize(ref))
        if ref_norm and ref_norm in pred_norm:
            return 1.0
    return 0.0


def fixed_entity_recall(prediction: str, gold_entities: list[str]) -> float | None:
    if not gold_entities:
        return None
    pred_norm = normalize_answer_text(prediction)
    hits = sum(1 for entity in gold_entities if normalize_answer_text(entity) in pred_norm)
    return hits / len(gold_entities)


def ppl_placeholder(*_args, **_kwargs) -> float:
    raise NotImplementedError("PPL evaluation will be implemented in Phase 4")
