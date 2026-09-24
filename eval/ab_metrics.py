from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Sequence

from .metrics import normalize_answer_text, token_f1_score

_NUMBER_PATTERN = re.compile(r"\b\d{1,4}(?:[\.,]\d+)?\b")
_YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
_PROPN_PATTERN = re.compile(r"\b(?:[A-Z][a-zA-Z0-9]+)(?:\s+[A-Z][a-zA-Z0-9]+){0,5}\b")
_TECH_TERM_PATTERN = re.compile(r"\b(?:[A-Z]{2,}|[A-Z]+-\d+|\w+\d+\w*)\b")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ZH_YEAR_PATTERN = re.compile(r"(?:19|20)\d{2}年?")
_ZH_NUM_PATTERN = re.compile(r"(?:[零一二三四五六七八九十百千万亿两]+|\d+(?:\.\d+)?)")

_STOP_PROPNS = {
    "the", "a", "an", "answer", "question", "context", "reference",
    "passage", "passages", "summary", "i", "we", "you", "they", "it",
}
_STOP_ZH = {
    "我们", "你们", "他们", "它们", "这个", "那个", "一个", "以及", "因为",
    "所以", "但是", "如果", "会议", "摘要", "内容", "问题", "回答",
}


def _is_zh_text(text: str) -> bool:
    if not text:
        return False
    return len(_CJK_RE.findall(text)) / max(1, len(text)) >= 0.15


def _spacy_entities(text: str) -> list[str]:
    try:
        from data.entity_annotation import extract_entity_spans
    except ImportError:
        try:
            from rankkv.data.entity_annotation import extract_entity_spans  # type: ignore
        except Exception:
            return []
    try:
        return [span["text"].strip() for span in extract_entity_spans(text) if span["text"].strip()]
    except Exception:
        return []


def _zh_lexical_units(text: str, *, use_spacy: bool = True) -> list[str]:
    """Chinese-oriented factual units: NER + noun/proper tokens + years/numbers."""
    units: list[str] = []
    if use_spacy:
        units.extend(_spacy_entities(text))
        try:
            from data.entity_annotation import _get_nlp
        except ImportError:
            try:
                from rankkv.data.entity_annotation import _get_nlp  # type: ignore
            except Exception:
                _get_nlp = None  # type: ignore
        if _get_nlp is not None:
            try:
                doc = _get_nlp("zh")(text)
                for tok in doc:
                    if tok.pos_ in {"PROPN", "NOUN"} and len(tok.text.strip()) >= 2:
                        units.append(tok.text.strip())
            except Exception:
                pass
    units.extend(_ZH_YEAR_PATTERN.findall(text))
    units.extend(_ZH_NUM_PATTERN.findall(text))
    return units


def _gather_factual_units(text: str, *, use_spacy: bool = True) -> list[str]:
    if _is_zh_text(text):
        return _zh_lexical_units(text, use_spacy=use_spacy)
    units: list[str] = []
    if use_spacy:
        units.extend(_spacy_entities(text))
    units.extend(_PROPN_PATTERN.findall(text))
    units.extend(_TECH_TERM_PATTERN.findall(text))
    units.extend(_YEAR_PATTERN.findall(text))
    units.extend(_NUMBER_PATTERN.findall(text))
    return units


def _normalize_unit(unit: str, *, zh: bool) -> str | None:
    norm = unit.strip().lower()
    if not norm or len(norm) < 2:
        return None
    if zh:
        if norm in _STOP_ZH:
            return None
    elif norm in _STOP_PROPNS:
        return None
    return norm


def extract_factual_units(text: str, *, use_spacy: bool = True) -> list[str]:
    """Return cheap factual units: entities (NER if available), numbers, years,
    capitalized proper-noun phrases, and ALL-CAPS / mixed-case technical terms.
    Chinese text uses zh NER + noun tokens. Deduplicated, order-preserving."""
    if not text:
        return []
    zh = _is_zh_text(text)
    seen: set[str] = set()
    cleaned: list[str] = []
    for unit in _gather_factual_units(text, use_spacy=use_spacy):
        norm = _normalize_unit(unit, zh=zh)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        cleaned.append(norm)
    return cleaned


def _collect_raw_factual_units(text: str, *, use_spacy: bool = True) -> list[str]:
    """All factual units before dedup (for reference frequency / tail-head split)."""
    if not text:
        return []
    zh = _is_zh_text(text)
    out: list[str] = []
    for unit in _gather_factual_units(text, use_spacy=use_spacy):
        norm = _normalize_unit(unit, zh=zh)
        if not norm:
            continue
        out.append(norm)
    return out


def reference_unit_frequency(reference: str) -> Counter:
    return Counter(_collect_raw_factual_units(reference))


def split_tail_head_units(reference: str) -> tuple[list[str], list[str]]:
    """Tail = units with freq 1; Head = units with freq >= 3 (middle freq 2 excluded)."""
    freq = reference_unit_frequency(reference)
    tail = [u for u, c in freq.items() if c == 1]
    head = [u for u, c in freq.items() if c >= 3]
    return tail, head


def _recall_units(units: list[str], prediction: str) -> float | None:
    if not units:
        return None
    pred_norm = normalize_answer_text(prediction)
    if not pred_norm:
        return 0.0
    hits = sum(1 for unit in units if _is_unit_covered(unit, pred_norm))
    return hits / len(units)


def compute_fact_recall_components(
    prediction: str, reference: str
) -> tuple[float, float | None, float | None]:
    """Returns (FactRecall, TailFactRecall, HeadFactRecall)."""
    all_units = extract_factual_units(reference)
    if not all_units:
        fact = 1.0 if prediction.strip() else 0.0
        return fact, None, None
    fact = _recall_units(all_units, prediction)
    assert fact is not None
    tail, head = split_tail_head_units(reference)
    tail_r = _recall_units(tail, prediction)
    head_r = _recall_units(head, prediction)
    return fact, tail_r, head_r


def split_tail_head_units_v4(reference: str, context: str) -> tuple[list[str], list[str]]:
    """v4 split: unit set from reference, frequency counted in source-document context.

    Tail = units with context freq <= 2 (incl. 0); Head = units with context freq >= 3.
    Every reference unit lands in exactly one bucket (no middle band, unlike v3).
    """
    units = extract_factual_units(reference)
    ctx_freq = Counter(_collect_raw_factual_units(context))
    tail = [u for u in units if ctx_freq.get(u, 0) <= 2]
    head = [u for u in units if ctx_freq.get(u, 0) >= 3]
    return tail, head


def compute_fact_recall_components_v4(
    prediction: str, reference: str, context: str
) -> tuple[float, float | None, float | None]:
    """rankkv_ab_v4: FactRecall identical to v3; Tail/Head split by context frequency.

    Validated to reproduce the frozen GovReport n=20 grid values (gov_v00x runs) 20/20.
    """
    all_units = extract_factual_units(reference)
    if not all_units:
        fact = 1.0 if prediction.strip() else 0.0
        return fact, None, None
    fact = _recall_units(all_units, prediction)
    assert fact is not None
    tail, head = split_tail_head_units_v4(reference, context)
    tail_r = _recall_units(tail, prediction)
    head_r = _recall_units(head, prediction)
    return fact, tail_r, head_r


def _is_unit_covered(unit: str, target_norm: str) -> bool:
    if not unit:
        return False
    if unit in target_norm:
        return True
    if unit.replace(" ", "") in target_norm.replace(" ", ""):
        return True
    return False


def compute_fact_recall_proxy(prediction: str, reference: str) -> float:
    fact, _, _ = compute_fact_recall_components(prediction, reference)
    return fact


def compute_tail_fact_recall_proxy(prediction: str, reference: str) -> float | None:
    _, tail, _ = compute_fact_recall_components(prediction, reference)
    return tail


def compute_head_fact_recall_proxy(prediction: str, reference: str) -> float | None:
    _, _, head = compute_fact_recall_components(prediction, reference)
    return head


def faithfulness_context_from_prompt(
    prompt: str,
    context_char_start: int,
    context_char_end: int,
) -> str:
    """Passage slice only (legacy diagnostic). Use ``prefill_grounding_text`` for U / judge."""
    if 0 <= context_char_start < context_char_end <= len(prompt):
        return prompt[context_char_start:context_char_end]
    return prompt


def compute_unsupported_rate_proxy(prediction: str, context: str) -> float:
    units = extract_factual_units(prediction)
    if not units:
        return 0.0
    ctx_norm = normalize_answer_text(context)
    if not ctx_norm:
        return 1.0
    unsupported = sum(1 for unit in units if not _is_unit_covered(unit, ctx_norm))
    return unsupported / len(units)


def reference_fact_coverage(reference: str, target_text: str) -> float:
    units = extract_factual_units(reference)
    if not units:
        return 1.0
    target_norm = normalize_answer_text(target_text)
    if not target_norm:
        return 0.0
    hits = sum(1 for unit in units if _is_unit_covered(unit, target_norm))
    return hits / len(units)


DEFAULT_REP4_TAU = 0.3
DEFAULT_DECODE_GUARD_TAU_L_REF = 128
DEFAULT_DECODE_GUARD_TAU_BETA = 0.15
DEFAULT_DECODE_GUARD_TAU_MAX = 0.65
NATIVE_SCORE_METRIC_REPPEN = "rouge_l_f1_reppen_v1"


def tau_from_length(
    length: int,
    *,
    tau_0: float = DEFAULT_REP4_TAU,
    l_ref: int = DEFAULT_DECODE_GUARD_TAU_L_REF,
    beta: float = DEFAULT_DECODE_GUARD_TAU_BETA,
    tau_min: float = DEFAULT_REP4_TAU,
    tau_max: float = DEFAULT_DECODE_GUARD_TAU_MAX,
) -> float:
    """Length-scaled decode guard threshold: longer outputs tolerate higher Rep4."""
    L = max(1, int(length))
    ref = max(1, int(l_ref))
    tau = float(tau_0) + float(beta) * math.log2(L / ref)
    return max(float(tau_min), min(float(tau_max), tau))


def decode_guard_tau_at_check(
    length: int,
    *,
    tau_mode: str = "fixed",
    tau_fixed: float = DEFAULT_REP4_TAU,
    tau_0: float = DEFAULT_REP4_TAU,
    l_ref: int = DEFAULT_DECODE_GUARD_TAU_L_REF,
    beta: float = DEFAULT_DECODE_GUARD_TAU_BETA,
    tau_min: float = DEFAULT_REP4_TAU,
    tau_max: float = DEFAULT_DECODE_GUARD_TAU_MAX,
) -> float:
    """Resolve effective tau for a decode guard check point."""
    if str(tau_mode).strip().lower() == "length":
        return tau_from_length(
            length,
            tau_0=tau_0,
            l_ref=l_ref,
            beta=beta,
            tau_min=tau_min,
            tau_max=tau_max,
        )
    return float(tau_fixed)


def simulate_decode_guard_v2_fallback(
    *,
    rep4_mid: float | None,
    rep4_final: float | None,
    max_new_tokens: int,
    tau_mode: str = "fixed",
    tau_fixed: float = DEFAULT_REP4_TAU,
    tau_0: float = DEFAULT_REP4_TAU,
    l_ref: int = DEFAULT_DECODE_GUARD_TAU_L_REF,
    beta: float = DEFAULT_DECODE_GUARD_TAU_BETA,
    tau_min: float = DEFAULT_REP4_TAU,
    tau_max: float = DEFAULT_DECODE_GUARD_TAU_MAX,
) -> tuple[bool, str]:
    """Replay v2 mid-then-end guard decision (for offline calibration)."""
    mid_at = max(1, int(max_new_tokens) // 2)
    tau_kwargs = dict(
        tau_mode=tau_mode,
        tau_fixed=tau_fixed,
        tau_0=tau_0,
        l_ref=l_ref,
        beta=beta,
        tau_min=tau_min,
        tau_max=tau_max,
    )
    if rep4_mid is not None:
        tau_mid = decode_guard_tau_at_check(mid_at, **tau_kwargs)
        if float(rep4_mid) > tau_mid:
            return True, "mid"
    if rep4_final is not None:
        end_len = max(1, int(max_new_tokens))
        tau_end = decode_guard_tau_at_check(end_len, **tau_kwargs)
        if float(rep4_final) > tau_end:
            return True, "end"
    return False, ""


def compute_repetition_stats(text: str) -> dict[str, float]:
    """Repetition diagnostics on word tokens (punctuation stripped, lowercased)."""
    words = re.sub(r"[^\w\s]", " ", (text or "").lower()).split()
    if len(words) < 2:
        return {"rep4": 0.0, "distinct2": 1.0}
    grams4 = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    grams2 = [tuple(words[i : i + 2]) for i in range(len(words) - 1)]
    rep4 = 1.0 - (len(set(grams4)) / len(grams4)) if grams4 else 0.0
    distinct2 = len(set(grams2)) / len(grams2) if grams2 else 1.0
    return {"rep4": float(rep4), "distinct2": float(distinct2)}


def apply_degeneration_penalty(
    native_raw: float,
    rep4: float,
    *,
    tau: float = DEFAULT_REP4_TAU,
) -> float:
    """Down-weight NativeScore when rep4 exceeds tau (degenerate repetition)."""
    if rep4 <= tau:
        return float(native_raw)
    denom = max(1.0 - float(tau), 1e-12)
    penalty = max(0.0, min(1.0, (1.0 - float(rep4)) / denom))
    return float(native_raw) * penalty


def _native_score_raw(dataset: str, prediction: str, reference: str | Sequence[str]) -> float:
    if isinstance(reference, (list, tuple)):
        refs = [str(r) for r in reference if r]
    else:
        refs = [str(reference)] if reference else []
    if not refs:
        return 0.0
    if dataset.lower() in {
        "qmsum",
        "gov_report",
        "multi_news",
        "multi_news_e",
        "squality",
        "booksum",
        "meetingbank",
        "meeting_bank",
        "arxiv",
        "arxiv_summarization",
        "vcsum",
    }:
        return _rouge_l_normalized(prediction, refs)
    return token_f1_score(prediction, refs)


def compute_native_score_bundle(
    dataset: str,
    prediction: str,
    reference: str | Sequence[str],
    *,
    tau: float = DEFAULT_REP4_TAU,
) -> dict[str, float | bool | str]:
    """Raw + repetition-penalized NativeScore and diagnostics."""
    rep = compute_repetition_stats(prediction)
    raw = _native_score_raw(dataset, prediction, reference)
    rep4 = float(rep["rep4"])
    penalized = apply_degeneration_penalty(raw, rep4, tau=tau)
    ds = (dataset or "").lower()
    metric = (
        NATIVE_SCORE_METRIC_REPPEN
        if ds
        in {
            "qmsum",
            "gov_report",
            "multi_news",
            "multi_news_e",
            "squality",
            "booksum",
            "meetingbank",
            "meeting_bank",
            "arxiv",
            "arxiv_summarization",
            "vcsum",
        }
        else "token_f1"
    )
    return {
        "native_raw": float(raw),
        "native_penalized": float(penalized),
        "rep4": rep4,
        "distinct2": float(rep["distinct2"]),
        "degenerate_flag": bool(rep4 > tau),
        "metric": metric,
    }


def compute_native_score(dataset: str, prediction: str, reference: str | Sequence[str]) -> float:
    """Canonical NativeScore = repetition-penalized score (rouge_l_f1_reppen_v1 on long-form)."""
    return float(
        compute_native_score_bundle(dataset, prediction, reference)["native_penalized"]
    )


def _rouge_l_normalized(prediction: str, references: Iterable[str]) -> float:
    pred_tokens = normalize_answer_text(prediction).split()
    if not pred_tokens:
        return 0.0
    best = 0.0
    for ref in references:
        ref_tokens = normalize_answer_text(ref).split()
        if not ref_tokens:
            continue
        lcs = _lcs_length(pred_tokens, ref_tokens)
        if lcs == 0:
            continue
        precision = lcs / len(pred_tokens)
        recall = lcs / len(ref_tokens)
        if precision + recall == 0:
            continue
        f1 = (2 * precision * recall) / (precision + recall)
        if f1 > best:
            best = f1
    return best


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    dp_prev = [0] * (n + 1)
    dp_curr = [0] * (n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp_curr[j] = dp_prev[j - 1] + 1
            else:
                dp_curr[j] = max(dp_prev[j], dp_curr[j - 1])
        dp_prev, dp_curr = dp_curr, dp_prev
        for k in range(n + 1):
            dp_curr[k] = 0
    return dp_prev[n]


def compute_output_length_stats(prediction: str, reference: str | Sequence[str]) -> dict:
    if isinstance(reference, (list, tuple)):
        refs = [str(r) for r in reference if r]
    else:
        refs = [str(reference)] if reference else []
    pred_tokens = max(1, len(prediction.split())) if prediction else 0
    ref_tokens_avg = (sum(len(r.split()) for r in refs) / len(refs)) if refs else 0.0
    len_ratio = (pred_tokens / ref_tokens_avg) if ref_tokens_avg > 0 else float("nan")
    fact_units = len(extract_factual_units(prediction))
    fact_density = (fact_units / pred_tokens) if pred_tokens > 0 else 0.0
    return {
        "OutputLength": pred_tokens,
        "ReferenceTokensAvg": ref_tokens_avg,
        "LenRatio": len_ratio,
        "FactDensity": fact_density,
        "PredictionFactUnits": fact_units,
    }


def compute_b_f1_optional(fact_recall: float, unsupported_rate: float) -> float:
    p = max(0.0, min(1.0, 1.0 - unsupported_rate))
    r = max(0.0, min(1.0, fact_recall))
    if p + r == 0:
        return 0.0
    return (2 * p * r) / (p + r)


def compute_h_ab_optional(native_score: float, b_f1: float) -> float:
    a = max(0.0, min(1.0, native_score))
    b = max(0.0, min(1.0, b_f1))
    if a + b == 0:
        return 0.0
    return (2 * a * b) / (a + b)


def aggregate_phase1_summary(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    if not rows:
        return {}
    agg = Counter()
    counts: Counter = Counter()
    for row in rows:
        for key in ("NativeScore", "FactRecall_proxy", "TailFactRecall_proxy", "HeadFactRecall_proxy",
                    "UnsupportedRate_proxy", "OutputLength", "LenRatio", "FactDensity"):
            value = row.get(key)
            if value is None:
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if math.isnan(value):
                continue
            agg[key] += value
            counts[key] += 1
    return {key: agg[key] / counts[key] for key in agg if counts[key] > 0}
