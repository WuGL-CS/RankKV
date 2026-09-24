"""Data loaders and annotations. Heavy deps (spacy) are lazy-imported."""

from __future__ import annotations

from .longbench import (
    get_answers,
    get_context_text,
    get_question_text,
    get_sample_id,
    load_longbench_dataset,
    load_longbench_samples,
    load_squality_dataset,
    summarize_sample,
)

__all__ = [
    "annotate_entities",
    "extract_entity_spans",
    "load_longbench_dataset",
    "load_longbench_samples",
    "load_squality_dataset",
    "get_answers",
    "get_context_text",
    "get_question_text",
    "get_sample_id",
    "summarize_sample",
]


def __getattr__(name: str):
    if name in ("annotate_entities", "extract_entity_spans"):
        from .entity_annotation import annotate_entities, extract_entity_spans

        return annotate_entities if name == "annotate_entities" else extract_entity_spans
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
