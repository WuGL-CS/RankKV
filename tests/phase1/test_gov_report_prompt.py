"""GovReport summarization prompt branch."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.extract_attention import build_prompt


def test_gov_report_prompt_has_summary_instruction():
    sample = {"context": "Some long government report text.", "dataset": "gov_report"}
    prompt, start, end = build_prompt(sample)
    assert "Summary:" in prompt
    assert "government report" in prompt.lower()
    assert start < end
