"""Frozen §3.2 column order for GovReport core metrics tables."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.build_gov_core_metrics import JUDGE_RUNS, _wide_headers


def test_gov_wide_headers_proxy_only():
    h = _wide_headers(list(JUDGE_RUNS.keys()), include_judge=False)
    assert h[:3] == ["版本", "配置", "策略"]
    assert h[3:] == [
        "NativeScore↑",
        "FactDensity↑",
        "FactRecall↑",
        "TailFactRecall↑",
        "HeadFactRecall↑",
        "UnsupportedRate↓",
        "OutputLength",
        "LenRatio",
        "FRI_sample↑",
        "FRI_global↑",
    ]


def test_gov_wide_headers_interleaved_judge():
    judges = ["Qwen", "Gemini", "gpt-5.5"]
    h = _wide_headers(judges, include_judge=True)
    assert h[:3] == ["版本", "配置", "策略"]
    assert h[3] == "NativeScore↑"
    assert h[4:7] == ["JV↑(Qwen)", "JV↑(Gemini)", "JV↑(gpt-5.5)"]
    assert h[7] == "FactDensity↑"
    assert h[8:11] == ["FactRecall↑", "TailFactRecall↑", "HeadFactRecall↑"]
    assert h[11:14] == ["JFR↑(Qwen)", "JFR↑(Gemini)", "JFR↑(gpt-5.5)"]
    assert h[14] == "UnsupportedRate↓"
    assert h[15:18] == ["JU↓(Qwen)", "JU↓(Gemini)", "JU↓(gpt-5.5)"]
    assert h[18:20] == ["OutputLength", "LenRatio"]
    assert h[20:22] == ["FRI_sample↑", "FRI_global↑"]
    assert h[22:25] == ["JFRI↑(Qwen)", "JFRI↑(Gemini)", "JFRI↑(gpt-5.5)"]
