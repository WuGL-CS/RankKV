"""Canonical paths for versioned LLM-judge experiment runs under phase1_bgap/shared/judge/runs/."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_RANKKV = Path(__file__).resolve().parents[1]
if str(_RANKKV) not in sys.path:
    sys.path.insert(0, str(_RANKKV))

from experiments.paths import (  # noqa: E402
    JUDGE_RUNS_ROOT,
    PHASE1_BGAP,
    gov_run_dir,
    iter_run_dirs,
    qmsum_run_dir,
    resolve_run_dir,
)

# Well-known run ids
RUN_GPT4O_CTX4K = "gpt4o_2024-08-06_comparative_full_ctx4k"
RUN_QWEN_PREFILL = "qwen_prefill_aligned_comparative_full"


def judge_run_root(run_id: str) -> Path:
    return JUDGE_RUNS_ROOT / run_id


def judge_dir(version_id: str, run_id: str) -> Path:
    return judge_run_root(run_id) / version_id / "judge"


def judge_summary_path(version_id: str, run_id: str) -> Path:
    return judge_run_root(run_id) / version_id / "judge_summary.csv"


def headroom_with_judge_path(version_id: str, run_id: str) -> Path:
    return judge_run_root(run_id) / version_id / "headroom_with_judge.csv"


def aggregate_dir(run_id: str) -> Path:
    return judge_run_root(run_id) / "_aggregate"


def resolve_judge_dir(version_dir: Path, run_id: str | None) -> Path:
    if run_id:
        return judge_dir(version_dir.name, run_id)
    return version_dir / "judge"


def write_run_manifest(
    run_id: str,
    *,
    model: str,
    judge_mode: str,
    layout: str,
    context_align_prefill: bool,
    versions: list[str],
    notes: str = "",
    context_max_chars: int = 0,
    prompt_version: str = "rankkv_judge_full_v2",
) -> Path:
    root = judge_run_root(run_id)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": model,
        "judge_mode": judge_mode,
        "layout": layout,
        "context_align_prefill": context_align_prefill,
        "context_max_chars": context_max_chars,
        "prompt_version": prompt_version,
        "versions": versions,
        "notes": notes,
    }
    path = root / "RUN_MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
