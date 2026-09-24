"""Canonical paths under rankkv/experiments/phase1_bgap (dataset-partitioned layout)."""

from __future__ import annotations

from pathlib import Path

RANKKV_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = RANKKV_ROOT / "experiments"
PHASE1_BGAP = EXPERIMENTS / "phase1_bgap"

# Dataset roots
QMSUM = PHASE1_BGAP / "qmsum"
GOVREPORT = PHASE1_BGAP / "govreport"
QASPER = PHASE1_BGAP / "qasper"
SHARED = PHASE1_BGAP / "shared"

# Run artifacts (headroom.json, passes/, …)
QMSUM_RUNS = QMSUM / "runs"
GOV_RUNS = GOVREPORT / "runs"
QASPER_RUNS = QASPER / "runs"

# Reports, logs, figures
QMSUM_REPORTS = QMSUM / "reports"
QMSUM_LOGS = QMSUM / "logs"
QMSUM_FIGURES = QMSUM / "figures"
QMSUM_CACHE = QMSUM / "cache"

GOV_REPORTS = GOVREPORT / "reports"
GOV_LOGS = GOVREPORT / "logs"

QASPER_REPORTS = QASPER / "reports"
QASPER_LOGS = QASPER / "logs"

SHARED_REPORTS = SHARED / "reports"
SHARED_JUDGE = SHARED / "judge"
JUDGE_RUNS_ROOT = SHARED_JUDGE / "runs"
JUDGE_PRED_CACHE = SHARED_JUDGE / "pred_cache"
SHARED_PASSES = SHARED / "passes"
SHARED_INPUTS = SHARED / "inputs"
SHARED_SCRATCH = SHARED / "scratch"

GOV_MANIFEST = GOVREPORT / "gov_RUN_MANIFEST.json"
GOV_BGAP_GATE = GOVREPORT / "gov_bgap_gate.txt"

QASPER_MANIFEST = QASPER / "qasper_RUN_MANIFEST.json"
QASPER_BGAP_GATE = QASPER / "qasper_bgap_gate.txt"


def qmsum_run_dir(version_id: str) -> Path:
    return QMSUM_RUNS / version_id


def gov_run_dir(version_id: str) -> Path:
    return GOV_RUNS / version_id


def qasper_run_dir(version_id: str) -> Path:
    return QASPER_RUNS / version_id


def iter_run_dirs(*, dataset: str | None = None) -> list[Path]:
    """Yield version directories that contain headroom.json."""
    roots: list[Path] = []
    if dataset in (None, "qmsum"):
        roots.append(QMSUM_RUNS)
    if dataset in (None, "govreport", "gov"):
        roots.append(GOV_RUNS)
    if dataset in (None, "qasper"):
        roots.append(QASPER_RUNS)
    out: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if p.is_dir() and (p / "headroom.json").is_file():
                out.append(p)
    return out


def resolve_run_dir(version_id: str) -> Path | None:
    for candidate in (qmsum_run_dir(version_id), gov_run_dir(version_id), qasper_run_dir(version_id)):
        if (candidate / "headroom.json").is_file():
            return candidate
    return None
