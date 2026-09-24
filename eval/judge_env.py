"""Load RANKKV_JUDGE_* from environment or rankkv/.env.judge (gitignored)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = ROOT / ".env.judge"


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"').strip("\u201c").strip("\u201d")
        if key:
            out[key] = value
    return out


def load_judge_env(env_file: Path | None = None) -> None:
    path = env_file or DEFAULT_ENV_FILE
    if path.is_file():
        for key, value in _parse_env_file(path).items():
            os.environ.setdefault(key, value)


def require_judge_config() -> tuple[str, str, str]:
    load_judge_env()
    base = os.environ.get("RANKKV_JUDGE_BASE_URL", "").strip().rstrip("/")
    key = os.environ.get("RANKKV_JUDGE_API_KEY", "").strip()
    model = os.environ.get("RANKKV_JUDGE_MODEL", "").strip()
    missing = [n for n, v in [("RANKKV_JUDGE_BASE_URL", base), ("RANKKV_JUDGE_API_KEY", key), ("RANKKV_JUDGE_MODEL", model)] if not v]
    if missing:
        raise RuntimeError(
            f"Missing judge config: {', '.join(missing)}. "
            f"Fill {DEFAULT_ENV_FILE} or export env vars."
        )
    return base, key, model
