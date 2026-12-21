"""GPU e2e semantic-equivalence gate: legacy vs batched_transfer_v1 decode D2H.

For every strategy the ONLY difference between the two runs is *when* the decode
attention device->host copy happens; the GPU reduction is identical. Therefore the
generated text and every discrete decode decision (keep masks, eviction counts,
fallback step, argmax) MUST be exactly equal. Floating telemetry (NDCG, etc.) is
compared with a tight tolerance. Any discrete mismatch fails the test.

Run on a GPU with a local Qwen3-32B checkpoint::

    RANKKV_TEST_MODEL=/path/to/Qwen3-32B \
      python -m pytest tests/phase1/test_decode_batched_transfer_e2e.py -q

or standalone (prints PASS/FAIL per arm)::

    RANKKV_TEST_MODEL=/path/to/Qwen3-32B \
      python tests/phase1/test_decode_batched_transfer_e2e.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.longbench import get_sample_id, load_longbench_samples  # noqa: E402
from eval.real_dynamic import (  # noqa: E402
    PrefillParitySnapshot,
    run_real_dynamic_generation,
)
from model.loader import DEFAULT_MODEL_PATH, load_model_and_tokenizer  # noqa: E402
from scripts.extract_attention import build_prompt  # noqa: E402

SUBSET_FILE = ROOT / "assets/subsets/qmsum_answerable_n20_seed42.txt"
pytestmark = pytest.mark.skipif(
    not os.environ.get("RANKKV_TEST_MODEL", "").strip(),
    reason="Set RANKKV_TEST_MODEL to a local checkpoint to run GPU parity tests.",
)
_FLAG = "RANKKV_BATCHED_TRANSFER"

# (label, strategy, extra kwargs) — non-head arms exercise the batched path;
# ada arms confirm the flag is a no-op for head-level (already-deferred) transfers.
ARMS = [
    ("h2o", "h2o_dynamic_per_layer", {}),
    ("rankkv_fixed", "rankkv_dynamic_per_layer", {"delta": 0.85}),
    (
        "rankkv_g4_guard",
        "rankkv_dynamic_per_layer",
        {
            "delta_mode": "adaptive_keep_gini_discrete_v2",
            "decode_guard": True,
            "decode_guard_version": 2,
            "adaptive_guard_version": 2,
        },
    ),
    ("random", "random_dynamic_per_layer", {}),
    ("mu_inf", "rankkv_value_dynamic_per_layer", {}),
    ("ada", "ada_snapkv_dynamic_per_layer", {}),
    ("ada_g4", "ada_snap_rankkv_dynamic_per_layer", {"delta": 0.85}),
]


def _require_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU required for decode batched-transfer parity gate.")


def _resolve_model_path() -> Path:
    env_path = os.environ.get("RANKKV_TEST_MODEL", "").strip()
    path = Path(env_path) if env_path else DEFAULT_MODEL_PATH
    if not path.exists():
        pytest.skip(f"Model not found at {path}; set RANKKV_TEST_MODEL.")
    return path


def _load_qmsum_prompt(*, tokenizer, max_length: int) -> str:
    if not SUBSET_FILE.exists():
        pytest.skip(f"QMSum subset file missing: {SUBSET_FILE}")
    sample_id = SUBSET_FILE.read_text().strip().splitlines()[0].strip()
    samples = load_longbench_samples(n=200, dataset_name="qmsum", split="test")
    wanted = next(
        (
            s
            for i, s in enumerate(samples)
            if get_sample_id(s, default=f"sample_{i:05d}") == sample_id
        ),
        None,
    )
    if wanted is None:
        pytest.skip(f"Sample id {sample_id} not found in QMSum loader")
    prompt, _, _ = build_prompt(
        wanted, tokenizer=tokenizer, max_length=max_length, truncation_mode="left"
    )
    if not prompt.strip():
        pytest.skip("Built empty prompt from QMSum sample")
    return prompt


def _run_variant(model, tokenizer, prompt, strategy, batched, extra):
    prev = os.environ.get(_FLAG)
    os.environ[_FLAG] = "1" if batched else "0"
    snap: list[PrefillParitySnapshot] = []
    try:
        common = dict(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            strategy=strategy,
            budget_ratio=0.5,
            overflow_ratio=0.10,
            alpha=0.7,
            delta=0.85,
            sink_size=4,
            local_size=512,
            max_length=8192,
            max_new_tokens=48,
            seed=42,
            prefill_chunk_size=1024,
            parity_snapshot_out=snap,
        )
        common.update(extra)
        text, stats = run_real_dynamic_generation(**common)
    finally:
        if prev is None:
            os.environ.pop(_FLAG, None)
        else:
            os.environ[_FLAG] = prev
    return text, stats, (snap[0] if snap else None)


def _assert_arm_parity(label, a, b):
    text_a, stats_a, snap_a = a
    text_b, stats_b, snap_b = b
    assert text_a == text_b, f"[{label}] generated text mismatch (legacy vs batched)"
    for field in (
        "budget_tokens",
        "eviction_events",
        "evicted_tokens_total",
        "decode_steps",
        "decode_fallback_triggered",
        "decode_fallback_step",
        "ndcg_violation_count",
    ):
        va, vb = getattr(stats_a, field, None), getattr(stats_b, field, None)
        assert va == vb, f"[{label}] discrete stat {field}: legacy={va} batched={vb}"
    if snap_a is not None and snap_b is not None:
        for li in snap_a.keep_by_layer:
            np.testing.assert_array_equal(
                snap_a.keep_by_layer[li],
                snap_b.keep_by_layer[li],
                err_msg=f"[{label}] prefill keep_mask layer {li}",
            )
        assert snap_a.cache_seq_lens == snap_b.cache_seq_lens, f"[{label}] cache lens"
        assert (
            snap_a.policy_cumulative_hash == snap_b.policy_cumulative_hash
        ), f"[{label}] policy cumulative hash"
        assert (
            snap_a.last_logits_argmax == snap_b.last_logits_argmax
        ), f"[{label}] last logits argmax"
    for field in ("ndcg_prefill_event", "mu_star_mean"):
        va, vb = getattr(stats_a, field, None), getattr(stats_b, field, None)
        if va is not None and vb is not None:
            np.testing.assert_allclose(
                float(va), float(vb), rtol=1e-6, atol=1e-8,
                err_msg=f"[{label}] telemetry {field}",
            )


@pytest.fixture(scope="module")
def gpu_model_and_tokenizer():
    _require_gpu()
    model_path = _resolve_model_path()
    try:
        model, tokenizer = load_model_and_tokenizer(
            model_path, attn_implementation="eager"
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        # A saturated box is an infra condition, not a parity failure — skip, do not
        # error/red. Real parity mismatches surface only after the model loads.
        if "out of memory" in str(exc).lower():
            pytest.skip(f"Model load OOM (GPU busy); free a pair and rerun: {exc}")
        raise
    yield model, tokenizer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def qmsum_prompt(gpu_model_and_tokenizer):
    _, tokenizer = gpu_model_and_tokenizer
    return _load_qmsum_prompt(tokenizer=tokenizer, max_length=8192)


@pytest.mark.parametrize("label,strategy,extra", ARMS, ids=[a[0] for a in ARMS])
def test_decode_batched_parity(gpu_model_and_tokenizer, qmsum_prompt, label, strategy, extra):
    model, tokenizer = gpu_model_and_tokenizer
    legacy = _run_variant(model, tokenizer, qmsum_prompt, strategy, False, extra)
    batched = _run_variant(model, tokenizer, qmsum_prompt, strategy, True, extra)
    _assert_arm_parity(label, legacy, batched)


def _standalone() -> int:
    if not torch.cuda.is_available():
        print("SKIP: no GPU available")
        return 0
    model_path = Path(os.environ.get("RANKKV_TEST_MODEL", "").strip() or DEFAULT_MODEL_PATH)
    if not model_path.exists():
        print(f"SKIP: model not found at {model_path}; set RANKKV_TEST_MODEL")
        return 0
    model, tokenizer = load_model_and_tokenizer(model_path, attn_implementation="eager")
    prompt = _load_qmsum_prompt(tokenizer=tokenizer, max_length=8192)
    failures = 0
    for label, strategy, extra in ARMS:
        try:
            legacy = _run_variant(model, tokenizer, prompt, strategy, False, extra)
            batched = _run_variant(model, tokenizer, prompt, strategy, True, extra)
            _assert_arm_parity(label, legacy, batched)
            print(f"PASS {label}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {label}: {exc}")
    print("GATE PASSED" if failures == 0 else f"GATE FAILED ({failures} arm(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_standalone())
